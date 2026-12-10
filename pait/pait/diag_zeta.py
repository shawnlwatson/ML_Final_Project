
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from pait.args import build_parser  


def zeta_grads(sim, tau, N):

    sim = sim.double()
    B = sim.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=sim.device)
    d = sim - torch.diagonal(sim)[:, None]                   
    m = d.max(dim=1, keepdim=True)[0]                        
    E = torch.exp((d - m) / tau)
    En = E.masked_fill(eye, 0.0)
    neg_mean = En.sum(dim=1, keepdim=True) / (B - 1)         

    
    ours = 1.0 - (En / neg_mean).sum(dim=0) / (B - 1)

    
    off = torch.exp(-m / tau) / (N - 1.0)
    W = E / (neg_mean + off)
    scale = N / (N - 1.0)
    nuclr = 1.0 - scale * W.mean(dim=0)
    pos = scale * torch.diagonal(W) / B
    nuclr_nopos = nuclr + pos
    return {'ours': ours, 'nuclr': nuclr, 'nuclr_nopos': nuclr_nopos, 'pos': pos}


def summarise(x):
    x = np.asarray(x, dtype=np.float64)
    q = np.percentile(x, [1, 5, 50, 95, 99])
    return {'n': int(x.size), 'mean': float(x.mean()), 'std': float(x.std()), 'min': float(x.min()),
            'p01': float(q[0]), 'p05': float(q[1]), 'p50': float(q[2]), 'p95': float(q[3]),
            'p99': float(q[4]), 'max': float(x.max()), 'frac_neg': float((x < 0).mean())}


def formula_check(img, txt, img_ids, txt_ids, tau, N, device):
    from pait.losses import GCLLoss
    from pait.nuclr import NUCLRLoss
    from pait.zeta import ZetaState
    B = img.shape[0]
    sim = img @ txt.t()
    g_T = zeta_grads(sim, tau, N)
    g_I = zeta_grads(sim.t(), tau, N)
    out = {}
    z = ZetaState(N, init=0.0, lr=0.0, device=device)
    gcl = GCLLoss(N, B, temperature=tau, use_zeta=True, zeta=z, device=device)
    gcl(img, txt, img_ids, txt_ids, 0, 30)                   # epoch 0: s initialised from the batch
    gI, gT = gcl.last_zeta_grad
    out['ours'] = max(float((gT.double().flatten() - g_T['ours']).abs().max()),
                      float((gI.double().flatten() - g_I['ours']).abs().max()))
    z = ZetaState(N, init=-0.05, lr=0.0, device=device)
    nu = NUCLRLoss(N, B, temperature=tau, xi_init=0.0, zeta=z, device=device)
    nu(img, txt, img_ids, txt_ids, 0, 30)
    gI, gT = nu.last_zeta_grad
    out['nuclr'] = max(float((gT.double().flatten() - g_T['nuclr']).abs().max()),
                       float((gI.double().flatten() - g_I['nuclr']).abs().max()))
    out['nuclr_scale'] = float(g_T['nuclr'].abs().max())
    return out


def main(argv=None):
    p = build_parser()
    p.add_argument('--diag_checkpoints', nargs='+', required=True)
    p.add_argument('--diag_taus', nargs='+', type=float, default=[0.01, 0.03])
    p.add_argument('--diag_batches', type=int, default=200)
    p.add_argument('--diag_out', required=True)
    args = p.parse_args(argv)
    args.train_file = os.path.join(args.ann_path, args.train_file)
    args.train_image_root = os.path.join(args.data_path, args.train_image_root)

    from transformers import AutoTokenizer
    from dataset import create_train_dataset, create_train_loader
    from models.model_clip import CLIP as CourseCLIP

    device = torch.device('cuda')
    with open(args.train_file) as f:
        N = len(json.load(f))
    train_dataset = create_train_dataset('re', args)
    tokenizer = AutoTokenizer.from_pretrained(args.text_encoder)
    B = args.batch_size_train
    model = CourseCLIP(image_encoder=args.image_encoder, text_encoder=args.text_encoder, embed_dim=args.embed_dim,
                       init_model=args.init_model, bsz=B, world_size=1, ita_type='clip',
                       sogclr_gamma=args.sogclr_gamma, rho_I=args.rho_I, rho_T=args.rho_T, tau_init=args.tau_init,
                       eta_init=args.eta_init, beta_u=args.beta_u, temp=args.temp,
                       learnable_temp=args.learnable_temp, vicreg_sim_coeff=args.vicreg_sim_coeff,
                       vicreg_std_coeff=args.vicreg_std_coeff, personalized_tau=args.personalized_tau,
                       use_temp_net=args.isogclr_temp_net, alpha=args.alpha, distributed=False).to(device)
    model.eval()

    result = {'N': N, 'batch_size': B, 'batches': args.diag_batches, 'taus': args.diag_taus,
              'assumptions': 'uniform zeta (cancels); moving averages = current batch (first-visit values); '
                             'train-time augmentation; eval-mode encoders',
              'checkpoints': {}}
    for ck in args.diag_checkpoints:
        state = torch.load(ck, map_location='cpu')['model']
        missing = model.load_state_dict(state, strict=False)
        enc_missing = [k for k in missing.missing_keys if k.startswith(('visual_encoder', 'text_encoder', 'vision_proj', 'text_proj'))]
        assert not enc_missing, f'encoder weights missing from {ck}: {enc_missing[:5]}'
        torch.manual_seed(args.seed)                          # same batches and augmentations for every checkpoint
        loader = create_train_loader(train_dataset, None, B, 8, None)
        acc = {t: {side: {k: [] for k in ('ours', 'nuclr', 'nuclr_nopos', 'pos')} for side in ('zeta_T', 'zeta_I')}
               for t in args.diag_taus}
        gaps, check = [], None
        with torch.no_grad():
            for bi, (image, text, idx, text_idx) in enumerate(loader):
                if bi >= args.diag_batches:
                    break
                image = image.to(device, non_blocking=True)
                text_input = tokenizer(text, padding='max_length', truncation=True, max_length=30,
                                       return_tensors='pt').to(device)
                with torch.autocast('cuda', dtype=torch.float16, enabled=args.use_amp):
                    img = model.vision_proj(model.visual_encoder(image))
                    out = model.text_encoder(text_input.input_ids, attention_mask=text_input.attention_mask,
                                             output_hidden_states=False)
                    txt = model.text_proj(out.last_hidden_state[:, 0, :])
                img = F.normalize(img.float(), dim=-1)
                txt = F.normalize(txt.float(), dim=-1)
                sim = img @ txt.t()
                eye = torch.eye(B, dtype=torch.bool, device=device)
                gaps.append((torch.diagonal(sim)[:, None] - sim).masked_fill(eye, float('nan')).nanmean(dim=1).cpu())
                for t in args.diag_taus:
                    for side, s in (('zeta_T', sim), ('zeta_I', sim.t())):
                        for k, v in zeta_grads(s, t, N).items():
                            acc[t][side][k].append(v.cpu())
                if check is None:
                    check = {str(t): formula_check(img, txt, idx.to(device), text_idx.to(device), t, N, device)
                             for t in args.diag_taus}
        res = {'formula_check': check,
               'pos_minus_mean_neg_similarity': summarise(torch.cat(gaps).numpy()),
               'grads': {str(t): {side: {k: summarise(torch.cat(v).numpy()) for k, v in d.items()}
                                  for side, d in acc[t].items()} for t in args.diag_taus}}
        result['checkpoints'][ck] = res
        print(json.dumps({ck: {'formula_check': check}}), flush=True)
        for t in args.diag_taus:
            for side in ('zeta_T', 'zeta_I'):
                g = res['grads'][str(t)][side]
                print(f"{os.path.basename(os.path.dirname(ck))}/{os.path.basename(ck)} tau={t} {side}: " +
                      '  '.join(f"{k} mean={g[k]['mean']:.3g} std={g[k]['std']:.3g} p50={g[k]['p50']:.3g}"
                                for k in ('ours', 'nuclr', 'nuclr_nopos', 'pos')), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.diag_out)), exist_ok=True)
    with open(args.diag_out, 'w') as f:
        json.dump(result, f, indent=1)
    print('wrote', args.diag_out)


if __name__ == '__main__':
    main()
