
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


def residuals(sim, tau_row, zeta_col):

    sim = sim.double()
    B = sim.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=sim.device)
    x = (sim - torch.diagonal(sim)[:, None] - zeta_col.double()[None, :]) / tau_row.double()[:, None]
    p = torch.softmax(x.masked_fill(eye, float('-inf')), dim=1)
    return 1.0 - p.sum(dim=0)


def formula_check(img, txt, ids, tau_I, tau_T, zeta_I, zeta_T, use_tau_i, temp, N, device):

    from pait.losses import GCLLoss
    from pait.zeta import ZetaState
    B = img.shape[0]
    z = ZetaState(N, init=0.0, lr=0.0, device=device)
    z.zeta_I[ids], z.zeta_T[ids] = zeta_I, zeta_T
    gcl = GCLLoss(N, B, temperature=temp, use_tau_i=use_tau_i, use_zeta=True, zeta=z, tau_eta=0.0, device=device)

    gcl.eps = 0.0
    if use_tau_i:
        gcl.tau_I[ids], gcl.tau_T[ids] = tau_I, tau_T
    gcl(img, txt, ids, ids, 0, 30)                            
    gI, gT = gcl.last_zeta_grad
    sim = img @ txt.t()
    rT = residuals(sim, tau_I, zeta_T)
    rI = residuals(sim.t(), tau_T, zeta_I)
    return max(float((gT.double().flatten() - rT).abs().max()), float((gI.double().flatten() - rI).abs().max()))


def split(r1, r2):

    ok = ~(np.isnan(r1) | np.isnan(r2))
    a, b = r1[ok], r2[ok]
    cov = float(np.mean((a - a.mean()) * (b - b.mean())))
    tot = float((a.var() + b.var()) / 2)
    return {'n': int(ok.sum()), 'var_total': tot, 'var_systematic': cov, 'var_noise': tot - cov,
            'sd_systematic': float(np.sqrt(max(cov, 0.0))), 'corr_passes': float(np.corrcoef(a, b)[0, 1])}


def main(argv=None):
    p = build_parser()
    p.add_argument('--bal_runs', nargs='+', required=True)
    p.add_argument('--bal_epoch', type=int, default=30)
    p.add_argument('--bal_passes', type=int, default=2)
    p.add_argument('--bal_out', required=True)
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

    result = {'N': N, 'batch_size': B, 'epoch': args.bal_epoch, 'passes': args.bal_passes, 'runs': {}}
    for run in args.bal_runs:
        run = run.rstrip('/')
        ra = json.load(open(os.path.join(run, 'args.json')))
        st = np.load(os.path.join(run, 'state', f'epoch_{args.bal_epoch:02d}.npz'))
        use_tau_i = 'tau_I' in st.files
        temp = float(ra['temp'])
        tau_I = torch.tensor(st['tau_I'] if use_tau_i else np.full(N, temp, np.float32), device=device)
        tau_T = torch.tensor(st['tau_T'] if use_tau_i else np.full(N, temp, np.float32), device=device)
        zeta = {'I': torch.tensor(st['zeta_I'], device=device), 'T': torch.tensor(st['zeta_T'], device=device)}
        ck = os.path.join(run, f'checkpoint_{args.bal_epoch}.pth')
        state = torch.load(ck, map_location='cpu')['model']
        missing = model.load_state_dict(state, strict=False)
        enc_missing = [k for k in missing.missing_keys if k.startswith(('visual_encoder', 'text_encoder', 'vision_proj', 'text_proj'))]
        assert not enc_missing, f'encoder weights missing from {ck}: {enc_missing[:5]}'

        
        r = {c: {s: np.full((args.bal_passes, N), np.nan) for s in 'TI'} for c in ('learned', 'zero')}
        check = None
        for ps in range(args.bal_passes):
            torch.manual_seed(1000 + ps)                       
            loader = create_train_loader(train_dataset, None, B, 8, None)
            with torch.no_grad():
                for image, text, idx, text_idx in loader:
                    image = image.to(device, non_blocking=True)
                    ids = idx.to(device)
                    assert torch.equal(idx, text_idx), 'image and text index differ'
                    tin = tokenizer(text, padding='max_length', truncation=True, max_length=30,
                                    return_tensors='pt').to(device)
                    with torch.autocast('cuda', dtype=torch.float16, enabled=args.use_amp):
                        img = model.vision_proj(model.visual_encoder(image))
                        out = model.text_encoder(tin.input_ids, attention_mask=tin.attention_mask,
                                                 output_hidden_states=False)
                        txt = model.text_proj(out.last_hidden_state[:, 0, :])
                    img = F.normalize(img.float(), dim=-1)
                    txt = F.normalize(txt.float(), dim=-1)
                    sim = img @ txt.t()
                    i_np = idx.numpy()
                    for cond in ('learned', 'zero'):
                        zT = zeta['T'][ids] if cond == 'learned' else torch.zeros(B, device=device)
                        zI = zeta['I'][ids] if cond == 'learned' else torch.zeros(B, device=device)
                        r[cond]['T'][ps, i_np] = residuals(sim, tau_I[ids], zT).cpu().numpy()
                        r[cond]['I'][ps, i_np] = residuals(sim.t(), tau_T[ids], zI).cpu().numpy()
                    if check is None:
                        check = formula_check(img, txt, ids, tau_I[ids], tau_T[ids], zeta['I'][ids], zeta['T'][ids],
                                              use_tau_i, temp, N, device)
        res = {'checkpoint': ck, 'use_tau_i': use_tau_i, 'temp': None if use_tau_i else temp,
               'formula_check': check, 'zeta_sd': {s: float(zeta[s].std()) for s in 'TI'}}
        for cond in ('learned', 'zero'):
            for s in 'TI':
                d = split(r[cond][s][0], r[cond][s][1])
                sysr = np.nanmean(r[cond][s], axis=0)
                ok = ~np.isnan(sysr)
                zc = zeta[s].cpu().numpy()[ok]
                d['corr_residual_with_zeta'] = float(np.corrcoef(sysr[ok], zc - zc.mean())[0, 1]) if zc.std() > 0 else None
                res[f'{cond}_{s}'] = d
        name = os.path.basename(run)
        result['runs'][name] = res
        print(name, json.dumps({k: v for k, v in res.items() if k != 'checkpoint'}), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.bal_out)), exist_ok=True)
    with open(args.bal_out, 'w') as f:
        json.dump(result, f, indent=1)
    print('wrote', args.bal_out)


if __name__ == '__main__':
    main()
