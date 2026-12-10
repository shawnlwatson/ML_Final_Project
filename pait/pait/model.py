
import torch
import torch.nn.functional as F
from models.model_clip import CLIP as CourseCLIP

from pait.losses import GCLLoss
from pait.nuclr import NUCLRLoss
from pait.zeta import ZetaState

PAIT_ITA_TYPES = ('gcl', 'nuclr')


def build_criterion(args, n_train, bsz, device='cuda'):
    zeta = ZetaState(n_train, init=args.zeta_init, lr=args.zeta_lr, theta=args.zeta_theta,
                     start_epochs=args.zeta_start_epochs, img_ratio=args.zeta_img_ratio, device=device)
    if args.ita_type == 'nuclr':
        return NUCLRLoss(n_train, bsz, gamma=args.sogclr_gamma, temperature=args.temp,
                         xi_init=args.xi_init, zeta=zeta, device=device)
    return GCLLoss(n_train, bsz, gamma=args.sogclr_gamma, temperature=args.temp,
                   use_tau_i=args.use_tau_i, use_zeta=args.use_zeta, tau_init=args.tau_init,
                   rho_I=args.rho_I, rho_T=args.rho_T, tau_min=args.tau_min, tau_max=args.tau_max,
                   tau_eta=args.tau_eta, zeta=zeta if args.use_zeta else None,
                   zeta_eps=args.zeta_eps, zeta_pos_scale=args.zeta_pos_scale, device=device)


def make_clip_class(args, n_train):
    """A CLIP subclass bound to our args; course clip.main() constructs it with its usual kwargs."""

    class PaitCLIP(CourseCLIP):
        def __init__(self, ita_type=None, **kw):
            assert not kw.get('distributed', False) and kw.get('world_size', 1) == 1, \
                'PAIT-project losses are single-process only (use --no-distributed)'
            super().__init__(ita_type='clip', **kw)      
            self.ita_type = ita_type
            self.criterion = build_criterion(args, n_train, kw['bsz'])

        def forward(self, image, text, idx, text_idx, epoch, max_epoch):
            image_embeds = self.visual_encoder(image)
            image_embeds = self.vision_proj(image_embeds)
            image_feat = F.normalize(image_embeds, dim=-1)

            text_output = self.text_encoder(text.input_ids, attention_mask=text.attention_mask, output_hidden_states=False)
            text_embeds = self.text_proj(text_output.last_hidden_state[:, 0, :])
            text_feat = F.normalize(text_embeds, dim=-1)

            return self.criterion(image_feat, text_feat, idx, text_idx, epoch, max_epoch)

    return PaitCLIP
