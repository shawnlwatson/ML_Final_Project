
import torch
import torch.nn as nn

from pait.zeta import ZetaState


class NUCLRLoss(nn.Module):
    def __init__(self, N, bsz, gamma=0.8, temperature=0.01, xi_init=0.0, zeta=None,
                 device='cuda', dtype=torch.float32):
        super().__init__()
        self.N, self.bsz, self.gamma, self.temperature = N, bsz, gamma, temperature
        kw = dict(device=device, dtype=dtype)
        self.xi_init = torch.tensor(xi_init, **kw)
        self.xi_I = torch.tensor(xi_init, **kw)
        self.xi_T = torch.tensor(xi_init, **kw)
        self.s_I = torch.zeros(N, **kw)
        self.s_T = torch.zeros(N, **kw)
        self.b_I = torch.zeros(N, **kw)
        self.b_T = torch.zeros(N, **kw)
        self.mask_neg = 1.0 - torch.eye(bsz, **kw)
        self.zeta = zeta if zeta is not None else ZetaState(N, init=-0.05, device=device, dtype=dtype)
        self.last_zeta_grad = None

    @torch.no_grad()
    def end_epoch(self, epoch):

        self.xi_I = torch.maximum(torch.max(self.zeta.zeta_I).detach().clone(), self.xi_init)
        self.xi_T = torch.maximum(torch.max(self.zeta.zeta_T).detach().clone(), self.xi_init)

    def forward(self, image_features, text_features, image_ids, text_ids, epoch, max_epoch=30):
        T, N = self.temperature, self.N
        zeta_I, zeta_T = self.zeta.zeta_I, self.zeta.zeta_T

        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)
        batch_size = sim.shape[0]

        image_diffs = sim - diag_sim[:, None]
        text_diffs = sim - diag_sim[None, :]

        image_diffs_d_temps = image_diffs.clone().detach_()
        text_diffs_d_temps = text_diffs.clone().detach_()

        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_diffs_d_temps, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_diffs_d_temps, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]

        zeta_T_batch = zeta_T[text_ids].clone()
        exp_image_diffs = torch.exp((image_diffs_d_temps - self.b_I[image_ids][:, None] - zeta_T_batch[None, :]) / T)  # unmasked
        zeta_I_batch = zeta_I[image_ids].clone()
        exp_text_diffs = torch.exp((text_diffs_d_temps - self.b_T[text_ids][None, :] - zeta_I_batch[:, None]) / T)    # unmasked

        g_I = torch.sum(exp_image_diffs * self.mask_neg, dim=1, keepdim=True)
        g_T = torch.sum(exp_text_diffs * self.mask_neg, dim=0, keepdim=True)

        uninit_img = torch.where(self.s_I[image_ids] == 0.0)[0]
        uninit_txt = torch.where(self.s_T[text_ids] == 0.0)[0]
        self.s_I[image_ids[uninit_img]] = g_I.squeeze()[uninit_img] * torch.exp(
            self.b_I[image_ids[uninit_img]] - old_b_I[uninit_img])
        self.s_T[text_ids[uninit_txt]] = g_T.squeeze()[uninit_txt] * torch.exp(
            self.b_T[text_ids[uninit_txt]] - old_b_T[uninit_txt])

        s_I = (1.0 - self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
        s_T = (1.0 - self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
        s_I = s_I.reshape(g_I.shape)
        s_T = s_T.reshape(g_T.shape)
        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()

        
        offset_I = ((batch_size - 1.0) / (N - 1.0)) * torch.exp(
            -(self.xi_T + self.b_I[image_ids]) / T).squeeze().reshape(s_I.shape)
        weights_image = (exp_image_diffs * self.mask_neg) / (s_I + offset_I).clamp(min=1e-16)
        offset_T = ((batch_size - 1.0) / (N - 1.0)) * torch.exp(
            -(self.xi_I + self.b_T[text_ids]) / T).squeeze().reshape(s_T.shape)
        weights_text = (exp_text_diffs * self.mask_neg) / (s_T + offset_T).clamp(min=1e-16)

        if torch.any(torch.isnan(weights_image)):
            assert 0, "weights_image has nan."
        if torch.any(torch.isnan(weights_text)):
            assert 0, "weights_text has nan."

        image_loss = torch.sum(weights_image * image_diffs, dim=1, keepdim=True)
        text_loss = torch.sum(weights_text * text_diffs, dim=0, keepdim=True)
        total_loss = image_loss.mean() + text_loss.mean()

        
        with torch.no_grad():
            offset_T_tilde = (1.0 / (N - 1.0)) * torch.exp(
                -(zeta_I[image_ids].squeeze() + self.b_T[text_ids].squeeze()) / T).reshape(s_T.shape)
            weights_text_tilde = exp_text_diffs / (s_T / (batch_size - 1.0) + offset_T_tilde).clamp(min=1e-16)
            grad_I = -(N / (N - 1.0)) * torch.mean(weights_text_tilde, dim=1) + 1.0

            offset_I_tilde = (1.0 / (N - 1.0)) * torch.exp(
                -(zeta_T[text_ids].squeeze() + self.b_I[image_ids].squeeze()) / T).reshape(s_I.shape)
            weights_image_tilde = exp_image_diffs / (s_I / (batch_size - 1.0) + offset_I_tilde).clamp(min=1e-16)
            grad_T = -(N / (N - 1.0)) * torch.mean(weights_image_tilde, dim=0) + 1.0
        self.last_zeta_grad = (grad_I, grad_T)

        zeta_lr = self.zeta.step(image_ids, grad_I, text_ids, grad_T, epoch, max_epoch)
        return total_loss, {'avg_image_tau': T, 'avg_text_tau': T, 'zeta_lr': zeta_lr}
