import torch
import torch.nn as nn

from pait.zeta import ZetaState


class GCLLoss(nn.Module):
    def __init__(self, N, bsz, gamma=0.8, temperature=0.01, use_tau_i=False, use_zeta=False,
                 tau_init=0.01, rho_I=8.0, rho_T=8.0, tau_min=0.005, tau_max=0.05, tau_eta=1e-5,
                 beta_u=0.5, grad_clip=5.0, zeta=None, zeta_eps=0.0, zeta_pos_scale=1.0,
                 device='cuda', dtype=torch.float32):
        super().__init__()
        self.N, self.bsz, self.gamma = N, bsz, gamma
        self.temperature = temperature
        self.use_tau_i, self.use_zeta = use_tau_i, use_zeta
        assert zeta_eps == 0.0 or use_zeta, 'zeta_eps needs use_zeta'
        self.zeta_eps, self.zeta_pos_scale = zeta_eps, zeta_pos_scale
        kw = dict(device=device, dtype=dtype)
        self.s_I = torch.zeros(N, **kw)
        self.s_T = torch.zeros(N, **kw)
        self.b_I = torch.zeros(N, **kw)
        self.b_T = torch.zeros(N, **kw)
        self.mask_neg = (1.0 - torch.eye(bsz, **kw))
        self.eps = 1e-14 if use_tau_i else 1e-8          
        if use_tau_i:
            self.rho_I, self.rho_T = rho_I, rho_T
            self.tau_min, self.tau_max, self.tau_eta = tau_min, tau_max, tau_eta
            self.beta_u, self.grad_clip = beta_u, grad_clip
            self.tau_I = torch.ones(N, **kw) * tau_init
            self.tau_T = torch.ones(N, **kw) * tau_init
            self.u_I = torch.zeros(N, **kw)
            self.u_T = torch.zeros(N, **kw)
        if use_zeta:
            self.zeta = zeta if zeta is not None else ZetaState(N, device=device, dtype=dtype)
        self.last_zeta_grad = None                        
        self.last_tau_grad = None                         

    def forward(self, image_features, text_features, image_ids, text_ids, epoch, max_epoch=30):
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)
        batch_size = sim.shape[0]

        
        image_diffs = sim - diag_sim[:, None]
        text_diffs = sim - diag_sim[None, :]

        if self.use_zeta:   
            x_img = image_diffs.detach() - self.zeta.zeta_T[text_ids][None, :]
            x_txt = text_diffs.detach() - self.zeta.zeta_I[image_ids][:, None]
        else:
            x_img, x_txt = image_diffs, text_diffs

        if self.use_tau_i:
            tau_image = self.tau_I[image_ids]
            tau_text = self.tau_T[text_ids]
            image_diffs_d_temps = (x_img / tau_image[:, None]).detach()
            text_diffs_d_temps = (x_txt / tau_text[None, :]).detach()
        else:
            image_diffs_d_temps = (x_img / self.temperature).clone().detach_()
            text_diffs_d_temps = (x_txt / self.temperature).clone().detach_()

        
        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_diffs_d_temps, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_diffs_d_temps, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]

        exp_image_diffs = torch.exp(image_diffs_d_temps - self.b_I[image_ids][:, None]) * self.mask_neg
        exp_text_diffs = torch.exp(text_diffs_d_temps - self.b_T[text_ids][None, :]) * self.mask_neg

        if self.use_tau_i:
            g_I = torch.sum(exp_image_diffs, dim=1, keepdim=True)
            g_T = torch.sum(exp_text_diffs, dim=0, keepdim=True)
        else:
            g_I = torch.sum(exp_image_diffs, dim=1, keepdim=True) / (batch_size-1)
            g_T = torch.sum(exp_text_diffs, dim=0, keepdim=True) / (batch_size-1)

        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
            s_T = (1.0-self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)

        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()

        if self.zeta_eps > 0:   
            unit = (batch_size - 1) if self.use_tau_i else 1.0     
            pos_I = (unit * self.zeta_eps * torch.exp(torch.diagonal(image_diffs_d_temps) - self.b_I[image_ids])).reshape(s_I.shape)
            pos_T = (unit * self.zeta_eps * torch.exp(torch.diagonal(text_diffs_d_temps) - self.b_T[text_ids])).reshape(s_T.shape)
            s_I = s_I + pos_I                             
            s_T = s_T + pos_T

        if self.use_tau_i:
            s_I = s_I.clamp(min=self.eps)
            s_T = s_T.clamp(min=self.eps)
            weights_image = exp_image_diffs / s_I
            weights_text = exp_text_diffs / s_T
            if self.zeta_eps > 0:                         
                w_pos_I, w_pos_T = pos_I / s_I, pos_T / s_T
            image_loss = torch.sum(weights_image * image_diffs, dim=1, keepdim=True)
            text_loss = torch.sum(weights_text * text_diffs, dim=0, keepdim=True)
        else:
            weights_image = exp_image_diffs / (s_I + self.eps)
            weights_text = exp_text_diffs / (s_T + self.eps)
            if self.zeta_eps > 0:
                w_pos_I, w_pos_T = pos_I / (s_I + self.eps), pos_T / (s_T + self.eps)
            if torch.any(torch.isnan(weights_image)):
                assert 0, "weights_image has nan."
            if torch.any(torch.isnan(weights_text)):
                assert 0, "weights_text has nan."
            image_loss = torch.sum(weights_image * image_diffs, dim=1, keepdim=True) / (batch_size-1)
            text_loss = torch.sum(weights_text * text_diffs, dim=0, keepdim=True) / (batch_size-1)

        total_loss = image_loss.mean() + text_loss.mean()

        info = {}
        if self.use_zeta:
            with torch.no_grad():
                scale = 1.0 if self.use_tau_i else 1.0 / (batch_size - 1)
                grad_T = 1.0 - scale * weights_image.sum(dim=0)   
                grad_I = 1.0 - scale * weights_text.sum(dim=1)    
                if self.zeta_eps > 0:     
                    grad_T = grad_T - self.zeta_pos_scale * w_pos_I.flatten()
                    grad_I = grad_I - self.zeta_pos_scale * w_pos_T.flatten()
            self.last_zeta_grad = (grad_I, grad_T)

        if self.use_tau_i:
            temp_weight_image = torch.log(s_I / (batch_size-1)) + self.b_I[image_ids][:, None] + self.rho_I - torch.sum(weights_image * image_diffs_d_temps, dim=1, keepdim=True)
            temp_weight_text = torch.log(s_T / (batch_size-1)) + self.b_T[text_ids][None, :] + self.rho_T - torch.sum(weights_text * text_diffs_d_temps, dim=0, keepdim=True)
            if self.zeta_eps > 0:     # the positive's term in sum_j w_ij x_ij / tau_i
                temp_weight_image = temp_weight_image - w_pos_I * torch.diagonal(image_diffs_d_temps).reshape(w_pos_I.shape)
                temp_weight_text = temp_weight_text - w_pos_T * torch.diagonal(text_diffs_d_temps).reshape(w_pos_T.shape)
            self.last_tau_grad = (temp_weight_image.detach().flatten().clone(), temp_weight_text.detach().flatten().clone())

            self.u_I[image_ids] = (1.0-self.beta_u) * self.u_I[image_ids] + self.beta_u * temp_weight_image.squeeze().clamp_(min=-self.grad_clip, max=self.grad_clip)
            self.u_T[text_ids] = (1.0-self.beta_u) * self.u_T[text_ids] + self.beta_u * temp_weight_text.squeeze().clamp_(min=-self.grad_clip, max=self.grad_clip)

            self.tau_I[image_ids] = (tau_image - self.tau_eta * self.u_I[image_ids]).clamp_(min=self.tau_min, max=self.tau_max)
            self.tau_T[text_ids] = (tau_text - self.tau_eta * self.u_T[text_ids]).clamp_(min=self.tau_min, max=self.tau_max)
            info['avg_image_tau'] = tau_image.mean().item()
            info['avg_text_tau'] = tau_text.mean().item()
        else:
            info['avg_image_tau'] = self.temperature
            info['avg_text_tau'] = self.temperature

        if self.use_zeta:
            info['zeta_lr'] = self.zeta.step(image_ids, grad_I, text_ids, grad_T, epoch, max_epoch)

        return total_loss, info

    def end_epoch(self, epoch):
        pass





def gcl_objective(sim, tau_I, tau_T, zeta_I, zeta_T, rho_I=0.0, rho_T=0.0, eps=0.0):
    n = sim.shape[0]
    diag = torch.diagonal(sim)
    off = ~torch.eye(n, dtype=torch.bool, device=sim.device)
    log_n1 = torch.log(torch.tensor(float(n - 1), dtype=sim.dtype, device=sim.device))
    x_img = (sim - diag[:, None] - zeta_T[None, :]) / tau_I[:, None]          
    x_txt = (sim - diag[None, :] - zeta_I[:, None]) / tau_T[None, :]          
    lse_img = torch.logsumexp(x_img.masked_fill(~off, float('-inf')), dim=1) - log_n1
    lse_txt = torch.logsumexp(x_txt.masked_fill(~off, float('-inf')), dim=0) - log_n1
    if eps > 0:
        log_eps = torch.log(torch.tensor(float(eps), dtype=sim.dtype, device=sim.device))
        lse_img = torch.logaddexp(lse_img, torch.diagonal(x_img) + log_eps)
        lse_txt = torch.logaddexp(lse_txt, torch.diagonal(x_txt) + log_eps)
    img_term = (tau_I * (lse_img + rho_I)).mean()
    txt_term = (tau_T * (lse_txt + rho_T)).mean()
    return img_term + txt_term + zeta_T.mean() + zeta_I.mean()
