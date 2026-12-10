
import math

import torch


class ZetaState:
    def __init__(self, n, init=0.0, lr=5e-6, theta=0.9, start_epochs=5, img_ratio=0.1,
                 device='cuda', dtype=torch.float32):
        self.n = n
        self.init = float(init)
        self.lr = lr
        self.theta = theta
        self.start_epochs = start_epochs
        self.img_ratio = img_ratio
        kw = dict(device=device, dtype=dtype)
        self.zeta_I = torch.full((n,), self.init, **kw)
        self.zeta_T = torch.full((n,), self.init, **kw)
        self.z_I = torch.zeros(n, **kw)
        self.z_T = torch.zeros(n, **kw)
        self.seen_I = torch.zeros(n, dtype=torch.bool, device=device)
        self.seen_T = torch.zeros(n, dtype=torch.bool, device=device)

    def frozen(self, epoch):
        return epoch < self.start_epochs

    def lr_at(self, epoch, max_epoch):
        if self.frozen(epoch):
            return 0.0
        span = max(max_epoch - 1 - self.start_epochs, 1)
        base = 0.5 * self.lr * (1.0 + math.cos(math.pi * (epoch - self.start_epochs) / span))
        if epoch < int(max_epoch / 2):
            return base
        if epoch < int(max_epoch * 3 / 4):
            return base / 10.0
        return base / 100.0

    @torch.no_grad()
    def _update(self, zeta, z, seen, ids, grad, lr):
        g = grad.reshape(-1).to(zeta.dtype)
        z_new = torch.where(seen[ids], (1.0 - self.theta) * z[ids] + self.theta * g, g)
        z[ids] = z_new
        seen[ids] = True
        zeta[ids] = zeta[ids] - lr * z_new

    @torch.no_grad()
    def step(self, image_ids, grad_I, text_ids, grad_T, epoch, max_epoch):
        lr = self.lr_at(epoch, max_epoch)
        if lr == 0.0:
            return 0.0
        self._update(self.zeta_I, self.z_I, self.seen_I, image_ids, grad_I, lr * self.img_ratio)
        self._update(self.zeta_T, self.z_T, self.seen_T, text_ids, grad_T, lr)
        return lr
