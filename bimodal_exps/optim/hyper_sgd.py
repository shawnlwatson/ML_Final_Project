"""Bounded online hypergradient descent with PyTorch-style Nesterov SGD.

Method: Baydin et al., Online Learning Rate Adaptation with Hypergradient Descent
(ICLR 2018), https://github.com/gbaydin/hypergradient-descent.
This implementation supports decay/no-decay groups and a shared bounded LR.
"""
import math

import torch


class HypergradientSGD(torch.optim.SGD):
    adaptive_learning_rate = True

    def __init__(self, params, lr=0.03, momentum=0.9, dampening=0.0,
                 weight_decay=0.0, nesterov=True, hypergrad_lr=1e-6,
                 min_lr=1e-5, max_lr=0.1):
        if not all(math.isfinite(x) for x in (lr, hypergrad_lr, min_lr, max_lr)):
            raise ValueError('Learning-rate settings must be finite')
        if hypergrad_lr < 0 or not 0 < min_lr <= lr <= max_lr:
            raise ValueError('Require hypergrad_lr >= 0 and 0 < min_lr <= lr <= max_lr')
        super().__init__(params, lr=lr, momentum=momentum, dampening=dampening,
                         weight_decay=weight_decay, nesterov=nesterov)
        self.hyper_lr = float(lr)
        self.hypergrad_lr = float(hypergrad_lr)
        self.min_lr, self.max_lr = float(min_lr), float(max_lr)
        self.last_hypergradient = 0.0
        self.last_lr_clamped = False
        self.successful_steps = 0
        devices = set()
        for group in self.param_groups:
            scale = group.get('hyper_lr_scale', group['lr'] / lr)
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError('Parameter-group LR scales must be finite and positive')
            group['hyper_lr_scale'] = float(scale)
            for parameter in group['params']:
                devices.add(parameter.device)
                if parameter.dtype not in (torch.float32, torch.float64):
                    raise ValueError('HypergradientSGD requires FP32/FP64 master parameters; use AMP autocast')
        if len(devices) != 1:
            raise ValueError('HypergradientSGD currently requires parameters on one device')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        first = next(p for group in self.param_groups for p in group['params'])
        hypergradient = torch.zeros((), device=first.device, dtype=torch.float64)
        finite = torch.ones((), device=first.device, dtype=torch.bool)
        has_gradient = False
        # Read-only pass: no optimizer state changes until all gradients are checked.
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                has_gradient = True
                if parameter.grad.is_sparse:
                    raise RuntimeError('HypergradientSGD does not support sparse gradients')
                gradient = parameter.grad.detach()
                if group['weight_decay']:
                    gradient = gradient.add(parameter, alpha=group['weight_decay'])
                finite &= torch.isfinite(gradient).all()
                previous = self.state.get(parameter, {}).get('hypergrad_previous_direction')
                if previous is not None:
                    previous = previous.to(device=gradient.device)
                    hypergradient += torch.dot(gradient.reshape(-1), previous.reshape(-1)).double()
        if not has_gradient:
            return loss
        value = float(hypergradient)
        if not bool(finite) or not math.isfinite(value):
            raise FloatingPointError('Non-finite gradient/hypergradient; optimizer state was not updated')
        candidate = self.hyper_lr + self.hypergrad_lr * value
        if not math.isfinite(candidate):
            raise FloatingPointError('Hypergradient learning-rate update overflowed')
        learning_rate = min(self.max_lr, max(self.min_lr, candidate))
        self.last_hypergradient = value  # Negative derivative wrt previous global LR.
        self.last_lr_clamped = learning_rate != candidate
        self.hyper_lr = learning_rate
        # SGD matches PyTorch's gradient-initialized momentum and Nesterov rules.
        for group in self.param_groups:
            scale = group['hyper_lr_scale']
            group['lr'] = learning_rate * scale
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad.detach()
                if group['weight_decay']:
                    gradient = gradient.add(parameter, alpha=group['weight_decay'])
                state = self.state[parameter]
                direction = gradient
                if group['momentum']:
                    buffer = state.get('momentum_buffer')
                    if buffer is None:
                        buffer = state['momentum_buffer'] = gradient.clone()
                    else:
                        buffer.mul_(group['momentum']).add_(gradient, alpha=1 - group['dampening'])
                    direction = gradient.add(buffer, alpha=group['momentum']) if group['nesterov'] else buffer
                parameter.add_(direction, alpha=-group['lr'])
                # Clone: the next momentum update must not mutate this history.
                # Keep history in host RAM to avoid a model-sized extra GPU buffer.
                # Transfers preserve precision and leave the update rule unchanged.
                state['hypergrad_previous_direction'] = direction.to(device='cpu', copy=True).mul_(scale)
        self.successful_steps += 1
        return loss

    def state_dict(self):
        result = super().state_dict()
        result['hypergradient'] = {name: getattr(self, name) for name in (
            'hyper_lr', 'hypergrad_lr', 'min_lr', 'max_lr', 'last_hypergradient',
            'last_lr_clamped', 'successful_steps')}
        return result

    def load_state_dict(self, state_dict):
        base = dict(state_dict)
        hyper = base.pop('hypergradient')
        super().load_state_dict(base)
        for name, value in hyper.items():
            setattr(self, name, value)
