"""Preserve single-forward BatchNorm statistics during timm checkpoint replay."""
import types
import torch


def preserve_checkpoint_batchnorm(encoder):
    # timm 0.9 checkpoints every residual block with reentrant checkpointing:
    # original block forwards have gradients disabled; only replay enables them.
    for stage in (encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4):
        for block in stage:
            original = block.forward

            def forward(self, *args, _original=original, **kwargs):
                restore = []
                if self.training and torch.is_grad_enabled():
                    for module in self.modules():
                        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.track_running_stats:
                            restore.append((module, module.running_mean.clone(), module.running_var.clone(),
                                            module.num_batches_tracked.clone()))
                try:
                    return _original(*args, **kwargs)
                finally:
                    # Replace references rather than mutating tensors saved for backward.
                    for module, mean, variance, count in restore:
                        module.running_mean, module.running_var = mean, variance
                        module.num_batches_tracked = count

            block.forward = types.MethodType(forward, block)
