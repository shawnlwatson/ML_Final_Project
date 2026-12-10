
from timm.optim import Lamb, Lion

from optim import optim_factory as course_factory

PAIT_OPTS = ('lamb', 'lion')


def create_optimizer(args, model, filter_bias_and_bn=True):
    opt = args.opt.lower()
    if opt not in PAIT_OPTS:
        return course_factory.create_optimizer(args, model, filter_bias_and_bn)
    skip = model.no_weight_decay() if hasattr(model, 'no_weight_decay') else {}
    groups = course_factory.add_weight_decay(model, args, args.weight_decay, skip)
    kw = dict(lr=args.lr, weight_decay=0.0)            
    if getattr(args, 'opt_betas', None) is not None:
        kw['betas'] = tuple(args.opt_betas)
    if opt == 'lamb':
        if getattr(args, 'opt_eps', None) is not None:
            kw['eps'] = args.opt_eps
        optimizer = Lamb(groups, **kw)
    else:
        optimizer = Lion(groups, **kw)
    print(f'optimizer: timm {type(optimizer).__name__} lr={args.lr} '
          f'weight_decay per group={[g["weight_decay"] for g in optimizer.param_groups]} '
          f'betas={optimizer.defaults["betas"]}', flush=True)
    return optimizer
