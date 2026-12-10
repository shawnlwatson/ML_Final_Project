
import json
import os
import sys
import time
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from pait.args import build_parser  


def main(argv=None):
    args = build_parser().parse_args(argv)

    import clip as course_clip  
    from pait.model import PAIT_ITA_TYPES, make_clip_class
    from pait import telemetry


    if args.check_samples_tau:
        args.evaluate = True
    args.train_file = os.path.join(args.ann_path, args.train_file)
    args.train_image_root = os.path.join(args.data_path, args.train_image_root)
    args.val_coco_file = os.path.join(args.ann_path, 'coco_val.json')
    args.coco_image_root = os.path.join(args.data_path, 'mscoco_val/mscoco_val2014_subset_5k')
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.ita_type in PAIT_ITA_TYPES:
        assert not args.distributed, 'use --no-distributed'
        with open(args.train_file) as f:
            n_train = len(json.load(f))            
        args.n_train = n_train
        course_clip.CLIP = make_clip_class(args, n_train)

        orig_train = course_clip.train

        def train_and_log(model, data_loader, optimizer, tokenizer, epoch, max_epoch, *rest):
            t0 = time.time()
            stats = orig_train(model, data_loader, optimizer, tokenizer, epoch, max_epoch, *rest)
            crit = getattr(model, 'module', model).criterion
            crit._max_epoch = max_epoch
            crit.end_epoch(epoch)
            telemetry.log_epoch(args.output_dir, epoch, time.time() - t0, crit)
            return stats

        course_clip.train = train_and_log

    from pait.optimizers import PAIT_OPTS, create_optimizer
    if args.opt.lower() in PAIT_OPTS:          
        course_clip.create_optimizer = create_optimizer

    json.dump(args.__dict__, open(os.path.join(args.output_dir, 'args.json'), 'w'), indent=2)
    course_clip.main(args)


if __name__ == '__main__':
    main()
