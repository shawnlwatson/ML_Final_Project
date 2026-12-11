## Popularity Aware Individualized Temperature (PAIT) - CSCE 633 Course Project

This folder contains the implementation of PAIT and PAIT-ε (a side-experiment).

PAIT combines iSogCLR's per-anchor temperatures (τ) with NUCLR's per-sample
popularity margins (ζ). PAIT-ε also includes the positive pair in the
normaliser, with weight ε = 1e-5.

Setup: 100K CC3M subset, batch size 128, 30 epochs, ResNet-50 + DistilBERT.

## Structure
- `pait/`: losses, optimizers and training entry point (`train.py`)
- `slurm/`: cluster scripts (change the account number and paths before use)
- `checkpoints/`: best-epoch model weights (this is inside `PAIT_chekpoints.zip`)

## Installation
Python 3 and a CUDA GPU are required. We trained with PyTorch 2.7. It uses the 

    pip install -r course/requirements.txt 



## Data
Download the data using the links in `README.md` in the codebase provided in the description document and arrange it as:

    clip_train/cc3m_train_subset.json
    clip_train/coco_val.json
    datasets/cc3m_subset_100k/
    datasets/mscoco_val/mscoco_val2014_subset_5k/
    datasets/imagenet/val/

## Training
Run from the top folder. This trains PAIT with AdamW:

    export PYTHONPATH="$PWD/course/bimodal_exps:$PWD"

    python pait/train.py \
      --data_path ./datasets --ann_path ./clip_train \
      --train_file cc3m_train_subset.json --train_image_root cc3m_subset_100k \
      --output_dir output/pait_adamw_s42 \
      --init_model --use_amp --no-distributed \
      --batch_size_train 128 --epochs 30 --sched cosine --seed 42 \
      --opt adamW --lr 2e-4 \
      --ita_type gcl --use_tau_i --use_zeta --tau_eta 1e-3 --zeta_lr 3e-3

For the other losses, replace the last line:

| Loss | Flags |
|---|---|
| PAIT | `--ita_type gcl --use_tau_i --use_zeta --tau_eta 1e-3 --zeta_lr 3e-3` |
| PAIT-ε | PAIT flags plus `--zeta_eps 1e-5` |

For the other optimizers, replace `--opt adamW --lr 2e-4`:

| Optimizer | Flags |
|---|---|
| Lion | `--opt lion --lr 5e-6 --min_lr 2.5e-8 --warmup_lr 2.5e-7 --weight_decay 0.8` |
| LAMB | `--opt lamb --lr 2.5e-4 --min_lr 1.25e-6 --warmup_lr 1.25e-5` |

Each epoch is saved as `checkpoint_<epoch>.pth` in the output folder.

## Evaluation
Reports COCO retrieval and ImageNet zero-shot accuracy. `--ita_type sogclr`
works for every checkpoint, because the loss is not used in evaluation.

    mkdir -p output/eval
    python course/bimodal_exps/clip.py \
      --data_path ./datasets --ann_path ./clip_train \
      --train_file cc3m_train_subset.json --train_image_root cc3m_subset_100k \
      --output_dir output/eval --init_model --use_amp --no-distributed \
      --ita_type sogclr --evaluate \
      --checkpoint checkpoints/isogclr_x_taueta1e-3_adamw_e30_s42_3280559_ep30.pth \
      --zs_dataset imagenet --zs_datafolder ./datasets/imagenet/val

## Results
Score = mean of image-to-text R@1, text-to-image R@1 and ImageNet top-1 (%).
± is the standard deviation over 3 seeds; other entries use one seed.

| Loss | AdamW | Lion | LAMB |
|---|---|---|---|
| PAIT | 17.87 ± 0.07 | 17.88 ± 0.16 | 16.63 |
| PAIT-ε | 18.02 | 17.04 | 16.21 |

## Checkpoints
The checkpoints for PAIT, PAIT-ε and iSogCLR (just the tuned best ones) have been uploaded as releases due to their large size of each checkpoint. Refer to `Downloading the checkpoints` for more information on how to download them. The names of the checkpoints are in such a way that it should be easy to infer the objective and optimizer configuration from the name of the `.pth` file. Refer to `Some important terms in the checkpoint filenames` for more info.

We evaluated every run at epochs 5, 10, 15, 20, 25 and 30 and kept the epoch with the best
score. The score is the mean of MSCOCO image-to-text R@1, MSCOCO text-to-image R@1 and ImageNet
zero-shot top-1 accuracy (%), measured on the validation sets.


| Model | Optimizer | Score | File |
|---|---|---|---|
| PAIT | AdamW | 17.95 | `pait_eta1e-3_z3e-3_adamw_e30_s42_3284780_ep30.pth` |
| PAIT | Lion | 18.02 | `pait_eta1e-3_z3e-3_lr5e-6_wd0.8_lion_e30_s44_3286240_ep30.pth` |
| PAIT | LAMB | 16.63 | `pait_eta1e-3_z3e-3_lr2.5e-4_lamb_e30_s42_3285996_ep30.pth` |
| PAIT-ε | AdamW | 18.02 | `pait_eta1e-3_z3e-3_eps1e-5_adamw_e30_s42_3285015_ep30.pth` |
| PAIT-ε | Lion | 17.04 | `pait_eps1e-5_eta1e-3_z3e-3_lr5e-6_wd0.8_lion_e30_s42_3285993_ep30.pth` |
| PAIT-ε | LAMB | 16.21 | `pait_eps1e-5_eta1e-3_z3e-3_lr2.5e-4_lamb_e30_s42_3285997_ep30.pth` |

## Some important terms in the checkpoint filenames:
| Part | Meaning |
|---|---|
| `eps1e-5` | PAIT-ε with ε = 1e-5 (files without it are PAIT) |
| `eta1e-3` | step size for the temperatures τ |
| `z3e-3` | step size for the margins ζ |
| `ps781` | scale on the positive-pair term in the ζ gradient (one tuning run only) |
| `lr...`, `wd...` | optimizer learning rate and weight decay (course defaults if absent) |
| `adamw`, `lion`, `lamb` | optimizer |
| `e30` | trained for 30 epochs |
| `s42` | random seed |
| `3284780` | cluster job ID |
| `ep30` | epoch of the saved checkpoint |

### Downloading the checkpoints

**Option 1: browser.** Open the release page and download the files listed under "Assets":
https://github.com/shawnlwatson/ML_Final_Project/releases/tag/pait-checkpoints

**Option 2: GitHub CLI.**
```bash
gh release download pait-checkpoints -R shawnlwatson/ML_Final_Project -D checkpoints
```

## Credits
- `pait/nuclr.py` and the ζ update in `pait/zeta.py` are adapted from the NUCLR authors' code: https://github.com/bokun-wang/NUCLR
- Lion and LAMB come from `timm`.
- TAMU HPRC FASTER cluster was used for training and validation of the models.
- Generative AI tools were used for code debugging,for helping me understand some concepts in the relevant papers and for helping me structure this README.

If you face any issues pertaining to the files and folders in this directory, please contact me at [saisugash04@tamu.edu](mailto:saisugash04@tamu.edu).
