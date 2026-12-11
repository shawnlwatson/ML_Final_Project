# Positive Alignment Deficit Loss (PADL) - CSCE 633 Course Project

**Author:** Josh Gibb

This folder contains the Positive Alignment Deficit Loss (PADL) experiments
and their comparison against the original SogCLR loss function. The PADL
experiments using AdamW were conducted using Google Colab on an NVIDIA T4 GPU.
Additional optimizer comparisons using Lion and LAMB were conducted on an
NVIDIA RTX 5090.

## Structure

```text
PADL/
├── models/
│   ├── PADL_v1_checkpoint_30.pth
│   ├── PADL_v2_checkpoint_30.pth
│   ├── SogCLR_checkpoint_30.pth
│   ├── padl_v2_LAMB_best_ep30.pth
│   └── padl_v2_LION_best_ep30.pth
├── PADL.ipynb
└── README.md
```

- `PADL.ipynb`: Contains dependency installation, data preparation,
  loss functions, training, evaluation and comparative analysis.
- `models/`: Contains the five trained model checkpoints.
- `README.md`: Project documentation and experimental settings.

## Loss Functions

- **SogCLR:** Original global contrastive learning loss function.
- **PADL (v1):** Extends SogCLR with positive alignment regularization.
- **PADL (v2):** Extends PADL (v1) with uniformity regularization.

The mathematical formulations, motivations and methodology are described
in the final project report.

## Requirements

- Python 3
- Google Colab with GPU acceleration enabled
- Internet connection to download the course repository and datasets
- Sufficient storage for datasets and model checkpoints

### Main Libraries

- PyTorch (`torch`)
- Torchvision
- Transformers
- Pandas
- Matplotlib
- Pillow (`PIL`)
- IPython
- gdown

### Python Standard Libraries

- os
- sys
- pathlib
- subprocess
- runpy
- math
- shutil
- ast
- re
- json
- random

## Running the Notebook

1. Open `PADL.ipynb` in Google Colab.
2. Select a T4 GPU runtime.
3. Run the dependency installation and data preparation cells.
4. Run the training cells for the desired model.
5. Run the evaluation and comparative analysis cells.

To evaluate the supplied checkpoints without retraining the models,
ensure that the checkpoint paths in the notebook point to the
corresponding files in the `models/` directory.

## Experimental Settings

To maintain consistency and ensure a fair comparison between SogCLR,
PADL (v1) and PADL (v2), the following settings were used for the
primary AdamW experiments.

| Parameter | Value |
|---|---|
| Image encoder | ResNet-50 |
| Text encoder | DistilBERT |
| Training dataset | CC3M (100,000 image-text pairs) |
| Training epochs | 30 |
| Batch size | 128 |
| Random seed | 42 |
| Optimizer | AdamW |
| Learning rate | 2e-4 |
| Learning rate schedule | Cosine |
| Contrastive temperature | 0.01 |
| SogCLR moving average | 0.8 |
| Alignment threshold | 0.65 |
| Alignment weight | 0.5 |
| Uniformity weight (v2 only) | 0.1 |
| Uniformity parameter (v2 only) | 2.0 |
| Mixed precision training | Enabled |

The same pretrained encoder architectures, training dataset, training
budget and evaluation procedure were used across the experiments.

For the embedding geometry analysis, the same 1,000 randomly selected
MS-COCO validation images and their corresponding captions were used
to compare SogCLR, PADL (v1) and PADL (v2).

## Results and Model Checkpoints

The five supplied model checkpoints correspond to epoch 30.

| Model | Optimizer | I2T R@1 | T2I R@1 | ImageNet Top-1 | Overall |
|---|---|---:|---:|---:|---:|
| SogCLR | AdamW | 13.58 | 9.97 | 25.29 | 16.28 |
| PADL (v1) | AdamW | 12.68 | 10.21 | 24.61 | 15.83 |
| PADL (v2) | AdamW | 14.06 | 10.84 | 26.28 | **17.06** |
| PADL (v2) | Lion | 13.82 | 9.86 | 24.68 | 16.12 |
| PADL (v2) | LAMB | 12.24 | 10.06 | 22.97 | 15.09 |

All results are reported as percentages. The overall validation score
is the mean of MS-COCO image-to-text Recall@1, text-to-image Recall@1
and ImageNet zero-shot top-1 accuracy.

### Checkpoint Files

| Model | Optimizer | Checkpoint |
|---|---|---|
| SogCLR | AdamW | `SogCLR_checkpoint_30.pth` |
| PADL (v1) | AdamW | `PADL_v1_checkpoint_30.pth` |
| PADL (v2) | AdamW | `PADL_v2_checkpoint_30.pth` |
| PADL (v2) | Lion | `padl_v2_LION_best_ep30.pth` |
| PADL (v2) | LAMB | `padl_v2_LAMB_best_ep30.pth` |.

## Credits

- The original SogCLR implementation, training pipeline and evaluation
  procedure derive from the supplied CSCE 633 course repository:
  https://github.com/xywei00/csce689_iSogCLR
- My contribution was the development, implementation and evaluation
  of PADL (v1) and PADL (v2).
- The uniformity regularization term is based on Wang and Isola (2020),
  *Understanding Contrastive Representation Learning through Alignment
  and Uniformity on the Hypersphere*.
- Generative AI tools assisted with brainstorming, coding, debugging
  and documentation.
