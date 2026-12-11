# Positive Alignment Deficit Loss (PADL)

**Author:** Josh Gibb

This folder contains my implementation of Positive Alignment Deficit Loss (PADL) and its comparison against the original SogCLR loss function. All my PADL experiments using the optimizer AdamW were conducted using Google Colab on the T4 GPU. Additional optimizer comparisons using Lion and LAMB were conducted on an RTX 5090.

## Libraries needed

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

## Loss Functions

My motivation for PADL was to encourage higher cosine similarity between matching image-text pairs, in addition to the relative separation encouraged by SogCLR.

**PADL (v1):** Adds a squared alignment deficit penalty to SogCLR for positive cosine similarities below a threshold, $\alpha$.

$$
\mathcal{L}_{\mathrm{V1}} = \mathcal{L}_{\mathrm{SogCLR}} + \lambda_a \mathcal{L}_A
$$

$$
\mathcal{L}_A = \frac{1}{B}\sum_{i=1}^{B}\max(0,\alpha-s_i)^2
$$

Here, $s_i$ is the cosine similarity of the matching image-text pair and $B$ is the batch size.

**PADL (v2):** Adds uniformity regularization to PADL (v1) to discourage the image and text embeddings from becoming overly concentrated. The uniformity loss is computed separately for normalized image and text embeddings and averaged.

$$
\mathcal{L}_{\mathrm{V2}} = \mathcal{L}_{\mathrm{SogCLR}} + \lambda_a \mathcal{L}_A + \lambda_u \mathcal{L}_U
$$

The loss functions are implemented in `train_padl.py` and `train_padl_v2.py`, which are can be found in the notebook. Both of these functions extend the original SogCLR loss using PyTorch forward hooks without changing the encoder architecture.

## Models

Five model configurations were evaluated using ResNet-50 and DistilBERT, 100,000 CC3M training pairs, a batch size of 128 and 30 training epochs.

| Model | Optimizer | Overall validation score (%) |
|---|---|---:|
| SogCLR (experimental control) | AdamW | 16.28 |
| PADL (v1) | AdamW | 15.83 |
| PADL (v2) | AdamW | **17.06** |
| PADL (v2) | Lion | 16.12 |
| PADL (v2) | LAMB | 15.09 |

The overall validation score is the mean of MS-COCO image-to-text Recall@1, text-to-image Recall@1 and ImageNet zero-shot top-1 accuracy. The professor-provided SogCLR benchmark was 16.55%.

The PADL comparison uses the following loss settings:

| Hyperparameter | Value |
|---|---:|
| Contrastive temperature | 0.01 |
| SogCLR moving average | 0.8 |
| Alignment threshold | 0.65 |
| Alignment weight | 0.5 |
| Uniformity weight (v2 only) | 0.1 |
| Uniformity parameter (v2 only) | 2.0 |
| Random seed | 42 |

## Credits

The original SogCLR implementation, training pipeline and evaluation procedure derive from the supplied [CSCE 633 course repository](https://github.com/xywei00/csce689_iSogCLR). My contribution was the development, implementation and evaluation of PADL (v1) and PADL (v2). The uniformity term is based on Wang and Isola (2020), *Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere*. Generative AI tools assisted with brainstorming, coding, debugging and documentation.
