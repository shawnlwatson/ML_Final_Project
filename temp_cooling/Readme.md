## SogCLR with Cosine Temperature Cooling - CSCE 633 Course Project

This folder contains the cosine temperature cooling experiment with AdamW, Lion, and LAMB.

The idea is to start SogCLR at a higher global temperature and gradually cool it during training. The final schedule decreases temperature from 0.03 to 0.02 using a cosine curve over the entire run. It updates before each batch and does not restart at epoch boundaries. SogCLR's running estimates are retained as temperature changes.

Setup: 100K CC3M subset, batch size 128, 30 epochs, ResNet-50 + DistilBERT, seed 42.

## Structure

- `Cosine_Cooling_SogCLR.ipynb`: model, loss, optimizer settings, data preparation, training and evaluation.
- `imagenet_reference.py`: the supplied ImageNet class names and prompt templates used during evaluation.
- `model/cosine_cooling_lion_best_ep23.pth`: selected Lion checkpoint.
- `data/`: place the original course dataset archives here; data is not included in this folder.
- `results/`: created when a new training run starts.

## Installation

Use Python 3.10 or newer and a CUDA-enabled NVIDIA GPU for training and full evaluation. Install a PyTorch and torchvision combination compatible with the GPU first. The completed full runs used an RTX 5090 with PyTorch 2.7.1+cu128; notebook compatibility and checkpoint loading were also checked with the local PyTorch 2.0.1+cu118 environment.

The notebook also needs these packages. For example, after installing PyTorch:

```bash
pip install timm==0.9.7 transformers==4.34.0 numpy==1.26.4 pillow opencv-python==4.8.1.78 matplotlib tqdm
```

Open the notebook in VS Code or Jupyter using the environment where these packages are installed. An internet connection is needed the first time the pretrained encoder weights, model configuration and tokenizer are downloaded. Hardware and software differences can change the exact training results.

GitHub stores the trained model with Git LFS. When cloning the repo, install Git LFS and run `git lfs pull` if the model has not downloaded. The actual checkpoint is approximately 346 MiB, not a small text pointer.

## Data

Use the four archives provided with the assignment and arrange the folder as follows:

```text
temp_cooling/
├── Cosine_Cooling_SogCLR.ipynb
├── imagenet_reference.py
├── model/
│   └── cosine_cooling_lion_best_ep23.pth
└── data/
    ├── clip_train.tar.gz
    ├── cc3m_subset_100k.tar.gz
    ├── mscoco_val.tar.gz
    └── val.tar
```

Run the notebook with `temp_cooling` as the working directory. Its paths are relative to that directory.

The extraction functions unpack each required archive into a seperate subfolder and find the image roots and annotations. Extraction occurs only when training or evaluation requests the data. Evaluation needs the annotation, COCO and ImageNet archives; the CC3M image archive is required only for training. A completion marker avoids extracting the same dataset again on later runs.

The loaders check for 100,000 training pairs, 5,000 COCO images with 25,009 captions, and 50,000 ImageNet images. Keep enough disk space for both the original archives and the extracted data.

## Training

In the notebook's **Experiment and optimizer settings** cell, select:

```python
OPTIMIZER = "lion"  # "adamw", "lion", or "lamb"
RUN_MODE = "train"
TEMP_START = 0.03
TEMP_END = 0.02
```

Then restart the kernel and run the notebook from the top. The final execution cell starts the run. Training begins from pretrained encoders, not from the supplied Lion checkpoint.

The three optimizers use the following settings:

| Optimizer | Peak LR | Warmup LR | Minimum LR | Weight decay | Betas | Epsilon |
|---|---|---|---|---|---|---|
| AdamW | 2e-4 | 1e-5 | 1e-6 | 0.02 | (0.9, 0.999) | 1e-8 |
| Lion | 5e-6 | 2.5e-7 | 2.5e-8 | 0.8 | (0.9, 0.99) | Not used |
| LAMB | 2.5e-4 | 1.25e-5 | 1.25e-6 | 0.02 | (0.9, 0.999) | 1e-6 |

Biases and one-dimensional parameters are excluded from weight decay. The learning-rate warmup and epoch-level cosine schedule follow the supplied training procedure; they are seperate from the batch-level temperature schedule. Training uses mixed precision, with FP32 arithmetic for the SogCLR estimator.

The notebook evaluates before training and after every epoch. It writes settings, step logs, validation logs, model checkpoints and validation plots to `results/<optimizer>_cosine_<start>_to_<end>/`. A new run requires a new output directory so previous results are not overwritten. With 100,000 pairs, `drop_last=True` gives 781 full batches per epoch; the remaining 32 shuffled pairs are dropped that epoch.

## Evaluation

To evaluate the supplied Lion model, set:

```python
RUN_MODE = "evaluate"
```

Keep `CHECKPOINT` pointed to `model/cosine_cooling_lion_best_ep23.pth`, then restart the kernel and run all cells. The final cell checks the model checksum, strictly loads the weights, and runs full COCO retrieval and ImageNet zero-shot evaluation in FP32. It saves the results beside the checkpoint as `cosine_cooling_lion_best_ep23_notebook_evaluation.json`.

Changing `OPTIMIZER` does not change the checkpoint being evaluated. Evaluation does not create an optimizer or update any model weights. To evaluate a different checkpoint, both `CHECKPOINT` and its expected checksum must be updated.

The default `RUN_MODE = "inspect"` only displays the planned schedules and prints the selected paths. It does not train, extract data, or run full evaluation, and it is not a complete readiness check.

## Results

Score = mean of image-to-text R@1, text-to-image R@1 and ImageNet top-1 (%). These are full validation results from the completed runs, not hidden-test results or a new evaluation performed by this README.

| Optimizer | Best epoch | I2T R@1 | T2I R@1 | ImageNet top-1 | Best score | Epoch 30 score |
|---|---|---|---|---|---|---|
| AdamW | 16 | 14.00 | 10.82 | 26.73 | 17.18 | 17.05 |
| Lion | 23 | 14.64 | 10.73 | 27.19 | **17.52** | 17.41 |
| LAMB | 21 | 13.22 | 10.44 | 24.34 | 16.00 | 15.92 |

The three component metrics in each row are from that row's best checkpoint. Each run uses one seed, so these are comparisons of the tested settings rather than proof that one optimizer is always better. The professor-provided SogCLR reference average is 16.55%; that is a reported reference, not a matched run from this notebook.

## Checkpoints

Only the selected Lion checkpoint is included here:

| Model | Optimizer | Epoch | Score | File |
|---|---|---|---|---|
| SogCLR, cosine 0.03 to 0.02 | Lion | 23 | 17.52 | `model/cosine_cooling_lion_best_ep23.pth` |

The selected model came from a completed 30-epoch run. Epoch 23 had the highest average validation score. Its SHA256 is:

```text
d6559c74f97b524574516f2672891014026de73bd376edabba800f45721d2b78
```

The notebook saves `best.pth` and `last.pth` during new training runs. These contain model weights and metadata for evaluation, not all of the optimizer, scaler, running-estimator and random state needed to resume interrupted training.

### Some important filenames:

| Part | Meaning |
|---|---|
| `cosine_cooling` | Global cosine temperature schedule |
| `lion` | Optimizer used to train the supplied model |
| `best_ep23` | Best validation checkpoint, saved after epoch 23 |
| `imagenet_reference.py` | 1,000 ordered class names and 80 evaluation prompt templates |
| `steps.jsonl` | Batch loss, learning rate, temperature and AMP skip records |
| `validation.jsonl` | Full validation results before training and after each epoch |

## Credits

- The ResNet-50/DistilBERT setup, SogCLR estimator, image augmentation, caption processing and evaluation conventions derive from the supplied CSCE 633 course code based on `xywei00/csce689_iSogCLR`.
- The experiment's contribution is the global cosine temperature schedule and its comparison across AdamW, Lion and LAMB.
- AdamW comes from PyTorch; Lion and LAMB come from `timm`.
- The ImageNet names and prompts were moved from the supplied evaluation code into `imagenet_reference.py` to keep the notebook readable.
- Development experiments used the local laptop; the full runs reported above were completed on a labmate's RTX 5090.
- Generative AI tools assisted with implementation, debugging, experiment organization, and documentation. The notebook was reviewed and rewritten block by block to confirm behavior and workflow.
