# Flower classification with ResNet-50

This experiment builds a 50-layer residual network in PyTorch, then trains it to distinguish five flower categories. Two recipes share one implementation so you can compare their trade-offs on the same split.

[Open the notebook](experiment.ipynb) · [Dependencies](requirements.txt)

## Current evaluation · December 31, 2026

The deployed **MobileNetV3 Small plus multinomial logistic regression baseline** scored **46/52 (88.46%)**, with macro F1 **0.8824**, on its reconstructed held-out test set. Its 95% Wilson accuracy interval is 77.03%–94.60% under independent observations; the small test set limits precision. **These are baseline results, not results for the ResNet-50 in this repository.** The original ResNet checkpoint and full training remain unavailable or incomplete.

Archive fingerprints, split reconstruction and exact RGB overlap checks are documented below. Previously evaluated test data do not provide a new independent benchmark.

[Evaluation details and limitations](reports/current-evaluation/EVALUATION.md) · [Aggregate metrics](reports/current-evaluation/evaluation.json)

## What changes between runs?

| Recipe | Crop | Augmentation | Optimizer and schedule | Default epochs |
| --- | --- | --- | --- | --- |
| `cosine` | 224 px | Flip, rotation, color jitter | AdamW, gradient clipping, cosine decay | 50 |
| `onecycle` | 256 px | Flip, RandAugment, random erasing | AdamW, OneCycle, CUDA mixed precision when available | 150 |

The four residual stages use 3, 4, 6 and 3 bottleneck blocks. A projected shortcut aligns features when stride or channel count changes. Global average pooling feeds a five-way linear classifier. Training starts from random weights and uses label smoothing.

The recipes vary in several ways, including compute budget. Comparing their validation scores measures the combined effect. To isolate an individual choice, hold the remaining settings fixed. Two-view evaluation averages logits for an image and its horizontal reflection.

## Data preparation

The original notebooks referred to `flower_photos_train.zip` and `flower_photos_test.zip` in the `deep-learning` directory of the Huawei Cloud OBS bucket `ascend-professional-construction-dataset`. Local source archive fingerprints and the deployed baseline split were audited in the current evaluation linked above. Redistribution terms remain unverified; the audited baseline is distinct from this ResNet-50 experiment. This version makes no network requests. Use a trusted local copy that you have permission to use, or substitute your own five-class dataset.

```text
data/
  flower_photos_train/
    daisy/   dandelion/   roses/   sunflowers/   tulips/
  flower_photos_test/
    daisy/   dandelion/   roses/   sunflowers/   tulips/
```

The example folder names are illustrative. Place images under each class folder. Use matching names across splits and keep images from the same source or subject in one split. Supply at least ten training images and one test image per class for the stratified split.

## Run the experiment

Start in the repository root with Python 3.11 or 3.12. Create an isolated environment with `python -m venv .venv`, then activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab experiment.ipynb
```

Set `recipe` in the configuration cell. Start with `EPOCHS = 1` and a smaller `BATCH` to test a local setup. The full schedules are expensive on CPU. Training selects the best validation checkpoint at `runs/flowers-<recipe>.pt` and records the label order in a JSON file. Leave `FINAL_TEST = False` while choosing a recipe. Enable it in the last cell only after choosing the configuration on validation data.

Use **Restart Kernel and Run All Cells** after changing settings. The notebook seeds the split and training process with 42. Results may vary with hardware and PyTorch builds. Only local outputs appear in `runs/`. Copy the checkpoint before repeating the same run if you want to keep it.

## Provenance and limits

Adapted from the Kaggle notebooks by `omarmohamedfathy` ([`resnet`](https://www.kaggle.com/code/omarmohamedfathy/resnet), [`resnet50`](https://www.kaggle.com/code/omarmohamedfathy/resnet50)). Access to an original notebook may require permission. Dataset files and trained weights are not distributed in this repository.

## Offline test

After installing the notebook dependencies, run `python smoke_test.py` from the repository root. Both training schedules run on generated images at their normal crop sizes without downloading images or weights. The test uses two training batches per recipe and checks split isolation, checkpoint reloading, label order, scheduler steps and mirrored evaluation. Full-dataset performance of the original ResNet-50 remains unverified; the separate deployed MobileNet baseline has the held-out evaluation linked above.
