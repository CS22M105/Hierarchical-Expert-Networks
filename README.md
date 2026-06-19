# HEN — Hierarchical Expert Networks

Deep learning experiments comparing **flat CNN classifiers** with **Hierarchical Expert Networks (HEN)** on balanced 27-class ImageNet subsets arranged as **3 × 3 × 3** taxonomies (3 level-1 groups, 3 level-2 subgroups, 3 leaf classes each).

This repository contains the full training and evaluation pipeline, experiment summaries, and visual reports from the project.

## Key results

| Approach | Backbone | Leaf accuracy | Notes |
|----------|----------|---------------|-------|
| **Flat CNN** | ConvNeXt-Tiny | **96.89%** | Best peak accuracy in the project |
| **Joint HEN** | MobileNetV3-Large | **95.63%** | Best efficiency result (~3.01M params) |
| **Classic modular HEN** | ResNet18 + experts | **93.26%** | Router + per-group experts (animal/vehicle/artifact) |
| **3-level modular HEN** | ResNet18 + mid routers | **95.63%** | Food taxonomy variant with mid-level routing |
| **Food taxonomy HEN** | ResNet18 + experts | **95.85%** | animal / vehicle / food grouping |

Two conclusions stand out:

1. **Flat CNNs win on absolute peak accuracy** — ConvNeXt-Tiny reaches 96.89%.
2. **HEN wins on the accuracy-per-parameter budget** — Joint HEN with MobileNetV3-Large crosses 95% at only 3.01M parameters.

See [docs/reports/flat_vs_hen_report_20260501_en.html](docs/reports/flat_vs_hen_report_20260501_en.html) for the full comparative analysis.

## Project structure

```
HEN/
├── configs/              # Taxonomy definitions (27-class tree layouts)
├── src/
│   ├── hen/              # Model definitions, datasets, training utilities
│   └── imagenet_subset/  # Hugging Face dataset download & manifests
├── scripts/              # Training, evaluation, and download entry points
├── outputs/              # Experiment result summaries (JSON)
├── docs/
│   ├── presentation.html # Interactive project presentation
│   └── reports/          # HTML experiment reports
├── colab/                # Google Colab notebooks for cloud runs
└── archive/              # Early CIFAR-10 baseline experiments
```

## Quick start

### 1. Environment setup

Requires **Python 3.10+** and a CUDA-capable GPU for full training (CPU works for smoke tests).

```bash
git clone https://github.com/CS22M105/Hierarchical-Expert-Networks.git
cd Hierarchical-Expert-Networks

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .                 # optional: install src/ as editable package
```

Install PyTorch separately if needed for your CUDA version: [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

### 2. Download the dataset

The downloader streams images from a Hugging Face mirror (`evanarlian/imagenet_1k_resized_256`) and writes manifests under `data/`.

```bash
# Full 27-class subset (animal / vehicle / artifact)
python scripts/download_imagenet_27.py \
  --config configs/tree_27cls.json \
  --output-root data/imagenet_subset

# Food taxonomy variant (animal / vehicle / food)
python scripts/download_imagenet_27.py \
  --config configs/tree_27cls_food.json \
  --output-root data/imagenet_subset_food

# Quick smoke test (20 images per class)
python scripts/download_imagenet_27.py \
  --config configs/tree_27cls.json \
  --output-root data/imagenet_subset_smoke \
  --max-per-class 20
```

### 3. Train models

All commands are run from the **repository root**.

#### Flat baseline (single-head CNN)

```bash
python scripts/train_flat_27.py \
  --data-root data/imagenet_subset \
  --backbone convnext_tiny \
  --epochs 30
```

#### Joint HEN (shared backbone, hierarchical heads)

Recommended for the compact 95%+ accuracy result:

```bash
python scripts/train_joint_hen.py \
  --data-root data/imagenet_subset_food \
  --backbone mobilenet_v3_large \
  --epochs 25 \
  --batch-size 96 \
  --output-dir outputs/joint_hen_mobilenet_v3_large
```

#### Classic modular HEN (router + expert models)

Train the top-level router and one expert per level-1 group, then evaluate end-to-end:

```bash
# Step 1: Train router (animal / vehicle / artifact)
python scripts/train_router.py \
  --data-root data/imagenet_subset \
  --backbone resnet18 \
  --output-dir outputs/router_resnet18

# Step 2: Train one expert per group
python scripts/train_expert.py \
  --data-root data/imagenet_subset \
  --group animal \
  --backbone resnet18 \
  --output-dir outputs/expert_animal

python scripts/train_expert.py \
  --data-root data/imagenet_subset \
  --group vehicle \
  --backbone resnet18 \
  --output-dir outputs/expert_vehicle

python scripts/train_expert.py \
  --data-root data/imagenet_subset \
  --group artifact \
  --backbone resnet18 \
  --output-dir outputs/expert_artifact

# Step 3: End-to-end evaluation
python scripts/evaluate_hen.py \
  --data-root data/imagenet_subset \
  --router-dir outputs/router_resnet18 \
  --expert animal=outputs/expert_animal \
  --expert vehicle=outputs/expert_vehicle \
  --expert artifact=outputs/expert_artifact \
  --output-path outputs/hen_eval_summary.json
```

#### Other HEN variants

| Script | Description |
|--------|-------------|
| `train_modular_hen.py` | Shared-backbone modular HEN |
| `train_c2f_hen.py` | Coarse-to-fine modular HEN |
| `train_common_delta_hen.py` | Common-delta weight sharing variant |
| `train_mid_router.py` | Mid-level router for 3-level hierarchy |
| `train_leaf_expert.py` | Leaf expert with optional distillation |
| `train_leaf_expert_strong.py` | Stronger leaf expert training recipe |

Matching `evaluate_*.py` scripts exist for each variant.

### 4. Evaluate

```bash
python scripts/evaluate_joint_hen.py \
  --run-dir outputs/joint_hen_mobilenet_v3_large \
  --data-root data/imagenet_subset_food \
  --output-path outputs/joint_eval_summary.json
```

## Taxonomy configs

Three 27-class tree layouts are provided in `configs/`:

| Config | Level-1 groups | Use case |
|--------|----------------|----------|
| `tree_27cls.json` | animal, vehicle, artifact | Original 3-group hierarchy |
| `tree_27cls_food.json` | animal, vehicle, food | Food taxonomy experiments |
| `tree_27cls_structure_place.json` | animal, vehicle, structure_place | Structure/place variant |

Each config defines 27 ImageNet synsets with a 3-level label hierarchy and points to the Hugging Face dataset mirror.

## Sample outputs

Pre-computed evaluation summaries are included in `outputs/`:

| File | End-to-end leaf accuracy | Description |
|------|--------------------------|-------------|
| `hen_eval_summary.json` | 93.26% | Classic modular HEN (artifact/animal/vehicle) |
| `hen_eval_summary_food.json` | 95.85% | Food taxonomy variant |
| `hen_eval_summary_food_3level.json` | 95.63% | 3-level routing with food taxonomy |
| `hen_eval_summary_food_3level_feline_aircraft_improved.json` | 95.63% | Improved feline/aircraft leaf experts |
| `hen_eval_summary_structure_place.json` | 92.30% | Structure/place taxonomy |
| `hen_eval_summary_structure_place_resnet34_e50.json` | 92.30% | ResNet34 backbone, 50 epochs |

Example excerpt from the classic modular HEN evaluation:

```json
{
  "router_acc": 98.59,
  "expert_oracle_acc": 94.30,
  "end_to_end_leaf_acc": 93.26,
  "per_group": {
    "animal":  { "end_to_end_acc": 95.78 },
    "vehicle": { "end_to_end_acc": 96.00 },
    "artifact": { "end_to_end_acc": 88.00 }
  }
}
```

## Reports and presentation

Open these in a browser (no server required):

- [Project presentation](docs/presentation.html) — architecture overview and headline results
- [Flat CNN vs HEN report](docs/reports/flat_vs_hen_report_20260501_en.html) — full comparative analysis
- [Progress report (Apr 2026)](docs/reports/progress_report_20260416_en.html)

## Google Colab

For a GPU-backed run without local setup:

1. Upload this repository to GitHub (or fork it).
2. Open [colab/HEN_Colab.ipynb](colab/HEN_Colab.ipynb) in Colab.
3. Set `HEN_REPO_URL` to your repo URL, or edit the `REPO_URL` variable in the notebook.
4. Enable **Runtime → Change runtime type → GPU**.
5. Run all cells. `FAST_MODE=True` runs a quick smoke test; set `FAST_MODE=False` for the full experiment.

A detailed experiment notebook is also available at [colab/HEN_Final_Experiments_Report.ipynb](colab/HEN_Final_Experiments_Report.ipynb).

**Modular HEN** splits this into a router (level-1) and separate expert models per group. **Joint HEN** shares one backbone with three classification heads trained jointly. **Coarse-to-fine HEN** progressively refines predictions through the hierarchy.

## License

This project is released for academic use. Dataset images are subject to the [ImageNet license](https://image-net.org/download.php).
