# SCLARO Dataset Generation Pipeline

This repository contains the data generation pipeline used to construct the
**SCLARO (Scene-Contextual Localisation of Actions, Relations & Objects)
Dataset**.

The released dataset (annotations, relation-focused regions, and
train/val/test splits) is available on Hugging Face Datasets at
`[HF_DATASET_URL]`. **This repository contains the
code used to generate those annotations; it does not contain the source
images or the released dataset itself.**

## Overview

SCLARO is constructed from five publicly available sources: **CC3M**,
**OpenPSG**, **Panoptic Video Scene Graph (PVSG)**, **Multi-Moments in
Time (MMT)**, and **KITTI2015**. Each image is annotated with:

1. A global **action caption** describing the primary activity in the scene.
2. A list of **objects** with bounding boxes.
3. A set of **relation triplets** `(object1, relation, object2)`, each
   linked to a spatially grounded **relation-focused region**.

Annotations are produced via a three-stage pipeline:

- **Stage 1 — Structured Scene Annotation**: an open-weight VLM
  (Ovis-Gemma 9B) generates the action label, object list, and relation
  triplets for each image, given a custom prompt.
- **Stage 2 — Object Localisation**: GroundingDINO predicts bounding
  boxes for the objects identified in Stage 1.
- **Stage 3 — Focused Region Construction**: SAM generates segmentation
  masks for the localised objects, which are then spatially blended
  using RBF-based weighting to produce relation-focused regions that
  highlight the spatial context of each relation triplet.

Wherever available, ground-truth labels are reused (e.g., action classes in Multi-Moments in Time, and relations in OpenPSG and PVSG).

## Repository Structure

Each constituent source has its own pipeline implementation. The three
stages share a common structure across sources, but were implemented as
independent scripts per source rather than a single unified pipeline
(reflecting how the dataset was actually constructed).

```
.
├── cc3m/
│   ├── gemma.py              # Stage 1
│   ├── grounding_dino.py     # Stage 2
│   ├── grounding_sam.py      # Stage 3 
│   ├── combine.py            # Merges per-image outputs into metadata.json / classes.json
│   ├── promptTemplate.py     # Stage-1 VLM prompt(s)
│   ├── extract_tars.sh       # Utility: extracts downloaded CC3M tar archives
│   └── dataloaders/
│       └── cc3m_dataset.py
│
├── src/                      # OpenPSG (built on MS-COCO images)
│   ├── gemma.py
│   ├── grounding_dino.py
│   ├── grounding_sam.py
│   ├── mapping.py            # Object-color-map + vocabulary aggregation utility
│   ├── visualisation.py      # Pipeline-stage visualisation utilities
│   ├── promptTemplate.py
│   ├── mmt_combine/
│   │   └── combine.py        # Merges Multi-Moments in Time outputs (see note below)
│   └── dataloaders/
│       ├── coco_dataset.py
│       └── vanilla_dataset.py  # Single-demo-image dataset, for pipeline testing
│
├── PVSG_Dataset/              # Panoptic Video Scene Graph (VidOR + EpicKitchen sub-sources)
│   ├── gemma.py              
│   ├── action_caption.py      # Fills in action label + dense caption via VLM
│   ├── grounding_dino.py
│   ├── grounding_sam.py
│   ├── classes.py             # Vocabulary construction
│   ├── combine.py             # Merges per-image outputs
│   ├── make_classes_json.py   # Post-filters the object vocabulary
│   └── dataloaders/
│       ├── vidor_dataset.py
│       └── epic_kitchen_dataset.py
│
└── KITTI2015/                 # Stereo driving scenes (training/image_2, training/image_3)
    ├── gemma.py
    ├── grounding_dino.py
    ├── grounding_sam.py
    ├── combine.py
    ├── promptTemplate.py
    └── dataloaders/
        └── kitti_dataset.py
```

**Note on Multi-Moments in Time (MMT)**: MMT's Stage-1/2/3 generation
reuses `src/`'s `gemma.py` / `grounding_dino.py` / `grounding_sam.py`
(dispatched via a `root_dir` substring check), with its own dataloader.
Only the final metadata-combination step (`mmt_combine/combine.py`) has
a dedicated script.

## Usage

Each source's pipeline is run in the same order: Stage 1 → Stage 2 →
Stage 3 → combine. For example, for CC3M:

```bash
cd cc3m

python gemma.py \
    --root_dir /path/to/cc3m \
    --storage_dir /path/to/output \
    --classes_path /path/to/classes.json \
    --start_chunk 0 --end_chunk 1

python grounding_dino.py \
    --root_dir /path/to/cc3m \
    --storage_dir /path/to/output \
    --classes_path /path/to/classes.json \
    --start_chunk 0 --end_chunk 1

python grounding_sam.py \
    --root_dir /path/to/cc3m \
    --storage_dir /path/to/output \
    --classes_path /path/to/classes.json \
    --start_chunk 0 --end_chunk 1

python combine.py \
    --results_dir /path/to/output \
    --image_root_dir /path/to/cc3m \
    --output_dir /path/to/output
```

Each source's own scripts document their specific required arguments
via `--help`; consult the docstring at the top of each script for
source-specific notes.

## Requirements

This pipeline depends on:
- `torch`, `torchvision`
- `transformers`
- `Pillow`, `opencv-python`, `scipy`, `numpy`, `matplotlib`
- `tqdm`

GPU access is required for all three stages; the pipeline was run on
NVIDIA GPUs with CUDA.