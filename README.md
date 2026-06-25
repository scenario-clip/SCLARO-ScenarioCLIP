# SCLARO Dataset & ScenarioCLIP
 
This repository accompanies our WACV 2027 Datasets & Evaluations Track
submission. It contains two components:
 
- **[`SCLARO_Dataset/`](./SCLARO_Dataset)** — the data generation
  pipeline used to construct the SCLARO (Scene-Contextual Localisation
  of Actions, Relations & Objects) Dataset across its five constituent
  sources (CC3M, OpenPSG, PVSG, Multi-Moments in Time, KITTI2015).
- **[`ScenarioCLIP/`](./ScenarioCLIP)** — the reference benchmark model
  used to evaluate the dataset: a hierarchical tri-level vision-language
  model with disentangled global, object, and relation encoders and
  asymmetric EMA-based knowledge distillation.
The released SCLARO Dataset itself (annotations, relation-focused
regions, and train/val/test splits) is available on Hugging Face
Datasets at `[HF_DATASET_URL]`.
 
## Repository Structure
 
```
.
├── SCLARO_Dataset/      # Dataset generation pipeline (Stage 1-3, per source)
│   └── README.md        # Pipeline-specific documentation
│
└── ScenarioCLIP/         # Benchmark model: pretraining, evaluation, ablations
    └── README.md         # Model-specific documentation
```
 
Each subdirectory has its own README with detailed setup and usage
instructions specific to that component.