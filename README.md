# FlawTrace

Vision-language anomaly detection and segmentation with one healthy reference image.

Given a healthy reference image and a query image of the same kind of object, FlawTrace produces three outputs:

1. **Label**: is the query anomalous or normal (the model's Yes/No answer).
2. **Text**: a sentence naming the object and the type of defect.
3. **Mask**: the defective pixels.

It is trained on the categories of one dataset and tested on categories it has never seen.

## Pipeline

| Stage | What it does | Trained? |
|---|---|---|
| CLIP ViT-L/14 at 518 px | Compares each query patch with its most similar reference patch (layers 6, 12, 18, 24). Gives an anomaly map and the difference features ("backbone features"). | No |
| Qwen3-VL-2B + LoRA | Sees the reference, the query and a question. Answers `Yes. This {name} has a defect: {types}. <SEG>` or `No. This {name} has no defect.` | LoRA only |
| SAM ViT-B mask decoder | Draws the mask. Prompts: the hidden state of `<SEG>`, the anomaly map and the difference features. | Decoder and prompt layers |

The label is the VLM's first answer word. The mask is emptied when the VLM answers No.

## Setup

    pip install -r requirements.txt

Datasets, caches and results are looked up under one root folder: the folder that contains this repository,
or `FLAWTRACE_ROOT` if that variable is set. All paths are listed at the top of `config.py`.

| Path under the root | Content |
|---|---|
| `baselines/adaptclip/datasets/visa/` | VisA with `split_csv/1cls.csv` and each category's `image_anno.csv` |
| `baselines/adaptclip/datasets/mvtec/` | MVTec AD with `meta.json` (as written by AdaptCLIP's dataset preparation) |
| `data/feature_cache/` | Cached CLIP and SAM features (written by this code; about 190 GB for both datasets) |
| `data/hf_cache/` | Downloaded Qwen3-VL weights |
| `results/final/<run name>/` | Checkpoints and results of every run |

## Run

Cache the CLIP features once per dataset:

    python cache_clip_features.py --dataset visa
    python cache_clip_features.py --dataset mvtec

Then run one of the three settings. Each script runs every stage and can be restarted at any point.

| Script | Trained on | Tested on |
|---|---|---|
| `run_within_visa.sh` | 8 VisA categories | cashew and pcb1 (VisA) |
| `run_visa_to_mvtec.sh` | all 12 VisA categories | all 15 MVTec AD categories |
| `run_mvtec_to_visa.sh` | all 15 MVTec AD categories | all 12 VisA categories |

The stages, if you prefer to run them one by one:

    python train_vlm.py  --train visa --name visa_to_mvtec   # 1. train the LoRA
    python run_vlm.py    --name visa_to_mvtec                # 2. Yes/No results, text check, <SEG> states
    python train_mask.py --name visa_to_mvtec                # 3. train the mask head (three seeds)
    python evaluate.py   --name visa_to_mvtec                # 4. test the complete pipeline
    python evaluate_text.py --name visa_to_mvtec             #    label and text measures

A 32 GB GPU is enough; the VLM stages use the most memory (up to about 18 GB).

## Measures

All are defined in `metrics.py`.

| Output | Measures |
|---|---|
| Label | I-AUROC, accuracy, balanced accuracy, precision, recall, F1 |
| Text | ROUGE-L and exact match of the defect type |
| Mask | P-AUPR, P-AUROC, Dice, mask area on healthy images |

Each measure is computed per category and reference image, then averaged over categories. Results are
reported as mean ± SD over three mask-head seeds, each averaged over the reference images.
`summary.csv` and `text_summary.csv` in the run folder hold the final tables.

## Files

| File | Content |
|---|---|
| `config.py` | Paths, prompts and every setting |
| `data/datasets.py` | Records, defect types, fixed lists of (query, reference) pairs |
| `data/mask_inputs.py` | Collects a pair's SAM features, `<SEG>` state, anomaly map and true mask |
| `arch/vlm.py` | The VLM: loss, Yes/No score, `<SEG>` state |
| `arch/clip_features.py` | Anomaly map and difference features |
| `arch/sam_head.py` | Mask head and its loss |
| `metrics.py` | Every reported measure |
| `cache_clip_features.py` | Stage 0: cache CLIP features |
| `train_vlm.py`, `run_vlm.py` | Stages 1 and 2: the VLM |
| `train_mask.py` | Stage 3: the mask head |
| `evaluate.py`, `evaluate_text.py` | Stage 4: results |

## Switches

| Switch | Script | Effect |
|---|---|---|
| `--no-residual` | `train_mask.py` | Mask head without backbone features |
| `--no-seg` | `train_mask.py` | Mask head without the `<SEG>` state |
| `--no-map` | `train_mask.py` | Mask head without the anomaly map |
| `--layers 24` | `evaluate.py` | Anomaly map from other CLIP layers |
| `--steps 0` | `train_vlm.py` | Original VLM, no LoRA training |
| `--no-reference` | `train_vlm.py` | VLM sees only the query image |
| `--no-type` | `train_vlm.py` | Answer without the defect type |
