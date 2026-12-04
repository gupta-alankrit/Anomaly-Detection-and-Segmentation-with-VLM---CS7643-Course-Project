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
| `cache_dino_features.py` | Stage 0: cache DINOv2-L/14 features |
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

## Cross-dataset ablations

After the ordinary 518 px feature caches are ready, run one configuration per command.
To compare inference shot counts using the exact VLM and all three SAM heads from a completed baseline:

```bash
for shots in 0 1 2 4; do
    python run_ablation.py --direction mvtec_to_visa --mask-head sam --no-multiscale \
        --shots "$shots" --reuse-baseline --reuse-sam-heads
done
```

To evaluate the shared CLIP patch maps directly on the reverse transfer:

```bash
python run_ablation.py --direction visa_to_mvtec --mask-head clip-patches --multiscale --shots 2 --reuse-baseline
```

To measure the contribution of image-specific Qwen conditioning, train the same CLIP head twice:

```bash
for conditioning in --seg --no-seg; do
    python run_ablation.py --direction mvtec_to_visa --mask-head clip "$conditioning" --shots 0 --reuse-baseline
done
```

The learned CLIP head adds a trainable correction to the scaled patch map. It scores each normalized final-layer query patch embedding and its matched-reference residual using two weight vectors predicted from the prompt. The query embeddings are available at every shot count. With `--seg` (default for learned heads) the prompt is the Qwen state. With `--no-seg` the model learns one shared prompt. Both use identical visual inputs, loss and training schedule. Compare the `clip_query+seg` and `clip_query` rows across their run folders using ungated pixel metrics. The same flags control SAM's sparse prompt. Qwen still produces the Yes/No score for the end-to-end metrics in either setting.

To compare the SAM decoder with the convolutional decoder from `arch/dino_mask_head.py`, use the same completed transfer VLM for both runs.

```bash
for head in sam dino; do
    python run_ablation.py --direction mvtec_to_visa --mask-head "$head" --shots 1 --reuse-baseline
done
```

Both arms receive the frozen SAM ViT-B image embedding, the same CLIP ViT-L/14 reference map and residuals, and the same Qwen prompt projection. They share the sampling, optimizer rates, loss, three training seeds and 256 × 256 targets. SAM fine-tunes its pretrained two-way attention decoder. The `dino` arm adds the dense prompt to the image grid, uses the sparse prompt for FiLM (channel-wise scale and shift), and trains four transposed-convolution blocks from scratch. These blocks expand the 64 × 64 grid to 1024 × 1024 before resizing logits to 256 × 256. The standalone `DinoMaskHead` also accepts DINO patches and adapted normal/anomaly text embeddings. The ablation bypasses that input path to keep the backbones fixed.

Compare the `seg+map+residual` and `dino+seg+map+residual` rows in the two `summary.csv` files. Use ungated `p_aupr` and `dice` for segmentation quality. The per-seed, per-category and per-reference rows in `results.csv` support paired comparisons. A gap includes the effect of SAM decoder pretraining.

### Cross the embedding encoder with the mask decoder

With a completed transfer VLM checkpoint, run all four combinations on the same split, shots and training seeds.

```bash
for embedding in clip dino; do
    for head in sam dino; do
        python run_ablation.py --direction mvtec_to_visa --embedding "$embedding" \
            --mask-head "$head" --shots 1 --reuse-baseline
    done
done
```

Explicit `--embedding clip` selects OpenAI CLIP ViT-L/14. `--embedding dino` selects DINOv2-L/14 (`facebook/dinov2-large`). Each encoder supplies both query and reference patches throughout segmentation. The decoder's image input uses L2-normalized block-24 query patches, a trainable 1 × 1 projection from 1024 to 256 channels, and bilinear resizing from 37 × 37 to 64 × 64. The anomaly map and reference residuals use blocks 6, 12, 18 and 24 with the same patch matching, padding and resolution. Each encoder uses its own pretrained input normalization. Qwen sees the same RGB images and supplies the language state and Yes/No score in all four arms. The `--mask-head clip` query scorer and `clip-patches` map-only arm also accept either embedding.

To precompute the DINO caches directly, run `python cache_dino_features.py --dataset visa` and `python cache_dino_features.py --dataset mvtec`. The default size is 518 px. For multiscale, repeat both commands with `--size 252` and `--size 140`. Rerunning the same command resumes from its saved progress.

The runner builds each encoder's caches once per dataset and resolution and shares them across heads. Allow roughly 180 GB for an additional 518 px encoder cache across VisA and MVTec. Multiscale also caches 252 and 140 px features for reference matching. Omitting `--embedding` selects the original SAM image embedding plus CLIP reference features and preserves the original run paths. Use `--reuse-baseline` to share the VLM. The original SAM head checkpoints lack the learned patch projection and only apply to the original inputs.

Explicit runs have a `clip_emb_` or `dino_emb_` directory prefix. Their segmentation CSVs include `embedding` and `mask_head`. For each embedding, subtract the convolutional decoder's ungated P-AUPR or Dice from SAM's, pairing by seed, category and trial in `results.csv`. The difference between those two gaps measures how the decoder advantage changes with the embedding.

Omit both reuse flags to train from scratch. With only `--reuse-baseline`, the runner reads the final LoRA checkpoint for the chosen direction and trains three heads for the selected learned head. The patch-only arm requires no mask training. Add `--dry-run` to see every command and output path. Each combination writes under `results/final/ablations/<direction>/`, with the usual VLM states, generated text, per-query scores, per-category and per-seed segmentation metrics, and text summary. The checkpoint and head reuse options read from the original transfer folder.

- **Shots** apply only at inference. Training keeps the baseline one-reference pairs. Each nonzero-shot trial uses one fixed set of distinct healthy training images per target category for both Qwen and patch matching. Two- and four-shot sets extend the same trial's one-shot reference. Zero-shot scores each query once, supplies only the query to Qwen, and zeros reference distances and residuals.
- **By default, all heads** use the baseline ViT-L/14 layers at 518 px. Multiscale adds 252 and 140 px encodings aligned to the same patch grid. Matching averages cosine similarities across scales before choosing the reference patch at each layer. The runner builds these smaller, shared disk caches on first use.
- **Decoder comparison**. In every SAM evaluation, compare `CLIP patches alone` and `seg+map+residual` in the same `results.csv`. Both arms share the query, references, CLIP features, matching, VLM scores and ground truth. The patch-only arm outputs the scaled 256 × 256 CLIP distance map that SAM receives as a dense prompt. SAM also uses its image embedding, residual features and Qwen prompt during decoding. The ungated pixel metrics measure segmentation alone. The end-to-end columns apply the same VLM decision to both arms.
- **Binary masks**. Patch-only Dice and healthy area use a fixed cutoff of log(2) on the scaled map (twice the median patch distance before interpolation). SAM uses its usual zero-logit cutoff. P-AUPR and P-AUROC use continuous scores. At zero shots the reference-distance map is zero everywhere, giving an empty patch-only mask.
- **Existing runs**. After a baseline finishes, run `python evaluate.py --name mvtec_to_visa --out decoder_comparison` (or use `visa_to_mvtec`) to write prefixed CSVs using its saved VLM states and SAM heads. Earlier ViT-B/16 experiments retain their original run directories. New standalone patch-only runs use the `clip_patches_` prefix.
