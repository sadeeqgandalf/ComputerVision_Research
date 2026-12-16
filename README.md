# SAM 3 vs. SAM 3.1: tracking through occlusion

[![Occlusion benchmark](https://github.com/sadeeqgandalf/ComputerVision_Research/actions/workflows/occlusion.yml/badge.svg)](https://github.com/sadeeqgandalf/ComputerVision_Research/actions/workflows/occlusion.yml)

**When a pedestrian disappears and returns, does the tracker give them the same ID?** I compared two promptable video segmentation models, measured identity recovery around individual occlusions, and tested whether a motion filter could repair broken tracks.

On the **same 174 occlusions** in four MOTS20 training videos, SAM 3 kept the ID **168 times** and SAM 3.1 kept it **114 times**. The gap was **31.0 percentage points** (95% person-bootstrap interval 23.2–39.3). Both models tracked the person before each of these events, and ground-truth masks were available on both sides.

![174 paired events. Both models kept the ID in 113, only SAM 3 in 55, only SAM 3.1 in one and neither in five.](sam_mots_benchmark/occlusion/evidence/paired.png)

[Results and failure examples](sam_mots_benchmark/occlusion/RESULTS.md) · [Scoring protocol](sam_mots_benchmark/occlusion/OCCLUSION_PROTOCOL.md) · [Event ledger](sam_mots_benchmark/occlusion/evidence/events.csv) · [EKF relinker](sam_mots_benchmark/ekf/README.md)

## Reproduce the analysis

With [uv](https://docs.astral.sh/uv/), run this from the repository root. No GPU, checkpoint or dataset download is required for the event-level audit.

```bash
uv run --no-project --python 3.13 --with-requirements sam_mots_benchmark/occlusion/requirements.txt python sam_mots_benchmark/occlusion/replicate.py
```

The audit regenerates both scoring variants and checks them against the published results. [Instructions for re-scoring from masks](sam_mots_benchmark/occlusion/RESULTS.md#re-score-from-the-private-inputs) cover the separate data and prediction requirements.

## What changed the conclusion?

- **Missing annotations looked like tracker losses.** I linked MOT17 visibility to MOTS20 masks and found 245 occlusions. Of these, 39 lacked masks in a search window. Filtering them left 206 scoreable events. With each model's own pre-occlusion matches, the rates were 190/197 (SAM 3) and 114/174 (SAM 3.1). The paired comparison above uses the intersection. [Both versions and denominators](sam_mots_benchmark/occlusion/RESULTS.md#how-the-denominator-changes-the-answer) are available.
- **A new ID was more common than a missing person.** In the amended event analysis SAM 3.1 switched IDs 56 times and failed to match the person after the occlusion four times. The same person can contribute several events, so I resampled people, not individual frames.
- **Motion helped one model and hurt the other.** The extended Kalman filter changed only IDs. On MOTS20, SAM 3.1's full-sequence HOTA rose from 61.5 to 62.9 and ID switches fell from 152 to 109. SAM 3's HOTA fell from 72.6 to 71.2. [Experiments and trade-offs](sam_mots_benchmark/ekf/README.md).

## Full-sequence benchmark

These [TrackEval results](sam_mots_benchmark/report/results_summary.csv) use complete sequences, not just occlusion events. Each cell reports **HOTA / ID switches**. Higher HOTA and fewer switches are better.

| Dataset and class | SAM 3 | SAM 3.1 | TrackR-CNN reference |
|---|---:|---:|---:|
| KITTI-MOTS validation · car | 82.6 / 4 | 74.6 / 22 | 72.3 / 94 |
| KITTI-MOTS validation · pedestrian | 69.8 / 5 | 63.3 / 6 | 42.1 / 78 |
| MOTS20 train · pedestrian | 72.6 / 66 | 61.5 / 152 | 45.1 / 315 |

I ran zero-shot, class-name prompts on 2,981 KITTI-MOTS validation frames and 2,862 MOTS20 training frames. These scores describe the two [specific configurations](sam_mots_benchmark/PROTOCOL.md). They do not establish why the versions differ. [Per-sequence scores](sam_mots_benchmark/report/results_per_sequence.csv) · [Inference and MOTS conversion](sam_mots_benchmark/run_sam_mots.py) · [Evaluation wrapper](sam_mots_benchmark/trackeval_run.py).

## Earlier open-vocabulary demos

The following experiments explore text and geometric prompts on KITTI tracking and BDD100K. Their short clips are separate from the quantitative benchmark.

![SAM 3 video PCS + tracking on KITTI tracking sequence 0019, 8 noun-phrase prompts, 20 frames](outputs/kitti_sam3_video/0019_explore_track_preview.jpg)

*Middle frame of a 20-frame KITTI sequence 0019 clip (frames 188-207) segmented and tracked with eight text prompts. Each mask is labelled `<object id>:<noun phrase>`. Produced by `scripts/run_sam3_kitti_video.py`.*

### Demo capabilities

- Runs SAM 3 text-prompted (noun-phrase) segmentation on BDD100K images, including optional positive/negative box prompts, and renders ground truth beside predictions (`scripts/run_sam3_bdd_demo.py`).
- Runs SAM 3 video PCS plus tracking on KITTI tracking sequences, one noun phrase at a time, then merges the resulting masklets into one global object-ID space (`scripts/run_sam3_kitti_video.py`).
- Uses open-vocabulary prompts that are not in the BDD or KITTI label sets (for example "bridge", "gas station pump", "license plate", "storefront", "umbrella").
- Checkpoints masks and per-concept object counts after every prompt, so a long run that crashes still leaves usable partial output.
- Runs on CUDA, or on CPU/Apple Silicon through a small compatibility layer added to the vendored SAM 3 code.

### Demo implementation

| Item | Where |
|---|---|
| BDD100K PCS demo: text prompts, geometric +/- box prompts, GT-vs-prediction side-by-side rendering | `scripts/run_sam3_bdd_demo.py` |
| KITTI video PCS + tracking driver: multi-noun-phrase loop, masklet merge into global IDs, per-prompt checkpointing, overlay video writer, `--from-masks` re-render without inference | `scripts/run_sam3_kitti_video.py` |
| Noun-phrase prompt list used for a longer KITTI run | `scripts/sam3_kitti_prompts.txt` |
| Non-CUDA support patches inside vendored SAM 3: CPU/MPS device selection, `.cuda()` redirect shim, Triton-free EDT fallback | `sam3/sam3/model/device_utils.py`, `sam3/sam3/model/edt.py`, `sam3/sam3/model_builder.py` |
| Setup notes (Apple Silicon) | `SAM3_SETUP.md` |
| Example outputs (7 BDD side-by-side images, 2 KITTI previews, 1 concept-count JSON) | `outputs/` |

## Third-party code (vendored, not written by me)

| Directory | Upstream | Licence |
|---|---|---|
| `sam3/` | Meta SAM 3 ("Segment Anything with Concepts"), see `sam3/README.md` | SAM License (Meta), `sam3/LICENSE` |
| `TrackEval/` | Jonathon Luiten's TrackEval (HOTA, CLEAR MOT, Identity, KITTI/MOTS/BDD runners) | MIT, `TrackEval/LICENSE` |

All credit for the models, training code and evaluation metrics belongs to their authors. The SAM License governs use and redistribution of `sam3/` and the model weights; read it before reusing them. The patches listed above are the only changes I claim in `sam3/`.

## Open-vocabulary demo pipeline

```mermaid
flowchart LR
    A[KITTI tracking frames<br/>PNG] --> B[Select clip<br/>--start / --num-frames]
    B --> C[SAM 3 video predictor<br/>start_session]
    P[Noun phrases<br/>text prompts] --> D
    C --> D[add_prompt on frame 0<br/>propagate_in_video<br/>one phrase at a time]
    D --> E[Merge masklets<br/>global object IDs + concept map]
    E --> F[masks .pkl + concepts .json<br/>checkpoint per phrase]
    E --> G[Overlay mp4 + preview jpg]
```

The BDD demo is the single-image variant: image, text prompt (optionally plus +/- boxes), SAM 3 image model, side-by-side PNG.

## Running the demos

### 1. Environment

SAM 3 upstream requires Python 3.12+, PyTorch 2.7+ and a CUDA 12.6+ GPU (see `sam3/README.md`). On Apple Silicon the repo falls back to CPU (see `SAM3_SETUP.md`).

```bash
python3.12 -m venv .venv_sam3 && source .venv_sam3/bin/activate
# CUDA host (per sam3/README.md):
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
# Mac / CPU: install the default torch build from PyPI instead
pip install -e sam3
pip install opencv-python pillow numpy
```

`opencv-python`, `pillow` and `numpy` are imported by the scripts; I have not verified that `pip install -e sam3` pulls them in, so they are listed explicitly. `ffmpeg` is optional (used for H.264 output; otherwise OpenCV's `mp4v` writer is used).

### 2. Weights

SAM 3 weights are gated on Hugging Face and are not in this repo.

1. Request access at https://huggingface.co/facebook/sam3 and wait for approval.
2. Create a read token at https://huggingface.co/settings/tokens, then `hf auth login`.
3. The image model is built with `load_from_HF=True`, so it downloads on first run. The video script calls `build_sam3_predictor(version="sam3", ...)` without a checkpoint path; I did not verify where it resolves weights from on a fresh machine.

### 3. Data layout

Datasets are not committed (`Research_Data/` is git-ignored). The scripts expect, relative to the repo root:

```
Research_Data/
  data_tracking_image_2/training/image_02/<seq>/000000.png ...   # KITTI tracking, e.g. <seq> = 0019
  BDD100K/
    hf_dgural_bdd100k/data/*.jpg                                 # images (preferred)
    images/100k/val_data/*.jpg                                   # fallback image dir
    labels/det_val_simplified.json                               # BDD detection labels
```

### 4. Run

```bash
# BDD100K image demo -> outputs/bdd_sam3_demo/
python scripts/run_sam3_bdd_demo.py
SAM3_PROMPT="bridge" SAM3_IMAGE=c0e631f4-cf85b543.jpg SAM3_CONF=0.3 python scripts/run_sam3_bdd_demo.py
# geometric refinement (normalised cx,cy,w,h)
SAM3_PROMPT="bridge" SAM3_IMAGE=c0e631f4-cf85b543.jpg \
  SAM3_POS_BOX=0.22,0.32,0.28,0.22 SAM3_NEG_BOX=0.88,0.40,0.10,0.18 python scripts/run_sam3_bdd_demo.py

# KITTI video PCS + tracking -> outputs/kitti_sam3_video/
python scripts/run_sam3_kitti_video.py --seq 0019 --prompts pedestrian --start 188 --num-frames 40
python scripts/run_sam3_kitti_video.py --seq 0019 --prompts-file scripts/sam3_kitti_prompts.txt --start 188 --num-frames 20
# re-render video from saved masks, no inference
python scripts/run_sam3_kitti_video.py --seq 0019 --start 188 --num-frames 20 --from-masks outputs/kitti_sam3_video/<stem>_masks.pkl
```

Device: `SAM3_DEVICE=cuda|mps|cpu` overrides auto-detection. The video script picks CUDA if available, otherwise CPU; MPS is redirected to CPU for video unless `SAM3_ALLOW_MPS_VIDEO=1`. The script's own timing note estimates about 3 s/frame/prompt on an A100-class GPU and about 25 s/frame/prompt on CPU (a rough hint printed by the script, not a benchmark).

Large outputs (`*.mp4`, `*.pkl`, `frames_*/`) are git-ignored; only previews and JSON are kept.

## Prompt exploration

What is recorded, from `outputs/kitti_sam3_video/0019_explore_concepts.json` (KITTI seq 0019, frames 188-207, confidence 0.3): number of unique masklets SAM 3 produced per prompt. These are detection/track counts, not accuracy.

| Prompt | Unique masklets |
|---|---|
| person | 33 |
| pedestrian | 19 |
| bicycle | 5 |
| backpack | 4 |
| storefront | 3 |
| car | 2 |
| umbrella | 0 |
| traffic light | 0 |

The overlap between "person" (33) and "pedestrian" (19) shows the same people being picked up under two phrases and given separate IDs by the merge step; the merge does not de-duplicate across concepts.

Qualitative BDD100K examples are in `outputs/bdd_sam3_demo/` (for example `c0e631f4-cf85b543_bridge_geo.png`, which shows a positive and a negative box prompt refining an open-vocabulary "bridge" mask).

### Demo limitations
- Prompts are applied on frame 0 only, so objects that enter later or are occluded at frame 0 can be missed.
- Short clips only (20-40 frames in the documented runs); one phrase per pass makes runs slow, especially on CPU.
- Cross-concept duplicates ("person" vs "pedestrian") are not merged.

## Tests

The CPU suite exercises occlusion boundaries, mask matching, bootstrap grouping, the public result tables, sensor fusion, distance-transform fallback and KITTI overlays. No SAM checkpoint is required. Install PyTorch for the overlay and distance-transform tests.

```bash
uv run --no-project --python 3.13 --with-requirements sam_mots_benchmark/occlusion/requirements.txt --with pytest --with opencv-python-headless --with torch python -m pytest -q tests
```

## Related work

[C++17 occlusion tracker](https://github.com/sadeeqgandalf/occlusion-tracker) · [Lunar tracking simulation](https://github.com/sadeeqgandalf/lunar-occlusion-tracking)
