# Does the same person keep the same ID?

On **174 pedestrian occlusions tracked beforehand by both models**, SAM 3 kept
the same identity 168 times (96.6%) and SAM 3.1 kept it 114 times (65.5%).
The paired gap is **31.0 percentage points** (95% person-bootstrap interval
23.2–39.3). This compares the two [recorded model configurations](../PROTOCOL.md)
on four MOTS20 training sequences. It is not a test-server score.

![Paired outcomes: 113 both, 55 only SAM 3, 1 only SAM 3.1, 5 neither](evidence/paired.png)

## How the denominator changes the answer

MOT17 supplies per-frame visibility, including when a person disappears.
MOTS20 supplies the masks needed to score tracker identity. The [linker](occlusion_analysis.py)
matched 204 of 228 people across these annotations. Of those linked, 102 had
at least one qualifying occlusion, for 245 events. The other 24 unlinked people
are absent from the analysis, including 14 in MOTS20-11.

The original method treated a missing post-occlusion match as a loss. Inspecting the
failures revealed that **39 events lack a ground-truth mask in one or both search
windows**. This includes all six original SAM 3 losses. No model can match a
nonexistent mask. The November amendment removes these events *before* looking
at model outcomes. It was a post hoc change; both versions are retained.

| Population | SAM 3 kept / eligible | SAM 3.1 kept / eligible |
|---|---:|---:|
| [Original: 245 events](evidence/original.json), per-model pre-ID | 190/203 (93.6%) | 114/180 (63.3%) |
| [Amended: 206 scoreable events](evidence/scoreable.json), per-model pre-ID | 190/197 (96.4%) | 114/174 (65.5%) |
| Amended, **same 174 events** with both pre-IDs | 168/174 (96.6%) | 114/174 (65.5%) |
| Visible for 1 second, tracker-specific control windows | 512/522 (98.1%) | 443/468 (94.7%) |

The original paired comparison included 180 events; removing six jointly lost
events leaves the same discordant counts, 55 to 1. The historical event-level
McNemar p-value is 1.58 × 10⁻¹⁵. Repeated events share people, so the primary
uncertainty estimate resamples the **76 paired people** instead. Omitting one
video at a time leaves a gap of 29.1–36.1 points. These are sensitivity checks
within the same four scenes, not evidence of generalization to other cameras.

## What failed

| Scoreable events, per tracker | Kept | Switched | Lost | No pre-ID | Recovery (95% interval) |
|---|---:|---:|---:|---:|---:|
| SAM 3 | 190 | 7 | 0 | 9 | 96.4% (93.6–98.6) |
| SAM 3 + EKF | 188 | 9 | 0 | 9 | 95.4% (92.4–98.1) |
| SAM 3.1 | 114 | 56 | 4 | 32 | 65.5% (56.6–73.6) |
| SAM 3.1 + EKF | 126 | 44 | 4 | 32 | 72.4% (64.0–80.3) |
| TrackR-CNN reference | 51 | 117 | 9 | 29 | 28.8% (20.9–36.8) |

Recovery = kept / (kept + switched + lost). The most frequent SAM 3.1 failure
was a different ID on a matched person: **56 switches versus four losses**.
This describes the outputs; it does not establish a particular memory mechanism.
The [motion relinker](../ekf/README.md) recovered 12 more identities for SAM 3.1
but two fewer for SAM 3. It only changes IDs. These event switches differ from
TrackEval's frame-level IDSW metric.

**Example, events 15 and 16 in the [ledger](evidence/events.csv):** on MOTS20-02,
person 26, SAM 3 returned ID 14 on both sides of both occlusions. SAM 3.1 went
from ID 9 at frame 415 to ID 83 at frame 434, then from 83 at frame 457 back
to 9 at frame 472. A later recovery cannot undo the first wrong association.
IDs here omit the pedestrian class offset of 2000 in the MOTS text files.

![Recovery by duration and visible-window control](evidence/scoreable.png)

For occlusions of at least 2 s the comparison is just **19/23 versus 9/22**,
with wide intervals (66.7–95.8% and 20.0–62.5%). The [original chart](evidence/original.png)
used 19/26 and 9/25. The control windows differ by tracker. They are descriptive,
not an intervention on visibility.

One coverage issue matters: the [SAM 3.1 run log](../pod_results/trackers/mots_challenge/SAM3.1/run_info_w1.json)
records 837 input frames for MOTS20-05, but its last exported pedestrian mask is
at frame 747. No pre-ID means no contribution to the paired rate. Excluding
this entire sequence gives a 29.1-point paired difference.

## Reproduce without weights or video

From `sam_mots_benchmark/`, with [uv](https://docs.astral.sh/uv/):

```bash
uv run --no-project --python 3.13 --with-requirements occlusion/requirements.txt python occlusion/replicate.py
```

This recalculates both tables, duration, depth and sequence breakdowns, the
paired comparisons, intervals and control results from [binned events](evidence/events.csv)
and [control counts](evidence/controls.csv). It fails if either JSON disagrees.
The [linking report](evidence/linking.json) requires the original masks to verify.
The public ledger contains no masks, source frames or frame-by-frame predictions.

## Re-score from the private inputs

Use the [protocol](OCCLUSION_PROTOCOL.md) and [benchmark setup](../PROTOCOL.md)
for sequence names, hashes and inference settings. Install the pinned packages in
`occlusion/requirements.txt`, plus `filterpy` and `opencv-python-headless` for
the EKF. Set `TE` to the extracted TrackEval `data` directory, `MOT17` to the
MOT17 labels' `train` directory and `TRACKERS` to a local directory containing
`SAM3/data/MOTS20-*.txt` and `SAM3.1/data/MOTS20-*.txt`.

```bash
GT="$TE/gt/mot_challenge/MOTS-train"
export MOTS_GT="$GT"
REF="$TE/trackers/mot_challenge/MOTS-train/track_rcnn"
python ekf/ekf_relink.py mots "$TRACKERS/SAM3" "$TRACKERS/SAM3_EKF"
python ekf/ekf_relink.py mots "$TRACKERS/SAM3.1" "$TRACKERS/SAM3.1_EKF"
python occlusion/occlusion_analysis.py --mots-gt "$GT" --mot17 "$MOT17" \
  --trackers "$TRACKERS" --reference "$REF" \
  --names SAM3 SAM3_EKF SAM3.1 SAM3.1_EKF track_rcnn --out occlusion/results/all
python occlusion/replicate.py --from-raw occlusion/results/all --evidence occlusion/results/rebuilt
python occlusion/diagnose_failures.py --mots-gt "$GT" --mot17 "$MOT17" \
  --trackers "$TRACKERS" --events occlusion/results/all/events.csv --out occlusion/results/diagnosis
```

The December replication reused saved SAM predictions and regenerated the EKF
outputs (eight files, byte-identical). Both scoring passes reproduced the stored
event outcomes and intervals. The diagnosis independently checks all 490 base-model
outcomes against the unfiltered ledger. `render_examples.py` creates local filmstrips;
`detector_check.py` is a separate exploratory SAM 3 image-model diagnostic, not
part of the scoring path. Its association proxy compares against **post-update**
masks and cannot identify the cause of a switch.
