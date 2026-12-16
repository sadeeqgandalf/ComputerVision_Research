# SAM 3 and SAM 3.1 tracking benchmark

On 174 pedestrian occlusions with two-sided ground truth and a pre-occlusion ID in both models, **SAM 3 kept the ID in 168 cases and SAM 3.1 in 114**. The [event audit](occlusion/RESULTS.md) explains why 245 candidate events became 174 paired comparisons.

![Same-ID recovery on MOTS20 by duration, with bootstrap intervals](occlusion/evidence/scoreable.png)

| Question | Start here |
|---|---|
| How were predictions generated and evaluated? | [Protocol](PROTOCOL.md) · [Inference and conversion](run_sam_mots.py) |
| How did the models compare on full sequences? | [TrackEval scores](report/results_summary.csv) · [Breakdown](report/results_per_sequence.csv) |
| Which identities survived occlusion? | [Scoring definitions](occlusion/OCCLUSION_PROTOCOL.md) · [Binned outcomes](occlusion/evidence/events.csv) |
| Can motion correct switches? | [Kalman relinking results](ekf/README.md) · [Implementation](ekf/ekf_relink.py) |

Run from this directory with [uv](https://docs.astral.sh/uv/) to regenerate both analyses without downloading videos or weights:

```bash
uv run --no-project --python 3.13 --with-requirements occlusion/requirements.txt python occlusion/replicate.py
```
