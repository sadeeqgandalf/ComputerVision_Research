# Motion-aware, per-object memory inside SAM 3 (started 11 Nov 2026)

Code: `motion_memory.py` (installed at run time by `run_sam_mots.py --model sam3 --arch <letters>`; Meta's code
is not edited). Rules below were written before any result.

## Why
SAM 3 keeps 94% of identities through occlusion on MOTS20 train, but only 73% for hides of 2 s or more
(prof report, Table 2). Identity survives a hide only if the tracker's memory re-finds the object.

Found in the source today:
- Objects detected on the same frame share one tracker state (`sam3/model/sam3_video_base.py:1866`, one
  `init_state` per batch of new detections; on frame 0 that is every object).
- Memory frames are chosen once per state, by a score **averaged over all objects in it**
  (`sam3_tracker_base.py:508` `cal_mem_score` ends in `.mean()`; `:518` `frame_filter`; used at `:610-620` for
  spatial memory and `:719-726` for object pointers).
- The threshold is `mf_threshold = 0.01`, so a frame is dropped only when the averaged score is near zero. A
  hidden car's frames therefore enter its memory whenever the other cars in its state are visible.
- Mask choice: the highest predicted IoU of three candidates (`:363`); the object pointer comes from the chosen
  candidate's token (`:208` `use_multimask_token_for_obj_ptr=True`). No motion is used.

## Method (parts, for the ablation)
| letter | change | where | settings |
|---|---|---|---|
| P | memory frames scored and selected **per object**; each object's memory features and pointers gathered from its own frames | replaces `_prepare_memory_conditioned_features` (`:578`) on the inference path | SAM 3's own score and `mf_threshold` |
| K | Kalman filter per object on its box; candidate = argmax 0.15 x IoU(predicted box, candidate) + 0.85 x predicted IoU | wraps `sam_mask_decoder` (swaps two IoU values so SAM's own argmax at `:363` keeps our pick and its token) | SAMURAI defaults, ByteTrack noise, filterpy |
| M | a frame enters an object's memory only if object score > 0, predicted IoU > 0.5, Kalman IoU > 0 | admission rule inside P | SAMURAI defaults |

Without letters the installed module reproduces shipped SAM 3 exactly (smoke test below).

## Data and order (fixed)
1. **Practice only:** KITTI-MOTS `training_minus_val`, 12 sequences, 5,027 frames, prompts "car" and
   "pedestrian". Baseline: shipped SAM 3 outputs of 11 Oct (`ekf/_data/settings_exp/trackers_dev/kitti_mots/SAM3`).
2. Rows: SAM3, SAM3_P, SAM3_K, SAM3_PK, SAM3_PKM. Scored with TrackEval (same scripts, seqmap
   `training_minus_val`).
3. **Keep rule:** a part stays if it raises AssA for cars and pedestrians on practice and costs no more than 0.3
   HOTA in either class. Settings are not changed after seeing practice results except by a new, recorded
   round (this file gets a row per round).
4. Only then, the kept method once on KITTI-MOTS val and MOTS20 train, with the occlusion table (same ID by
   hide duration) beside HOTA. Test servers after that, once.

## Smoke test (Mac, MPS, KITTI 0001 first 30 frames, "car")
11 Nov, torch 2.14.0 on MPS, about 23 s per frame, 24 cars found in every run.
- Shipped vs module installed with no parts: **byte-identical** masks on all 30 frames.
- PKM: runs end to end, outputs differ from shipped; K changed SAM's mask choice 93 times (roughly 1 in 7
  object-frames). That rate is high for a clip with few hides: watch DetA/mask quality in the K rows.
- Not a score: no ground truth was used.

## Rounds
| round | date | rows | data | result |
|---|---|---|---|---|
