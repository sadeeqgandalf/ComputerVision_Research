#!/usr/bin/env python3
"""Which of SAM 3's gates stops a person that its video output does not cover? (step 1b, 17 Nov 2026)

For the frames around every SAM 3 failure in results/diagnosis/failures.json, the SAM 3 detector is run alone on the
frame (image model, same checkpoint, prompt "pedestrian", 1008 px), and each person is put through the same gates as
in the shipped video model (sam3/model_builder.py:756-772):

  1 detector     a detection with mask IoU >= 0.5 with the person, score > 0.05        (else: "no detection")
  2 score        score >= 0.5  score_threshold_detection, sam3_video_base.py:609         (else: "score < 0.5")
  3 NMS          not removed by mask NMS at IoU 0.1, det_nms_thresh, sam3_image.py:846  (else: "removed by NMS")
  4 new-ID bar   score >= 0.7  new_det_thresh, sam3_video_base.py:209-213                (else: "below new-ID bar")
  5 free space   mask IoU < 0.1 with every track mask, assoc_iou_thresh, same lines      (else: "blocked by a track")
  otherwise      "passes: a new ID may start" (after a 15-frame hold, hotstart_delay)

The score is the joint class x presence probability, as in the video model (supervise_joint_box_scores, model_builder
.py:748). Gate 5 uses SAM 3's output masks at the same frame, which are the tracker's masks after that frame's update:
an approximation of the masks the detection is compared with. Descriptive only, nothing is tuned.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python detector_check.py --mots-gt <MOTS-train> --images <MOTSChallenge/train/images> \
        --trackers ../pod_results/trackers/mots_challenge --failures results/diagnosis/failures.json --out results/diagnosis
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_util
from PIL import Image

from occlusion_analysis import load_mots

SCORE, NMS_IOU, NEW_ID, ASSOC_IOU, MATCH = 0.5, 0.1, 0.7, 0.1, 0.5
FLOOR = 0.05  # detections below this score are not looked at
STEP_S = 0.1  # sample a frame every 0.1 s
FPS = {"MOTS20-02": 30, "MOTS20-05": 14, "MOTS20-09": 30, "MOTS20-11": 30}
GATES = [
    "no detection",
    "score < 0.5",
    "removed by NMS",
    "below new-ID bar",
    "blocked by a track",
    "passes: a new ID may start",
]


def frames_for(ev):
    fps = FPS[ev["seq"]]
    step = max(1, round(STEP_S * fps))
    if ev["outcome"] == "not_tracked_before":  # the second before the hide
        return [f for f in range(ev["start"] - 1, ev["start"] - 1 - fps, -step) if f >= 1]
    return list(range(ev["end"] + 1, ev["end"] + 1 + 2 * fps, step))  # the 2 s after the return


def rle(binary):
    return mask_util.encode(np.asfortranarray(binary.astype(np.uint8)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mots-gt", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--trackers", type=Path, required=True)
    ap.add_argument("--failures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="SAM3", choices=["SAM3"])
    ap.add_argument(
        "--local-cache", type=Path, help="Rescore an existing trusted local pickle without inference"
    )
    a = ap.parse_args()

    events = [e for e in json.loads(a.failures.read_text()) if e["model"] == a.model]
    gts = {s: load_mots(a.mots_gt / s / "gt" / "gt.txt") for s in {e["seq"] for e in events}}
    todo = defaultdict(set)  # only frames that exist and where the person has a visible mask
    for e in events:
        todo[e["seq"]].update(
            f
            for f in frames_for(e)
            if e["person"] in gts[e["seq"]].get(f, {})
            and (a.images / f"00{e['seq'][-2:]}" / f"{f:06d}.jpg").exists()
        )
    print(f"{len(events)} events, {sum(map(len, todo.values()))} frames", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    if a.local_cache:
        per_frame = pickle.loads(a.local_cache.read_bytes())
    else:
        per_frame = detect(a, todo)
    score(a, events, gts, per_frame, todo)


def detect(a, todo):
    import torch
    import torch.nn.functional as F
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.perflib.nms import nms_masks

    cache_path = a.out / f"detector_check_{a.model}.cache.pkl"
    per_frame = pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {}

    model = build_sam3_image_model()
    proc = Sam3Processor(model, confidence_threshold=0.0)
    dev = proc.device
    print(f"model on {dev}, {len(per_frame)} frames cached", flush=True)
    with torch.inference_mode():
        text = model.backbone.forward_text(["pedestrian"], device=dev)

    t0, n = time.time(), 0
    for seq, frames in todo.items():
        img_dir = a.images / f"00{seq[-2:]}"
        for f in sorted(frames):
            if (seq, f) in per_frame:
                continue
            img = Image.open(img_dir / f"{f:06d}.jpg").convert("RGB")
            with torch.inference_mode():
                st = proc.set_image(img)
                st["backbone_out"].update(text)
                st["geometric_prompt"] = model._get_dummy_prompt()
                out = model.forward_grounding(
                    backbone_out=st["backbone_out"],
                    find_input=proc.find_stage,
                    geometric_prompt=st["geometric_prompt"],
                    find_target=None,
                )
                probs = (
                    out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)
                ).squeeze(-1)[0]
                masks = out["pred_masks"][0]
                keep = nms_masks(
                    pred_probs=probs, pred_masks=masks, prob_threshold=SCORE, iou_threshold=NMS_IOU
                )
                idx = torch.where(probs > FLOOR)[0]
                full = (
                    F.interpolate(
                        masks[idx].unsqueeze(1).float(),
                        (img.height, img.width),
                        mode="bilinear",
                        align_corners=False,
                    )[:, 0]
                    > 0
                )
            full = full.cpu().numpy()
            per_frame[(seq, f)] = [
                {"score": float(probs[i]), "nms_keep": bool(keep[i]), "rle": rle(full[k])}
                for k, i in enumerate(idx.tolist())
            ]
            del st, out, masks, full
            n += 1
            if n % 20 == 0:
                cache_path.write_bytes(pickle.dumps(per_frame))
                if dev == "mps" or str(dev).startswith("mps"):
                    torch.mps.empty_cache()
                print(f"{n} frames, {(time.time() - t0) / n:.1f} s per frame", flush=True)
    cache_path.write_bytes(pickle.dumps(per_frame))
    return per_frame


def score(a, events, gts, per_frame, todo):
    trks = {s: load_mots(a.trackers / a.model / "data" / f"{s}.txt") for s in todo}
    rows = []
    for e in events:
        for f in frames_for(e):
            g = gts[e["seq"]].get(f, {}).get(e["person"])
            if g is None:
                continue  # person has no visible mask in this frame
            if (e["seq"], f) not in per_frame:
                raise ValueError(f"Missing detection cache for {e['seq']} frame {f}")
            dets = per_frame[(e["seq"], f)]
            ious = (
                np.asarray(mask_util.iou([d["rle"] for d in dets], [g], [0])).ravel()
                if dets
                else np.zeros(0)
            )
            cand = [(d, iou) for d, iou in zip(dets, ious) if iou >= MATCH]
            row = {
                "model": a.model,
                "seq": e["seq"],
                "person": e["person"],
                "start": e["start"],
                "cause": e["cause"],
                "frame": f,
                "det_score": None,
                "det_iou": None,
                "track_iou": None,
                "track_id": None,
            }
            if not cand:
                row["gate"] = "no detection"
            else:
                d, iou = max(cand, key=lambda x: x[0]["score"])
                row.update(det_score=round(d["score"], 3), det_iou=round(float(iou), 2))
                tr = trks[e["seq"]].get(f, {})
                overlap = 0.0
                if tr:
                    tid = list(tr)
                    tiou = np.asarray(mask_util.iou([tr[t] for t in tid], [d["rle"]], [0])).ravel()
                    k = int(tiou.argmax())
                    overlap = float(tiou[k])
                    row.update(track_iou=round(overlap, 2), track_id=tid[k])
                if d["score"] < SCORE:
                    row["gate"] = "score < 0.5"
                elif not d["nms_keep"]:
                    row["gate"] = "removed by NMS"
                elif d["score"] < NEW_ID:
                    row["gate"] = "below new-ID bar"
                elif overlap >= ASSOC_IOU:
                    row["gate"] = "blocked by a track"
                else:
                    row["gate"] = "passes: a new ID may start"
            row["is_pre_id"] = (row["track_id"] == e.get("pre_id")) if row["track_id"] is not None else None
            rows.append(row)

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / f"detector_check_{a.model}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{a.model}: person-frames by first gate that stops them")
    for c in sorted({r["cause"] for r in rows}):
        cnt = Counter(r["gate"] for r in rows if r["cause"] == c)
        print(f"  {c}:  " + ", ".join(f"{g} {cnt[g]}" for g in GATES if cnt[g]))


if __name__ == "__main__":
    main()
