#!/usr/bin/env python3
"""Why does a tracker lose a person's identity at an occlusion? (step 1, 17 Nov 2026)

Uses the events, matching and thresholds of occlusion_analysis.py unchanged (OCCLUSION_PROTOCOL.md) and first checks
that it reproduces results/events.csv exactly. Then, for every event that is not "kept", it follows the tracker IDs:

  pre-ID  (the ID on the person just before the hide): did the tracker end it, move it onto another person, or keep it
          alive on something that is not a person (the occluder or background)? Does it come back to the person later?
  post-ID (the ID on the person after the hide, "switched" only): was it newly created at the return, or did it belong
          to another person before?
  lost    (no match within 2 s): is the person covered by a tracker mask that is too poor to match (IoU 0.1-0.5),
          or not segmented at all? When is the person matched again?
  not tracked before: in the second before the hide, was the person covered by a poor mask, or not segmented at all,
          and had the tracker ever matched this person before?

Descriptive only: no thresholds are tuned and nothing is re-run.

    python diagnose_failures.py --mots-gt <MOTS-train> --mot17 <MOT17 train> --trackers ../pod_results/trackers/mots_challenge \
        --events results/events.csv --out results/diagnosis
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_util

from occlusion_analysis import (
    POST_S,
    PRE_S,
    SEQS,
    find_events,
    link_people,
    load_mot17,
    load_mots,
    outcome,
    tracker_ids,
)

POOR = (
    0.1  # a tracker mask overlapping the person by IoU >= 0.1 but < MATCH_IOU counts as "covered, poorly"
)
MODELS = ["SAM3", "SAM3.1"]


def best_cover(gt, trk, pid, frames):
    """Largest mask IoU between the person's GT mask and any tracker mask over these frames: (iou, tid, frame)."""
    best = (0.0, None, None)
    for f in frames:
        if pid not in gt.get(f, {}) or not trk.get(f):
            continue
        tids = list(trk[f])
        iou = np.asarray(mask_util.iou([trk[f][t] for t in tids], [gt[f][pid]], [0])).ravel()
        k = int(iou.argmax())
        if iou[k] > best[0]:
            best = (float(iou[k]), tids[k], f)
    return best


def diagnose(gt, trk, ids, pid, ev, fps, res):
    pre_win = range(ev["start"] - 1, ev["start"] - 1 - int(round(PRE_S * fps)), -1)
    post_win = range(ev["end"] + 1, ev["end"] + 1 + int(round(POST_S * fps)))
    born = {}  # tracker id -> first frame it appears
    for f in sorted(trk):
        for t in trk[f]:
            born.setdefault(t, f)
    owner = defaultdict(dict)  # tracker id -> {frame: matched GT person}
    for (p, f), t in ids.items():
        owner[t][f] = p
    d = {"outcome": res}

    if res == "not_tracked_before":
        iou, tid, _ = best_cover(gt, trk, pid, pre_win)
        earlier = [f for (p, f) in ids if p == pid and f < ev["start"]]
        d["before"] = (
            "missing GT"
            if not any(pid in gt.get(f, {}) for f in pre_win)
            else "overlap without match"
            if iou >= POOR
            else "no overlap above floor"
        )
        d["best_iou_before"] = round(iou, 2)
        d["ever_matched_before"] = bool(earlier)
        d["frames_since_last_match"] = (ev["start"] - max(earlier)) if earlier else None
        return d

    pre = next(ids[(pid, f)] for f in pre_win if (pid, f) in ids)
    d["pre_id"] = pre
    # fate of the pre-ID from the start of the hide to the end of the 2 s window after it
    span = range(ev["start"], post_win[-1] + 1)
    alive = [f for f in span if pre in trk.get(f, {})]
    others = Counter(owner[pre][f] for f in span if f in owner[pre] and owner[pre][f] != pid)
    back = sorted(f for f, p in owner[pre].items() if p == pid and f > ev["end"])
    if not alive:
        fate = "ended at the hide"
    elif others:
        fate = "moved to another person"
    elif all(pre not in trk.get(f, {}) for f in post_win):
        fate = "ended during the hide"
    else:
        fate = "no match to another labeled person"
    d["pre_fate"] = fate
    d["pre_alive_frames"] = f"{len(alive)}/{len(span)}"
    d["pre_last_frame"] = max((f for f in trk if pre in trk[f]), default=None)
    d["pre_moved_to"] = others.most_common(1)[0][0] if others else None
    d["pre_back_on_person_later_s"] = round((back[0] - ev["end"]) / fps, 1) if back else None

    if res == "switched":
        post = next(ids[(pid, f)] for f in post_win if (pid, f) in ids)
        prev_owners = Counter(
            owner[post][f] for f in owner[post] if f < ev["start"] and owner[post][f] != pid
        )
        d["post_id"] = post
        if born[post] >= ev["start"]:
            d["post_origin"] = "ID first observed during or after the hide"
        elif prev_owners:
            d["post_origin"] = "ID taken from another person"
            d["post_prev_owner"] = prev_owners.most_common(1)[0][0]
        else:
            d["post_origin"] = "ID existed before on no person"
        d["post_born_frame"] = born[post]
    else:  # lost
        iou, tid, f = best_cover(gt, trk, pid, post_win)
        later = sorted(f for (p, f) in ids if p == pid and f > post_win[-1])
        d["after"] = (
            "missing GT"
            if not any(pid in gt.get(f, {}) for f in post_win)
            else "overlap without match"
            if iou >= POOR
            else "no overlap above floor"
        )
        d["best_iou_after"] = round(iou, 2)
        d["best_cover_is_pre_id"] = tid == pre if tid is not None else None
        d["matched_again_after_s"] = round((later[0] - ev["end"]) / fps, 1) if later else None
        d["id_when_matched_again"] = (
            "pre-ID" if later and ids[(pid, later[0])] == pre else "other ID" if later else None
        )
    return d


def cause(d):
    """One short label per event, for the summary table and the figure."""
    o = d["outcome"]
    if o == "not_tracked_before":
        return "not tracked before: " + d["before"]
    if o == "switched":
        return "switched: " + d["post_origin"]
    return "lost: " + d["after"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mots-gt", type=Path, required=True)
    ap.add_argument("--mot17", type=Path, required=True)
    ap.add_argument("--trackers", type=Path, required=True)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    published = {(r["seq"], int(r["person"]), int(r["start"])): r for r in csv.DictReader(open(a.events))}

    rows, checked = [], 0
    for seq in SEQS:
        gt = load_mots(a.mots_gt / seq / "gt" / "gt.txt")
        mot17, fps = load_mot17(a.mot17 / f"MOT17-{seq[-2:]}-FRCNN")
        link, _, _ = link_people(gt, mot17)
        for m in MODELS:
            trk = load_mots(a.trackers / m / "data" / f"{seq}.txt")
            ids = tracker_ids(gt, trk)
            for pid, t17 in link.items():
                for ev in find_events(mot17[t17], fps):
                    res = outcome(ids, pid, ev, fps)
                    key = (seq, pid, ev["start"])
                    if published[key][m] != res:
                        raise ValueError(f"does not reproduce events.csv: {key} {m}")
                    checked += 1
                    if res == "kept":
                        continue
                    d = diagnose(gt, trk, ids, pid, ev, fps, res)
                    rows.append(
                        {
                            "model": m,
                            "seq": seq,
                            "person": pid,
                            "start": ev["start"],
                            "end": ev["end"],
                            "seconds": round(ev["seconds"], 2),
                            "cause": cause(d),
                            **d,
                        }
                    )
    if checked != len(MODELS) * len(published):
        raise ValueError("event count differs from events.csv")
    print(
        f"reproduced events.csv: {checked} event outcomes ({len(published)} events x {len(MODELS)} models)"
    )

    (a.out / "failures.json").write_text(json.dumps(rows, indent=1, default=str))
    keys = sorted({k for r in rows for k in r})
    with open(a.out / "failures.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for m in MODELS:
        r = [x for x in rows if x["model"] == m]
        print(f"\n{m}: {len(r)} events not kept")
        for c, n in Counter(x["cause"] for x in r).most_common():
            print(f"  {n:3d}  {c}")


if __name__ == "__main__":
    main()
