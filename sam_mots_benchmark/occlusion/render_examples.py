#!/usr/bin/env python3
"""Filmstrips of SAM 3 identity failures at occlusions (MOTS20 train, public MOTChallenge frames).

Each panel: SAM 3's output masks; the IDs in the story in blue (first) and orange (next) with their labels, all
other IDs grey; the person of interest outlined in white
(their ground-truth mask when visible, their MOT17 box dashed when hidden). One PNG per example, panels side by side.

    python render_examples.py --mots-gt <MOTS-train> --mot17 <MOT17 train> --images <MOTSChallenge/train/images> \
        --trackers ../pod_results/trackers/mots_challenge --out results/diagnosis/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_util
from PIL import Image, ImageDraw, ImageFont

from occlusion_analysis import load_mot17, load_mots

# (name, seq, person, MOT17 track, [(frame, caption)]) — frames chosen from failures.json
EXAMPLES = [
    (
        "id_jumps_to_neighbour",
        "MOTS20-02",
        2018,
        18,
        [2010, 2041],
        [
            (157, "before: ID 2010 on the person"),
            (230, "hidden: ID 2010 jumps to a person behind"),
            (437, "back: the person gets new ID 2041"),
        ],
    ),
    (
        "new_id_at_return",
        "MOTS20-02",
        2036,
        36,
        [2012, 2032],
        [
            (61, "before: ID 2012 on the person"),
            (120, "hidden: ID 2012 drifts to a figure further back"),
            (182, "back: a new ID 2032 while 2012 is still held"),
        ],
    ),
    (
        "held_through_two_hides",
        "MOTS20-02",
        2040,
        40,
        [2010],
        [
            (307, "before: ID 2010 on the person"),
            (345, "hidden: ID 2010 held on the spot where the person was"),
            (376, "visible 1 frame, then hidden again: scored 'lost'"),
            (487, "after a second hide: ID 2010 back"),
        ],
    ),
]
STORY = [
    (42, 120, 214),
    (235, 104, 52),
]  # the IDs in the story: blue = the person's first ID, orange = next
GREY = (150, 150, 150)  # every other ID
H = 420


def colour(tid, story):
    return STORY[story.index(tid)] if tid in story else GREY


def panel(img, trk, gt_mask, box, crop, story):
    im = np.asarray(img).astype(np.float32)
    for tid, r in trk.items():
        m = mask_util.decode(r).astype(bool)
        c = np.array(colour(tid, story), np.float32)
        a = 0.65 if tid in story else 0.35
        im[m] = (1 - a) * im[m] + a * c
    out = Image.fromarray(im.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    if gt_mask is not None:  # white outline of the visible person
        m = mask_util.decode(gt_mask).astype(bool)
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        ys, xs = np.nonzero(edge)
        for x, y in zip(xs[::2], ys[::2]):
            d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(255, 255, 255))
    elif box is not None:  # dashed box where the hidden person is
        x, y, w, h = box
        for s in range(0, int(2 * (w + h)), 16):
            for x0, y0, x1, y1 in [
                (x + s, y, x + s + 8, y),
                (x + s, y + h, x + s + 8, y + h),
                (x, y + s, x, y + s + 8),
                (x + w, y + s, x + w, y + s + 8),
            ]:
                if x0 <= x + w and y0 <= y + h:
                    d.line([x0, y0, min(x1, x + w), min(y1, y + h)], fill=(255, 255, 255), width=3)
    font = ImageFont.load_default(size=26)
    for tid, r in trk.items():  # ID label on the story's masks only
        if tid not in story:
            continue
        bx, by, bw, bh = mask_util.toBbox(r)
        if crop[0] <= bx + bw / 2 <= crop[2] and crop[1] <= by <= crop[3]:
            t = str(tid)
            tw = d.textlength(t, font=font)
            d.rectangle([bx, by - 30, bx + tw + 8, by], fill=colour(tid, story))
            d.text((bx + 4, by - 29), t, fill=(255, 255, 255), font=font)
    out = out.crop(crop)
    return out.resize((round(out.width * H / out.height), H))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mots-gt", type=Path, required=True)
    ap.add_argument("--mot17", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--trackers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, seq, pid, t17, story, frames in EXAMPLES:
        gt = load_mots(a.mots_gt / seq / "gt" / "gt.txt")
        trk = load_mots(a.trackers / "SAM3" / "data" / f"{seq}.txt")
        mot17, _ = load_mot17(a.mot17 / f"MOT17-{seq[-2:]}-FRCNN")
        boxes = [mot17[t17][f][0] for f, _ in frames if f in mot17[t17]]
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2] for b in boxes)
        y1 = max(b[1] + b[3] for b in boxes)
        img0 = Image.open(a.images / f"00{seq[-2:]}" / f"{frames[0][0]:06d}.jpg")
        cx, cy, half_w, half_h = (
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            max(x1 - x0, 260) * 0.95,
            max(y1 - y0, 300) * 0.75,
        )
        crop = (
            int(max(0, cx - half_w)),
            int(max(0, cy - half_h)),
            int(min(img0.width, cx + half_w)),
            int(min(img0.height, cy + half_h)),
        )
        panels = []
        for f, _ in frames:
            img = Image.open(a.images / f"00{seq[-2:]}" / f"{f:06d}.jpg").convert("RGB")
            box = mot17[t17][f][0] if f in mot17[t17] else None
            panels.append(panel(img, trk.get(f, {}), gt.get(f, {}).get(pid), box, crop, story))
        gap = 12
        strip = Image.new(
            "RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), H), (255, 255, 255)
        )
        x = 0
        for p in panels:
            strip.paste(p, (x, 0))
            x += p.width + gap
        strip.save(a.out / f"{name}.jpg", quality=88)
        print(name, strip.size, [c for _, c in frames])


if __name__ == "__main__":
    main()
