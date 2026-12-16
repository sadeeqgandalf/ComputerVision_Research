"""Rebuild both published analyses from binned outcomes, without a model or video."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from occlusion_analysis import DUR_BINS, N_BOOT, SEQS, summarize_events

MODELS = ["SAM3", "SAM3_EKF", "SAM3.1", "SAM3.1_EKF", "track_rcnn"]
OUTCOMES = {"kept", "switched", "lost", "not_tracked_before"}
EVIDENCE = Path(__file__).resolve().parent / "evidence"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(raw, out):
    """No masks, boxes, frame numbers, original person IDs or exact visibility values."""
    events = read(raw / "events.csv")
    controls = read(raw / "controls.csv")
    people = {}

    def person(row):
        return people.setdefault((row["seq"], row["person"]), len(people) + 1)

    public = [
        {
            "event": i,
            "seq": r["seq"],
            "person": person(r),
            **{k: r[k] for k in ["duration", "heavy", "scoreable", *MODELS]},
        }
        for i, r in enumerate(events, 1)
    ]
    if not any(r["scoreable"] == "0" for r in public):
        raise ValueError("Export from the original run without --scoreable-only")
    counts = Counter((r["seq"], person(r), r["tracker"], r["outcome"]) for r in controls)
    out.mkdir(exist_ok=True, parents=True)
    write(out / "events.csv", public)
    write(
        out / "controls.csv",
        [
            {"seq": seq, "person": p, "tracker": t, "outcome": o, "count": n}
            for (seq, p, t, o), n in counts.items()
        ],
    )
    linking = json.loads((raw / "occlusion_results.json").read_text())["linking"]
    (out / "linking.json").write_text(json.dumps(linking, indent=2) + "\n")


def paired_difference(events):
    """Difference in recovery on the SAME events. Keep a person's events together."""
    by_person = defaultdict(list)
    by_video = defaultdict(list)
    for row in events:
        if "not_tracked_before" in (row["SAM3"], row["SAM3.1"]):
            continue
        delta = int(row["SAM3"] == "kept") - int(row["SAM3.1"] == "kept")
        by_person[row["seq"], row["person"]].append(delta)
        by_video[row["seq"]].append(delta)
    counts = np.array([len(v) for v in by_person.values()])
    gains = np.array([sum(v) for v in by_person.values()])
    idx = np.random.default_rng(42).integers(0, len(counts), (N_BOOT, len(counts)))
    samples = gains[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return {
        "people": len(counts),
        "gap": float(gains.sum() / counts.sum()),
        "ci": np.percentile(samples, [2.5, 97.5]).tolist(),
        "omit_sequence": {
            seq: float(np.mean([v for name, vals in by_video.items() if name != seq for v in vals]))
            for seq in SEQS
        },
    }


def rebuild(folder):
    events = read(folder / "events.csv")
    controls = read(folder / "controls.csv")
    if len({r["event"] for r in events}) != len(events):
        raise ValueError("Duplicate event")
    for row in events:
        if row["seq"] not in SEQS or row["duration"] not in {label for _, _, label in DUR_BINS}:
            raise ValueError("Unknown sequence or duration")
        if not {row["heavy"], row["scoreable"]} <= {"0", "1"} or not {row[m] for m in MODELS} <= OUTCOMES:
            raise ValueError("Invalid flag or outcome")
        if row["scoreable"] == "0" and any(row[m] in ("kept", "switched") for m in MODELS):
            raise ValueError("Two matches without masks on both sides")
    expanded = []
    for row in controls:
        if (
            row["tracker"] not in MODELS
            or row["outcome"] not in OUTCOMES - {"not_tracked_before"}
            or int(row["count"]) < 1
        ):
            raise ValueError("Invalid control record")
        expanded.extend([row] * int(row["count"]))
    results = {}
    for key, rows in (("original", events), ("scoreable", [r for r in events if int(r["scoreable"])])):
        stats = summarize_events(rows, expanded, MODELS)
        stats["paired_difference"] = paired_difference(rows)
        stats["events"] = len(rows)
        stats["people_with_events"] = len({(r["seq"], r["person"]) for r in rows})
        results[key] = stats
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-raw", type=Path, help="Export a fresh ledger from the unfiltered mask analysis")
    p.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = p.parse_args()
    if args.from_raw:
        export(args.from_raw, args.evidence)
    for key, result in rebuild(args.evidence).items():
        dest = args.evidence / f"{key}.json"
        if args.from_raw:
            dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if json.loads(dest.read_text()) != result:
            raise SystemExit(f"Results differ from {dest}")
        print(f"\n{key}: {result['events']} events, {result['people_with_events']} people with events")
        s = result["summary"][0]
        for model in MODELS:
            print(
                f"{model:14} {s[model + ' kept']:3}/{s[model + ' events']} kept "
                f"({s[model + ' recovery']:.1%}), {s[model + ' switched']} switches, {s[model + ' lost']} lost"
            )
        delta = result["paired_difference"]
        print(
            f"Paired: {result['paired']['events_tracked_before_by_both']} events, "
            f"{delta['people']} people, SAM 3 minus SAM 3.1: {100 * delta['gap']:+.1f} pp "
            f"(95% interval {100 * delta['ci'][0]:.1f} to {100 * delta['ci'][1]:.1f})"
        )


if __name__ == "__main__":
    main()
