"""Window boundaries, matching, and the published MOTS20 event ledger."""

import json
import sys
from pathlib import Path

import numpy as np
import pycocotools.mask as masks
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sam_mots_benchmark/occlusion"))
from occlusion_analysis import boot_ci, find_events, outcome, scoreable, tracker_ids
from replicate import EVIDENCE, rebuild


def test_visibility_boundary_and_frame_gaps():
    track = {i: (None, v) for i, v in [(1, 0.25), (2, 0.24), (3, 0), (4, 0.25), (5, 0), (7, 1), (8, 0.1)]}
    assert find_events(track, 10) == [{"start": 2, "end": 3, "frames": 2, "seconds": 0.2, "min_vis": 0}]


def test_nearest_pre_and_first_post_not_best_future_id():
    ev = {"start": 50, "end": 60}
    ids = {(1, 40): 8, (1, 49): 9, (1, 61): 8, (1, 62): 9}
    assert outcome(ids, 1, ev, 10) == "switched"
    assert outcome({(1, 40): 0, (1, 80): 0}, 1, ev, 10) == "kept"
    assert outcome({(1, 39): 0, (1, 80): 0}, 1, ev, 10) == "not_tracked_before"
    assert outcome({(1, 40): 0, (1, 81): 0}, 1, ev, 10) == "lost"


def test_missing_gt_is_not_a_tracker_miss():
    ev = {"start": 50, "end": 60}
    gt = {40: {1: True}, 60: {1: True}, 61: {2: True}, 81: {1: True}}
    assert not scoreable(gt, 1, ev, 10)
    gt[80] = {1: True}
    assert scoreable(gt, 1, ev, 10)
    assert outcome({}, 1, ev, 10) == "not_tracked_before"


def test_a_single_mask_cannot_recover_two_people():
    one = np.ones((4, 4), np.uint8)
    both = masks.encode(np.asfortranarray(one))
    left = masks.encode(np.asfortranarray(np.tril(one)))
    assert tracker_ids({1: {8: both, 9: left}}, {1: {17: both}}) == {(8, 1): 17}


def test_bootstrap_clusters_whole_people():
    people = {"a": ["kept"] * 100, "b": ["lost"] * 100}
    assert boot_ci(people, ("kept",), ("kept", "lost"), np.random.default_rng(2)) == (0, 1)


@pytest.fixture(scope="module")
def results():
    return rebuild(EVIDENCE)


@pytest.mark.parametrize("version", ["original", "scoreable"])
def test_published_event_tables(results, version):
    actual = results[version]
    assert actual == json.loads((EVIDENCE / f"{version}.json").read_text())
    for key in ("SAM3", "SAM3.1", "track_rcnn", "SAM3_EKF", "SAM3.1_EKF"):
        row = actual["summary"][0]
        assert (
            sum(row[f"{key} {s}"] for s in ("kept", "switched", "lost", "not_tracked_before"))
            == actual["events"]
        )


def test_filter_only_removes_events_without_two_sided_evidence(results):
    assert results["original"]["events"] - results["scoreable"]["events"] == 39
    for key in ("SAM3", "SAM3.1"):
        for outcome_name in ("kept", "switched"):
            k = f"{key} {outcome_name}"
            assert results["original"]["summary"][0][k] == results["scoreable"]["summary"][0][k]
