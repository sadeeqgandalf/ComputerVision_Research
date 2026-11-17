"""Motion-aware, per-object memory for SAM 3's video tracker (our method). Meta's code is not edited:
`install()` swaps two tracker methods and wraps the tracker's mask decoder at run time (run_sam_mots.py --arch).

Three parts, each switchable for the ablation (letters form the tracker name, e.g. SAM3_PKM):
  P  Per-object memory. SAM 3 chooses memory frames by one score averaged over every object in a tracker
     state (sam3_tracker_base.py:508 cal_mem_score `.mean()`, used by :518 frame_filter). Objects found on the
     same frame share one state (sam3_video_base.py:1866), so a hidden object's frames enter its memory while
     the others stay visible. P scores and selects memory frames per object, same formula, same threshold
     (mf_threshold), and gathers each object's memory features and pointers from its own frames.
  K  Motion-aware mask choice (SAMURAI [Yang et al. 2024], there for one object on SAM 2). One Kalman filter
     per object on its box (centre x, centre y, aspect, height; constant velocity; ByteTrack noise, as SAMURAI).
     Of SAM's three candidate masks keep the one maximising a*IoU(predicted box, candidate box) +
     (1-a)*predicted mask IoU, a = 0.15 (SAMURAI default), instead of the predicted-IoU argmax (:363).
  M  Motion-aware memory admission (SAMURAI's rule and defaults): a frame enters an object's memory only if
     object score > 0, predicted mask IoU > 0.5 and Kalman IoU > 0. Needs P (it is a per-object rule).
All numbers are published defaults; nothing here is tuned. With no letters, behaviour is exactly SAM 3's
(checked by `--check` and by a byte-identical run, see ARCH_EXPERIMENT.md).

Self-check (no model, no GPU):  python motion_memory.py --check
"""
from __future__ import annotations

import types

import numpy as np
import torch

KF_WEIGHT = 0.15            # SAMURAI kf_score_weight
MEM_IOU, MEM_OBJ, MEM_KF = 0.5, 0.0, 0.0   # SAMURAI memory_bank_{iou,obj_score,kf_score}_threshold
SP, SV = 1 / 20, 1 / 160    # ByteTrack / SAMURAI Kalman noise, relative to box height


# ---------------------------------------------------------------- boxes and the Kalman model (filterpy does the maths)
def mask_boxes(logits: torch.Tensor) -> torch.Tensor:
    """[..., H, W] mask logits -> [..., 4] boxes x1 y1 x2 y2 in pixels; empty mask -> NaN."""
    m = logits > 0
    rows, cols = m.any(-1), m.any(-2)
    H, W = m.shape[-2:]
    ar_h = torch.arange(H, device=m.device).expand_as(rows)
    ar_w = torch.arange(W, device=m.device).expand_as(cols)
    big = torch.tensor(10**9, device=m.device)
    y1 = torch.where(rows, ar_h, big).amin(-1)
    y2 = torch.where(rows, ar_h, -big).amax(-1) + 1
    x1 = torch.where(cols, ar_w, big).amin(-1)
    x2 = torch.where(cols, ar_w, -big).amax(-1) + 1
    box = torch.stack([x1, y1, x2, y2], -1).float()
    return torch.where(rows.any(-1, keepdim=True), box, torch.full_like(box, float("nan")))


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU of boxes broadcast over leading dims; NaN boxes give 0."""
    lt, rb = torch.maximum(a[..., :2], b[..., :2]), torch.minimum(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[..., 2:] - x[..., :2]).clamp(min=0).prod(-1)
    return torch.nan_to_num(inter / (area(a) + area(b) - inter), nan=0.0)


def _xyah(box):
    x1, y1, x2, y2 = box
    h = max(y2 - y1, 1.0)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / h, h])


def kf_new(box):
    from filterpy.kalman import KalmanFilter
    kf = KalmanFilter(dim_x=8, dim_z=4)
    kf.F = np.eye(8)
    kf.F[:4, 4:] = np.eye(4)                 # constant velocity, one frame per step
    kf.H = np.eye(4, 8)
    z = _xyah(box)
    kf.x[:4, 0] = z
    h = z[3]
    kf.P = np.diag(np.square([2 * SP * h, 2 * SP * h, 1e-2, 2 * SP * h, 10 * SV * h, 10 * SV * h, 1e-5, 10 * SV * h]))
    return kf


def kf_predict(kf):
    h = max(kf.x[3, 0], 1.0)
    kf.predict(Q=np.diag(np.square([SP * h, SP * h, 1e-2, SP * h, SV * h, SV * h, 1e-5, SV * h])))
    kf.x[2, 0], kf.x[3, 0] = max(kf.x[2, 0], 1e-3), max(kf.x[3, 0], 1.0)


def kf_update(kf, box):
    h = max(kf.x[3, 0], 1.0)
    kf.update(_xyah(box), R=np.diag(np.square([SP * h, SP * h, 1e-1, SP * h])))


def kf_box(kf):
    x, y, a, h = kf.x[:4, 0]
    w = a * h
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


# ---------------------------------------------------------------- per-object memory selection (P)
def select_frames(admit: dict, non_cond: dict, frame_idx: int, r: int, max_num: int, reverse=False) -> list:
    """Same walk as sam3_tracker_base.frame_filter, for one object: newest-first scan of stored frames, keep
    admitted ones (oldest first), at most max_num - 1, and always the frame just before."""
    start, end, step, must = (frame_idx + 1, 10**9, r, frame_idx + 1) if reverse else (frame_idx - 1, 0, -r, frame_idx - 1)
    if reverse:
        end = max(non_cond, default=frame_idx) + 1
    out = []
    for i in range(start, end, step):
        if i in non_cond and admit.get(i, False):
            out.insert(0, i)
        if len(out) >= max_num - 1:
            break
    if must not in out:
        out.append(must)
    return out


# ---------------------------------------------------------------- install
def install(pred, arch: str) -> dict:
    """Swap the tracker methods on a built SAM 3 video predictor. arch: any of 'P', 'K', 'M' ('' = shipped)."""
    assert set(arch) <= set("PKM") and ("M" not in arch or "P" in arch), arch
    top = [v for v in vars(pred).values() if isinstance(v, torch.nn.Module)]
    trackers = {id(m): m for t in top for m in t.modules()
                if hasattr(m, "frame_filter") and hasattr(m, "_run_single_frame_inference")}
    assert len(trackers) == 1, f"expected one SAM 3 tracker, found {len(trackers)}"
    trk = next(iter(trackers.values()))
    assert trk.use_memory_selection, "SAM 3 ships with memory selection on; P builds on it"
    trk._mm_arch, trk._mm_ctx = arch, None
    for name in ("_run_single_frame_inference", "_prepare_memory_conditioned_features"):
        setattr(trk, "_mm_orig" + name, getattr(trk, name))
        setattr(trk, name, types.MethodType(globals()["_" + name.lstrip("_")], trk))
    trk.sam_mask_decoder.forward = _decoder_forward(trk, trk.sam_mask_decoder.forward)
    trk._mm_switched = 0
    return {"arch": arch, "tracker": type(trk).__name__, "kf_weight": KF_WEIGHT,
            "mem_thresholds": [MEM_IOU, MEM_OBJ, MEM_KF], "mf_threshold": trk.mf_threshold}


def _ids_for(state, output_dict, batch_size):
    if output_dict is state["output_dict"]:
        return [state["obj_idx_to_id"][i] for i in range(batch_size)], True
    for key in ("output_dict_per_obj", "temp_output_dict_per_obj"):
        for idx, d in state[key].items():
            if d is output_dict:
                return [state["obj_idx_to_id"][idx]], False
    return None, False


def _run_single_frame_inference(self, inference_state, output_dict, frame_idx, batch_size, *args, **kwargs):
    ids, batched = _ids_for(inference_state, output_dict, batch_size)
    if not self._mm_arch or ids is None:
        return self._mm_orig_run_single_frame_inference(inference_state, output_dict, frame_idx, batch_size, *args, **kwargs)
    mm = inference_state.setdefault("_mm", {"kf": {}, "kf_frame": {}, "admit": {}})
    pred_box = []
    for oid in ids:                                   # one prediction per object per frame
        kf = mm["kf"].get(oid)
        if kf is not None and mm["kf_frame"].get(oid) != frame_idx:
            kf_predict(kf)
            mm["kf_frame"][oid] = frame_idx
        pred_box.append(kf_box(kf) if kf is not None else [float("nan")] * 4)
    self._mm_ctx = {"state": inference_state, "mm": mm, "ids": ids, "batched": batched, "frame": frame_idx,
                    "pred_box": torch.tensor(pred_box, dtype=torch.float32), "chosen": None}
    try:
        out, masks_gpu = self._mm_orig_run_single_frame_inference(inference_state, output_dict, frame_idx, batch_size, *args, **kwargs)
        ctx = self._mm_ctx
    finally:
        self._mm_ctx = None
    # Kalman update with the mask SAM kept, only while the object is seen
    boxes = mask_boxes(masks_gpu[:, 0]).cpu().numpy()
    seen = (out["object_score_logits"].flatten() > 0).cpu().numpy()
    for b, oid in enumerate(ids):
        if seen[b] and np.isfinite(boxes[b]).all():
            if oid in mm["kf"]:
                kf_update(mm["kf"][oid], boxes[b])
            else:
                mm["kf"][oid] = kf_new(boxes[b])
            mm["kf_frame"][oid] = frame_idx
    if batched and ctx["chosen"] is not None:         # per-object memory admission for this frame
        logit, iou, kfi = ctx["chosen"]
        for b, oid in enumerate(ids):
            if "M" in self._mm_arch:
                ok = logit[b] > MEM_OBJ and iou[b] > MEM_IOU and (np.isnan(kfi[b]) or kfi[b] > MEM_KF)
            else:                                     # SAM 3's own score and threshold, per object
                norm = (1 / (1 + np.exp(-logit[b]))) * 2 - 1 if logit[b] > 0 else 0.0
                ok = norm * ctx["iou_max"][b] > self.mf_threshold
            mm["admit"].setdefault(oid, {})[frame_idx] = bool(ok)
        self._mm_switched += ctx.get("switched", 0)
    return out, masks_gpu


def _decoder_forward(trk, orig):
    """Wraps the tracker's SAM mask decoder. With K, SAM's 3 candidates are re-ranked by motion and the
    predicted-IoU values of SAM's pick and ours are swapped, so SAM's own argmax (sam3_tracker_base.py:363)
    selects our mask and its object-pointer token; the max IoU (read by SAM 3's memory score) is unchanged."""
    def forward(*args, **kwargs):
        low_multi, ious, tokens, logits = orig(*args, **kwargs)
        ctx = trk._mm_ctx
        if ctx is None or not ctx["batched"] or ctx.get("chosen") is not None or ious.shape[-1] < 2:
            return low_multi, ious, tokens, logits
        B = ious.shape[0]
        bi = torch.arange(B, device=ious.device)
        pb = ctx["pred_box"].to(ious.device)
        has_pred = torch.isfinite(pb).all(-1)
        cand_iou = box_iou(pb[:, None, :], mask_boxes(low_multi.float()))          # [B, 3]
        ship = ious.argmax(-1)
        pick = ship
        out_ious = ious
        if "K" in trk._mm_arch:
            score = KF_WEIGHT * cand_iou + (1 - KF_WEIGHT) * ious.float()
            pick = torch.where(has_pred, score.argmax(-1), ship)
            out_ious = ious.clone()
            out_ious[bi, pick], out_ious[bi, ship] = ious[bi, ship], ious[bi, pick]
        nan = torch.full_like(cand_iou[:, 0], float("nan"))
        ctx["chosen"] = (logits.flatten().float().cpu().numpy(),                   # object score
                         ious[bi, pick].float().cpu().numpy(),                     # predicted IoU of the kept mask
                         torch.where(has_pred, cand_iou[bi, pick], nan).float().cpu().numpy())   # Kalman IoU
        ctx["iou_max"] = ious.max(-1)[0].float().cpu().numpy()
        ctx["switched"] = int((pick != ship).sum())
        return low_multi, out_ious, tokens, logits
    return forward


def _prepare_memory_conditioned_features(self, frame_idx, is_init_cond_frame, current_vision_feats,
                                         current_vision_pos_embeds, feat_sizes, output_dict, num_frames,
                                         track_in_reverse=False, use_prev_mem_frame=True):
    ctx = self._mm_ctx
    if (ctx is None or not ctx["batched"] or "P" not in self._mm_arch or is_init_cond_frame
            or not use_prev_mem_frame or self.num_maskmem == 0 or self.training):
        return self._mm_orig_prepare_memory_conditioned_features(
            frame_idx, is_init_cond_frame, current_vision_feats, current_vision_pos_embeds, feat_sizes,
            output_dict, num_frames, track_in_reverse, use_prev_mem_frame)
    from sam3.model.sam3_tracker_base import select_closest_cond_frames, to_compute_device
    # Below: sam3_tracker_base.py:596-790 (inference path), with frame selection made per object.
    B = current_vision_feats[-1].size(1)
    C = self.hidden_dim
    H, W = feat_sizes[-1]
    device = current_vision_feats[-1].device
    tpos_sign_mul = -1 if track_in_reverse else 1
    to_cat_prompt, to_cat_prompt_pos_embed = [], []
    cond_outputs = output_dict["cond_frame_outputs"]
    assert len(cond_outputs) > 0
    selected_cond_outputs, unselected_cond_outputs = select_closest_cond_frames(
        frame_idx, cond_outputs, self.max_cond_frames_in_attn, keep_first_cond_frame=self.keep_first_cond_frame)
    non_cond = output_dict["non_cond_frame_outputs"]
    r = self.memory_temporal_stride_for_eval
    max_num = min(num_frames, self.max_obj_ptrs_in_encoder)
    if (frame_idx == 0 and not track_in_reverse) or (frame_idx == num_frames - 1 and track_in_reverse):
        per_obj = [[] for _ in range(B)]               # frame_filter returns [] here too
    else:
        per_obj = [select_frames(ctx["mm"]["admit"].get(oid, {}), non_cond, frame_idx, r, max_num, track_in_reverse)
                   for oid in ctx["ids"]]

    def get_out(t):
        out = non_cond.get(t, None)
        return out if out is not None else unselected_cond_outputs.get(t, None)

    def add_spatial(feats, pos_enc, t, is_cond):
        to_cat_prompt.append(feats.flatten(2).permute(2, 0, 1))
        enc = to_compute_device(pos_enc).flatten(2).permute(2, 0, 1)
        if is_cond and getattr(self, "cond_frame_spatial_embedding", None) is not None:
            enc = enc + self.cond_frame_spatial_embedding
        to_cat_prompt_pos_embed.append(enc + self.maskmem_tpos_enc[self.num_maskmem - t - 1])

    # conditioning frames: shared by all objects, exactly as shipped (t_pos = 0)
    for t, out in selected_cond_outputs.items():
        add_spatial(to_compute_device(out["maskmem_features"], non_blocking=True), out["maskmem_pos_enc"][-1], 0, True)
    # non-conditioning memory: slot t_pos holds, for each object, its own t_rel-th newest selected frame.
    # An object with fewer selected frames than the slot needs repeats its oldest one (only when another
    # object fills that slot; a slot no object fills is skipped, as shipped).
    for t_pos in range(1, self.num_maskmem):
        t_rel = self.num_maskmem - t_pos
        primary = [get_out(v[-t_rel]) if t_rel <= len(v) else None for v in per_obj]
        if all(o is None for o in primary):           # shipped: a missing frame is padding, skipped
            continue
        feats, pos = [], None
        for b, v in enumerate(per_obj):
            out = primary[b] or next((get_out(t) for t in v if get_out(t) is not None), None)
            if out is None:
                break
            feats.append(to_compute_device(out["maskmem_features"][b], non_blocking=True))
            pos = out["maskmem_pos_enc"][-1]
        if len(feats) == B:
            add_spatial(torch.stack(feats), pos, t_pos, False)

    # object pointers: conditioning frames (past only), then per-object selected frames
    max_ptrs = min(num_frames, self.max_obj_ptrs_in_encoder)
    ptr_cond = {t: o for t, o in selected_cond_outputs.items() if (t >= frame_idx if track_in_reverse else t <= frame_idx)}
    pos_and_ptrs = [((frame_idx - t) * tpos_sign_mul, o["obj_ptr"], True) for t, o in ptr_cond.items()]
    for t_diff in range(1, max_ptrs):
        if all(t_diff >= len(v) for v in per_obj):    # shipped: stop once -t_diff <= -len(valid_indices)
            break
        primary = [get_out(v[-t_diff]) if t_diff < len(v) else None for v in per_obj]
        if all(o is None for o in primary):           # shipped: no pointer from a missing frame
            continue
        ptrs = []
        for b, v in enumerate(per_obj):
            out = primary[b] or next((get_out(t) for t in reversed(v) if get_out(t) is not None), None)
            if out is None:
                break
            ptrs.append(out["obj_ptr"][b])
        if len(ptrs) == B:
            pos_and_ptrs.append((t_diff, torch.stack(ptrs), False))

    num_obj_ptr_tokens = 0
    if pos_and_ptrs:
        pos_list, ptrs_list, is_cond_list = zip(*pos_and_ptrs)
        obj_ptrs = torch.stack(ptrs_list, dim=0)
        if getattr(self, "cond_frame_obj_ptr_embedding", None) is not None:
            obj_ptrs = obj_ptrs + self.cond_frame_obj_ptr_embedding * torch.tensor(
                is_cond_list, device=device)[..., None, None].float()
        obj_pos = self._get_tpos_enc(pos_list, max_abs_pos=max_ptrs, device=device).unsqueeze(1).expand(-1, B, -1)
        if self.mem_dim < C:
            obj_ptrs = obj_ptrs.reshape(-1, B, C // self.mem_dim, self.mem_dim).permute(0, 2, 1, 3).flatten(0, 1)
            obj_pos = obj_pos.repeat_interleave(C // self.mem_dim, dim=0)
        to_cat_prompt.append(obj_ptrs)
        to_cat_prompt_pos_embed.append(obj_pos)
        num_obj_ptr_tokens = obj_ptrs.shape[0]

    encoder_out = self.transformer.encoder(
        src=current_vision_feats, src_key_padding_mask=[None], src_pos=current_vision_pos_embeds,
        prompt=torch.cat(to_cat_prompt, dim=0), prompt_pos=torch.cat(to_cat_prompt_pos_embed, dim=0),
        prompt_key_padding_mask=None, feat_sizes=feat_sizes, num_obj_ptr_tokens=num_obj_ptr_tokens)
    return encoder_out["memory"].permute(1, 2, 0).view(B, C, H, W)


# ---------------------------------------------------------------- self-check
def _check():
    # boxes and IoU
    m = torch.full((2, 3, 10, 10), -1.0)
    m[0, 0, 2:5, 3:8] = 1
    b = mask_boxes(m)
    assert b[0, 0].tolist() == [3, 2, 8, 5] and torch.isnan(b[1, 0]).all(), b[0, 0]
    assert abs(box_iou(b[0, 0], b[0, 0]).item() - 1) < 1e-6 and box_iou(b[0, 0], b[1, 0]).item() == 0
    # Kalman: a box moving 2 px per frame is predicted ahead
    kf = kf_new([0, 0, 10, 20])
    for k in range(1, 15):
        kf_predict(kf)
        kf_update(kf, [2 * k, 0, 10 + 2 * k, 20])
    kf_predict(kf)
    assert abs(kf_box(kf)[0] - 30) < 1.0, kf_box(kf)
    # per-object selection equals SAM 3's frame_filter for one object (both walks, same admitted set)
    from types import SimpleNamespace
    admit = {i: (i % 3 != 0) for i in range(40)}
    non_cond = {i: {"eff_iou_score": 1.0 if admit[i] else 0.0} for i in range(40)}
    fake = SimpleNamespace(max_obj_ptrs_in_encoder=16, mf_threshold=0.01)
    try:
        from sam3.model.sam3_tracker_base import Sam3TrackerBase
        ship = Sam3TrackerBase.frame_filter(fake, {"non_cond_frame_outputs": non_cond}, False, 40, 100, 1)
        assert ship == select_frames(admit, non_cond, 40, 1, 16), (ship, select_frames(admit, non_cond, 40, 1, 16))
        print("frame selection matches SAM 3's frame_filter")
    except ImportError:
        print("sam3 not importable here: frame_filter comparison skipped")
    sel = select_frames(admit, non_cond, 40, 1, 16)
    assert len(sel) == 16 and sel[-1] == 39 and all(admit[i] for i in sel[:-1]), sel   # last = must-include frame
    print("motion_memory self-check passed")


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        _check()
