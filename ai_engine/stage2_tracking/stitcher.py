"""
ai_engine/stage2_tracking/stitcher.py

Post-tracking tracklet stitcher. Merges fragmented tracklets across occlusions,
camera motion, and rapid direction changes using spatial-temporal gating and
Hugging Face DINOv2 Re-ID appearance similarity.
"""

import logging
import numpy as np

from ai_engine.stage3_team_reid.reid import cosine_similarity
from ai_engine.utils.types import Tracklet

logger = logging.getLogger(__name__)


def compute_expanded_iou(box1: tuple, box2: tuple, expand_ratio: float = 0.5) -> float:
    """
    Deep-EIoU (Expanded IoU) helper: expands both bounding boxes proportionally
    so fast-sprinting or briefly occluded players still produce meaningful spatial
    overlap across short gaps.
    """
    x1, y1, x2, y2 = box1
    bx1, by1, bx2, by2 = box2
    w1, h1 = max(1.0, x2 - x1), max(1.0, y2 - y1)
    w2, h2 = max(1.0, bx2 - bx1), max(1.0, by2 - by1)

    ex1, ey1, ex2, ey2 = x1 - w1 * expand_ratio, y1 - h1 * expand_ratio, x2 + w1 * expand_ratio, y2 + h1 * expand_ratio
    ebx1, eby1, ebx2, eby2 = bx1 - w2 * expand_ratio, by1 - h2 * expand_ratio, bx2 + w2 * expand_ratio, by2 + h2 * expand_ratio

    ix1, iy1 = max(ex1, ebx1), max(ey1, eby1)
    ix2, iy2 = min(ex2, ebx2), min(ey2, eby2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area1 = (ex2 - ex1) * (ey2 - ey1)
    area2 = (ebx2 - ebx1) * (eby2 - eby1)
    union_area = area1 + area2 - inter
    return float(inter / union_area) if union_area > 0.0 else 0.0


def stitch_tracklets(
    tracklets: dict[int, Tracklet],
    track_embeddings: dict[int, np.ndarray],
    max_gap_frames: int = 75,
    similarity_thresh: float = 0.84,
    fps: float = 25.0,
    max_speed_mps: float = 12.0,
) -> tuple[dict[int, Tracklet], dict[int, int]]:
    """
    Stitches broken tracklets that belong to the same player into a single continuous track
    using Deep-EIoU (velocity-extrapolated Expanded IoU), running mean Re-ID vectors,
    and hard jersey-number anchoring when available.
    """
    if not tracklets or len(tracklets) <= 1:
        return tracklets, {tid: tid for tid in tracklets}

    # Extract metadata + end velocity for each tracklet
    spans = {}
    for tid, t in tracklets.items():
        if not t.detections:
            continue
        dets = sorted(t.detections, key=lambda d: d.frame_idx)
        start_f = dets[0].frame_idx
        end_f = dets[-1].frame_idx
        cls_val = t.cls.value if t.cls else "player"
        start_bbox = dets[0].bbox
        end_bbox = dets[-1].bbox
        start_center = ((start_bbox[0] + start_bbox[2]) / 2, (start_bbox[1] + start_bbox[3]) / 2)
        end_center = ((end_bbox[0] + end_bbox[2]) / 2, (end_bbox[1] + end_bbox[3]) / 2)

        # Estimate end velocity (px/frame) from last up to 5 detections for motion projection
        vx_px, vy_px = 0.0, 0.0
        if len(dets) >= 2:
            tail = dets[-min(5, len(dets)):]
            dt = max(1, tail[-1].frame_idx - tail[0].frame_idx)
            c0 = ((tail[0].bbox[0] + tail[0].bbox[2]) / 2, (tail[0].bbox[1] + tail[0].bbox[3]) / 2)
            c1 = ((tail[-1].bbox[0] + tail[-1].bbox[2]) / 2, (tail[-1].bbox[1] + tail[-1].bbox[3]) / 2)
            vx_px = float(np.clip((c1[0] - c0[0]) / dt, -15.0, 15.0))
            vy_px = float(np.clip((c1[1] - c0[1]) / dt, -10.0, 10.0))

        spans[tid] = {
            "start_f": start_f,
            "end_f": end_f,
            "shot_id": t.shot_id,
            "cls": cls_val,
            "start_bbox": start_bbox,
            "end_bbox": end_bbox,
            "start_center": start_center,
            "end_center": end_center,
            "vx_px": vx_px,
            "vy_px": vy_px,
            "jersey": getattr(t, "jersey_number", None),
            "jersey_conf": float(getattr(t, "jersey_number_conf", 0.0) or 0.0),
            "dets": dets,
        }

    # Sort track IDs chronologically by start frame
    sorted_tids = sorted(spans.keys(), key=lambda tid: spans[tid]["start_f"])

    # Disjoint Set / Union-Find for track IDs + running mean embeddings per group
    parent = {tid: tid for tid in sorted_tids}
    group_frames = {tid: {d.frame_idx for d in spans[tid]["dets"]} for tid in sorted_tids}
    group_embeddings = {
        tid: np.asarray(track_embeddings[tid], dtype=np.float32)
        for tid in sorted_tids if tid in track_embeddings
    }
    group_counts = {tid: 1 for tid in sorted_tids if tid in track_embeddings}

    def find(i):
        path = []
        while parent[i] != i:
            path.append(i)
            i = parent[i]
        for node in path:
            parent[node] = i
        return i

    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i == root_j:
            return False
        # HARD ANTI-OVERLAP CONSTRAINT: Never merge tracklets that share any active frame
        if group_frames[root_i] & group_frames[root_j]:
            return False
        # Keep the earlier track as root and update running mean embedding
        if spans[root_i]["start_f"] <= spans[root_j]["start_f"]:
            keep, drop = root_i, root_j
        else:
            keep, drop = root_j, root_i
        parent[drop] = keep
        group_frames[keep].update(group_frames[drop])
        if keep in group_embeddings and drop in group_embeddings:
            c1, c2 = group_counts[keep], group_counts[drop]
            blended = (group_embeddings[keep] * c1 + group_embeddings[drop] * c2) / (c1 + c2)
            norm = float(np.linalg.norm(blended))
            group_embeddings[keep] = (blended / norm) if norm > 1e-6 else blended
            group_counts[keep] = c1 + c2
        return True

    merges_done = 0

    # Greedy best-match stitching with Deep-EIoU + Mean-Vector Re-ID + Jersey Anchoring
    for i, tid1 in enumerate(sorted_tids):
        root1 = find(tid1)
        emb1 = group_embeddings.get(root1)
        if emb1 is None:
            continue

        meta1 = spans[tid1]
        best_tid2 = None
        best_score = similarity_thresh

        for j in range(i + 1, len(sorted_tids)):
            tid2 = sorted_tids[j]
            root2 = find(tid2)
            if root1 == root2:
                continue
            if group_frames[root1] & group_frames[root2]:
                continue

            emb2 = group_embeddings.get(root2)
            if emb2 is None:
                continue

            meta2 = spans[tid2]

            if meta1["shot_id"] != meta2["shot_id"]:
                continue
            if meta1["cls"] != meta2["cls"]:
                continue

            # Hard jersey conflict gate
            j1, c1 = meta1["jersey"], meta1["jersey_conf"]
            j2, c2 = meta2["jersey"], meta2["jersey_conf"]
            if j1 is not None and j2 is not None and c1 >= 0.6 and c2 >= 0.6 and j1 != j2:
                continue

            gap = meta2["start_f"] - meta1["end_f"]
            if gap <= 0 or gap > max_gap_frames:
                continue

            # Motion-projected spatial check + Deep-EIoU
            proj_gap = min(gap, 15)
            pred_cx = meta1["end_center"][0] + meta1["vx_px"] * proj_gap
            pred_cy = meta1["end_center"][1] + meta1["vy_px"] * proj_gap
            dist_px = float(np.hypot(meta2["start_center"][0] - pred_cx, meta2["start_center"][1] - pred_cy))
            max_allowed_dist_px = min(200.0, max(65.0, gap * 8.5))
            if dist_px > max_allowed_dist_px:
                continue

            eb1 = meta1["end_bbox"]
            shift_x = meta1["vx_px"] * proj_gap
            shift_y = meta1["vy_px"] * proj_gap
            proj_box1 = (eb1[0] + shift_x, eb1[1] + shift_y, eb1[2] + shift_x, eb1[3] + shift_y)
            eiou = compute_expanded_iou(proj_box1, meta2["start_bbox"], expand_ratio=0.5)

            sim = cosine_similarity(emb1, emb2)
            jersey_bonus = 0.15 if (j1 is not None and j1 == j2 and c1 >= 0.6 and c2 >= 0.6) else 0.0
            combined_score = sim + 0.12 * eiou + jersey_bonus

            if combined_score > best_score and (sim >= similarity_thresh - 0.08 or jersey_bonus > 0):
                best_score = combined_score
                best_tid2 = tid2

        if best_tid2 is not None:
            if union(tid1, best_tid2):
                merges_done += 1

    logger.info(f"Stitched {merges_done} tracklet fragments into persistent tracks")

    # Group original tracklets by root ID
    groups = {}
    id_mapping = {}
    for tid in sorted_tids:
        root = find(tid)
        id_mapping[tid] = root
        if root not in groups:
            groups[root] = []
        groups[root].append(tid)

    # Reconstruct merged Tracklets
    stitched_tracklets: dict[int, Tracklet] = {}
    for root_tid, member_tids in groups.items():
        base_tracklet = tracklets[root_tid]
        all_dets = []
        for tid in member_tids:
            all_dets.extend(tracklets[tid].detections)
        all_dets.sort(key=lambda d: d.frame_idx)

        # Remove any duplicate frames just in case
        seen_frames = set()
        deduped_dets = []
        for d in all_dets:
            if d.frame_idx not in seen_frames:
                seen_frames.add(d.frame_idx)
                deduped_dets.append(d)

        new_t = Tracklet(
            track_id=root_tid,
            shot_id=base_tracklet.shot_id,
            cls=base_tracklet.cls,
            team=base_tracklet.team,
        )
        new_t.detections = deduped_dets
        new_t.jersey_number = base_tracklet.jersey_number
        new_t.jersey_number_conf = base_tracklet.jersey_number_conf
        stitched_tracklets[root_tid] = new_t

    return stitched_tracklets, id_mapping
