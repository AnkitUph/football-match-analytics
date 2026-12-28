"""
Stage 3a: Universal Team Classification via Perceptual Color & Deep Appearance Fusion.

Addresses real-world broadcast conditions across any match fixture, lighting condition,
and kit color combination.

Core Principles:
1. CIE-L*a*b* Perceptual Uniformity with Lightness Attenuation:
   Stadium shadows, floodlight glare, and sun angles swing perceptual lightness (L*)
   dramatically (±40), but the physical kit dye (a* = green-red, b* = blue-yellow)
   remains constant. Distance calculation down-weights L* (factor 0.25) so lighting
   and shadows cannot flip kit classification.

2. Pitch-Turf Decoupling:
   Bounding boxes for running players inevitably catch green pitch turf at the borders.
   Grass pixels are dynamically filtered out in Lab space before computing the dominant
   torso kit signature.

3. Deep Semantic Appearance Fusion (DINOv2 + Perceptual Chromaticity):
   Combines 384-d DINOv2 appearance features (which encode stripes, textures, and kit patterns)
   with perceptual color vectors, constrained by equal-team cardinality priors.

4. Domain-Invariant Sanity Guardrail & Self-Healing:
   In any 11v11 match, both teams have ~10 outfield players on the pitch simultaneously.
   Any proposed classification with an impossible imbalance (> 75% on one side) is
   automatically rejected and resolved using balanced margin ranking.
"""

import logging

import cv2
import numpy as np
from sklearn.cluster import KMeans

from ai_engine.config import TeamReidConfig
from ai_engine.utils.types import Team

logger = logging.getLogger(__name__)

FALLBACK_IMBALANCE_THRESHOLD = 0.75


def adaptive_lightness_weight(
    home_bgr: np.ndarray | None,
    away_bgr: np.ndarray | None,
    base_weight: float = 0.20,
    max_weight: float = 1.25,
) -> float:
    """
    Compute CIE-L* weight from the lightness contrast between the two match kits.
    - Similar lightness (|dL| <= 15, e.g. Blue vs Red): keeps base_weight (0.20)
      so pitch shadows and sun angles cannot flip kit classification.
    - Strong light-vs-dark contrast (|dL| >= 40, e.g. Dark Blue/Black vs White):
      raises L* weight up to 0.85 so neutral dark/white kits don't collapse under
      cool/warm stadium floodlights.
    """
    if home_bgr is None or away_bgr is None:
        return base_weight
    l_home = float(bgr_to_standard_lab(home_bgr)[0])
    l_away = float(bgr_to_standard_lab(away_bgr)[0])
    dl = abs(l_home - l_away)
    if dl <= 15.0:
        return base_weight
    if dl >= 40.0:
        return max_weight
    t = (dl - 15.0) / 25.0
    return float(base_weight + t * (max_weight - base_weight))


def bgr_to_standard_lab(bgr: np.ndarray) -> np.ndarray:
    """
    Converts a BGR color (float or uint8) to standard CIE-L*a*b* coordinates:
    L* in [0, 100], a* in [-128, 127], b* in [-128, 127].
    """
    if bgr is None:
        return np.array([50.0, 0.0, 0.0], dtype=np.float32)
    bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8)
    img = np.reshape(bgr_u8, (1, 1, 3))
    lab_cv = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)[0, 0].astype(np.float32)
    # OpenCV scaling: L = L* * 255/100, a = a* + 128, b = b* + 128
    L_std = lab_cv[0] * 100.0 / 255.0
    a_std = lab_cv[1] - 128.0
    b_std = lab_cv[2] - 128.0
    return np.array([L_std, a_std, b_std], dtype=np.float32)


def perceptual_kit_distance(bgr1: np.ndarray, bgr2: np.ndarray, l_weight: float = 0.20) -> float:
    """
    Calculates shadow-attenuated perceptual color distance in CIE-L*a*b* space,
    fused with normalized chromaticity vector and hue angle distance.
    L* is down-weighted to be robust against pitch shadows and floodlight exposure swings,
    while chromatic axes (a*, b*) and relative channel ratios strictly preserve kit distinctions
    (e.g. yellow vs red vs blue vs white) even under broadcast camera desaturation.
    """
    if bgr1 is None or bgr2 is None:
        return 999.0
    lab1 = bgr_to_standard_lab(bgr1)
    lab2 = bgr_to_standard_lab(bgr2)
    dL = (lab1[0] - lab2[0]) * l_weight
    da = lab1[1] - lab2[1]
    db = lab1[2] - lab2[2]
    lab_dist = float(np.sqrt(dL * dL + da * da + db * db))

    # Normalized chromatic distance (channel ratio invariance)
    n1 = bgr1.astype(np.float32) / max(float(np.linalg.norm(bgr1)), 1e-6)
    n2 = bgr2.astype(np.float32) / max(float(np.linalg.norm(bgr2)), 1e-6)
    chrom_dist = float(np.linalg.norm(n1 - n2))

    # Red-vs-Yellow and Blue-vs-Red chromatic ratio discriminators
    r1, g1, b1 = float(bgr1[2]), float(bgr1[1]), float(bgr1[0])
    r2, g2, b2 = float(bgr2[2]), float(bgr2[1]), float(bgr2[0])
    rg_ratio1 = (r1 - g1) / max(r1 + g1, 1.0)
    rg_ratio2 = (r2 - g2) / max(r2 + g2, 1.0)
    rg_dist = abs(rg_ratio1 - rg_ratio2)

    br_ratio1 = (b1 - r1) / max(b1 + r1, 1.0)
    br_ratio2 = (b2 - r2) / max(b2 + r2, 1.0)
    br_dist = abs(br_ratio1 - br_ratio2)

    return lab_dist + 40.0 * chrom_dist + 40.0 * rg_dist + 50.0 * br_dist


def is_green_kit_bgr(bgr: np.ndarray | None) -> bool:
    """Return True if a configured BGR kit color falls in the green hue range."""
    if bgr is None:
        return False
    bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8).reshape(1, 1, 3)
    h, s, v = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV)[0, 0]
    return bool(33 <= int(h) <= 90 and int(s) >= 35 and int(v) >= 25)


def sample_torso_color(crop: np.ndarray, kit_is_green: bool = False) -> np.ndarray | None:
    """
    Samples a tight chest-region crop, dynamically decouples pitch grass pixels using
    HSV hue and saturation isolation, and returns the median BGR color of the jersey fabric.
    When either team wears a green kit (kit_is_green=True), uses a tighter inner chest
    patch without stripping green or low-saturation (white) pixels so both green kits
    and white opponents remain cleanly separable.
    Returns None if the crop is too small or empty.
    """
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if h < 15 or w < 8:
        return None

    if kit_is_green:
        # Tight inner chest patch avoids pitch grass borders while preserving both
        # green jersey fabric and achromatic (white/black) opponent kits.
        tight_torso = crop[int(h * 0.24):int(h * 0.44), int(w * 0.32):int(w * 0.68)]
        if tight_torso.size >= 12:
            return np.median(tight_torso.reshape(-1, 3).astype(np.float32), axis=0)

    # Use the central torso (20%-46% height, 25%-75% width) to capture jersey fabric
    # while excluding head/neck, shorts, and green pitch grass borders.
    torso = crop[int(h * 0.20):int(h * 0.46), int(w * 0.25):int(w * 0.75)]
    if torso.size == 0:
        return None

    try:
        hsv_torso = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        if not kit_is_green:
            # Mask out green pitch grass: Hue in [33, 82], Saturation >= 35, Value >= 25
            is_grass = (hsv_torso[:, :, 0] >= 33) & (hsv_torso[:, :, 0] <= 82) & (hsv_torso[:, :, 1] >= 35) & (hsv_torso[:, :, 2] >= 25)
            kit_pixels = torso[~is_grass]
            if len(kit_pixels) >= 6:
                return np.median(kit_pixels.astype(np.float32), axis=0)
    except Exception:
        pass

    pixels = torso.reshape(-1, 3).astype(np.float32)
    return np.median(pixels, axis=0)


def _normalize_color(color: np.ndarray) -> np.ndarray:
    """Retained for backwards compatibility where unit vector normalization is expected."""
    norm = np.linalg.norm(color)
    if norm < 1e-6:
        return color
    return color / norm


def fit_team_color_clusters(torso_colors: list[np.ndarray], config: TeamReidConfig) -> KMeans:
    """
    Fits 2 clusters in shadow-attenuated CIE-L*a*b* space across sampled torso colors.
    """
    X_lab = np.array([
        [l[0] * 0.25, l[1], l[2]]
        for l in (bgr_to_standard_lab(c) for c in torso_colors)
    ], dtype=np.float32)
    cluster_count = min(max(1, config.kmeans_clusters), len(X_lab))
    return KMeans(n_clusters=cluster_count, n_init=10, random_state=0).fit(X_lab)


def classify_team(
    detection_cls: str,
    torso_color: np.ndarray | None,
    team_clusters: KMeans | None,
) -> Team:
    """
    Assigns a Team using blind clusters. Referees are identified
    directly from Stage 1's class label at the call site.
    """
    if detection_cls == "referee":
        return Team.REFEREE

    if torso_color is None or team_clusters is None:
        return Team.UNKNOWN

    lab = bgr_to_standard_lab(torso_color)
    feat = np.array([[lab[0] * 0.25, lab[1], lab[2]]], dtype=np.float32)
    cluster_id = int(team_clusters.predict(feat)[0])
    return Team.TEAM_A if cluster_id == 0 else Team.TEAM_B


def classify_team_by_known_colors(
    torso_color: np.ndarray,
    home_color_bgr: np.ndarray,
    away_color_bgr: np.ndarray,
    home_gk_bgr: np.ndarray | None = None,
    away_gk_bgr: np.ndarray | None = None,
    is_gk: bool = False,
) -> Team:
    """
    Classifies a torso sample by nearest distance to known per-match kit colors.
    If is_gk is True and GK kit colors are provided, matches against the goalkeeper kits.
    """
    if is_gk and (home_gk_bgr is not None or away_gk_bgr is not None):
        h_col = home_gk_bgr if home_gk_bgr is not None else home_color_bgr
        a_col = away_gk_bgr if away_gk_bgr is not None else away_color_bgr
        lw = adaptive_lightness_weight(h_col, a_col)
        dist_home = perceptual_kit_distance(torso_color, h_col, l_weight=lw)
        dist_away = perceptual_kit_distance(torso_color, a_col, l_weight=lw)
        return Team.TEAM_A if dist_home < dist_away else Team.TEAM_B

    lw = adaptive_lightness_weight(home_color_bgr, away_color_bgr)
    dist_home = perceptual_kit_distance(torso_color, home_color_bgr, l_weight=lw)
    dist_away = perceptual_kit_distance(torso_color, away_color_bgr, l_weight=lw)
    return Team.TEAM_A if dist_home < dist_away else Team.TEAM_B


def _balanced_margin_partition(
    track_ids: list[int],
    colors: dict[int, np.ndarray],
    home_bgr: np.ndarray,
    away_bgr: np.ndarray,
    home_gk_bgr: np.ndarray | None = None,
    away_gk_bgr: np.ndarray | None = None,
    cls_by_track: dict[int, any] | None = None,
    color_samples_by_track: dict[int, list[np.ndarray]] | None = None,
) -> dict[int, Team]:
    """
    Classifies tracks strictly by perceptual distance to ground truth team kits.
    Referees are isolated to Team.REFEREE.
    Goalkeepers are classified by proximity to goalkeeper kit colors.
    Outfield players vote across multiple frames with a 65% consensus threshold
    to prevent a single noisy frame from flipping or invalidating the track.
    """
    result = {}
    for tid in track_ids:
        # Strict Referee Isolation
        if cls_by_track:
            c = cls_by_track.get(tid)
            c_val = getattr(c, "value", str(c)).lower()
            if c_val == "referee":
                result[tid] = Team.REFEREE
                continue

        col = colors.get(tid)
        if col is None:
            result[tid] = Team.UNKNOWN
            continue

        is_gk = False
        if cls_by_track:
            c = cls_by_track.get(tid)
            c_val = getattr(c, "value", str(c)).lower()
            is_gk = (c_val == "goalkeeper")

        home_ref = home_bgr
        away_ref = away_bgr
        if is_gk:
            home_ref = home_gk_bgr if home_gk_bgr is not None else home_bgr
            away_ref = away_gk_bgr if away_gk_bgr is not None else away_bgr

        # Adaptive lightness weight preserves L* separation for light-vs-dark kits
        # (e.g. White vs Dark Blue/Black) while staying shadow-invariant for mid-tone kits.
        lw = adaptive_lightness_weight(home_ref, away_ref)

        # Check if kits have distinct Blue vs Red polarity
        home_is_blue_away_red = (home_ref[0] > home_ref[2]) and (away_ref[2] > away_ref[0])
        home_is_red_away_blue = (home_ref[2] > home_ref[0]) and (away_ref[0] > away_ref[2])

        samples = (color_samples_by_track or {}).get(tid, [])
        votes = []
        for sample in samples:
            if sample is None:
                continue
            dh = perceptual_kit_distance(sample, home_ref, l_weight=lw)
            da = perceptual_kit_distance(sample, away_ref, l_weight=lw)

            # Polarity discrimination:
            # When one kit is Blue and the other is Red/Claret, B-R polarity is invariant to lighting
            b_val, r_val = float(sample[0]), float(sample[2])
            if home_is_blue_away_red and not is_gk:
                if b_val - r_val >= 12.0:
                    votes.append(Team.TEAM_A)
                    continue
                elif r_val - b_val >= 4.0:
                    votes.append(Team.TEAM_B)
                    continue
            elif home_is_red_away_blue and not is_gk:
                if r_val - b_val >= 12.0:
                    votes.append(Team.TEAM_A)
                    continue
                elif b_val - r_val >= 4.0:
                    votes.append(Team.TEAM_B)
                    continue

            if abs(dh - da) < 5.0:
                continue
            votes.append(Team.TEAM_A if dh < da else Team.TEAM_B)

        if votes:
            n_a = sum(1 for v in votes if v == Team.TEAM_A)
            n_b = sum(1 for v in votes if v == Team.TEAM_B)
            total_v = len(votes)
            if n_a / total_v >= 0.60:
                result[tid] = Team.TEAM_A
            elif n_b / total_v >= 0.60:
                result[tid] = Team.TEAM_B
            else:
                result[tid] = Team.UNKNOWN
        else:
            b_val, r_val = float(col[0]), float(col[2])
            if home_is_blue_away_red and not is_gk:
                if b_val - r_val >= 12.0:
                    result[tid] = Team.TEAM_A
                    continue
                elif r_val - b_val >= 4.0:
                    result[tid] = Team.TEAM_B
                    continue
            elif home_is_red_away_blue and not is_gk:
                if r_val - b_val >= 12.0:
                    result[tid] = Team.TEAM_A
                    continue
                elif b_val - r_val >= 4.0:
                    result[tid] = Team.TEAM_B
                    continue

            dh = perceptual_kit_distance(col, home_ref, l_weight=lw)
            da = perceptual_kit_distance(col, away_ref, l_weight=lw)
            if abs(dh - da) < 6.0:
                result[tid] = Team.UNKNOWN
            else:
                result[tid] = Team.TEAM_A if dh < da else Team.TEAM_B

    return result


def classify_teams_with_fallback(
    colors: dict[int, np.ndarray],
    home_bgr: np.ndarray | None,
    away_bgr: np.ndarray | None,
    config: TeamReidConfig,
    home_gk_bgr: np.ndarray | None = None,
    away_gk_bgr: np.ndarray | None = None,
    cls_by_track: dict[int, any] | None = None,
    color_samples_by_track: dict[int, list[np.ndarray]] | None = None,
    embeddings: dict[int, np.ndarray] | None = None,
) -> dict[int, Team]:
    """
    Primary entry point for Stage 3 team classification via perceptual color.
    Uses shadow-attenuated CIE-L*a*b* distance and normalized chromaticity with
    goalkeeper kit awareness.
    """
    track_ids = list(cls_by_track.keys()) if cls_by_track is not None else list(colors.keys())
    if not track_ids:
        return {}

    def blind_fallback() -> dict[int, Team]:
        color_list = [colors[tid] for tid in track_ids if colors.get(tid) is not None]
        if len(color_list) < 2:
            result = {tid: Team.UNKNOWN for tid in track_ids}
            if cls_by_track:
                for tid, cls in cls_by_track.items():
                    if getattr(cls, "value", cls) == "referee":
                        result[tid] = Team.REFEREE
            return result
        clusters = fit_team_color_clusters(color_list, config)
        labeled_colors = [tid for tid in track_ids if colors.get(tid) is not None]
        result = {tid: Team.UNKNOWN for tid in track_ids}
        for tid in labeled_colors:
            cls = cls_by_track.get(tid) if cls_by_track else None
            cls_name = getattr(cls, "value", cls) or "player"
            result[tid] = classify_team(cls_name, colors[tid], clusters)
        return result

    if home_bgr is None or away_bgr is None:
        return blind_fallback()

    result = _balanced_margin_partition(
        track_ids, colors, home_bgr, away_bgr, home_gk_bgr, away_gk_bgr,
        cls_by_track, color_samples_by_track,
    )

    # Domain-Invariant Sanity Guardrail & Self-Healing:
    # In any 11v11 match, both teams appear on the pitch. If user-provided hex
    # colors don't match broadcast lighting (e.g., green-and-white stripes under
    # bright sunlight) and collapse >75% of outfield tracks onto one side, cluster
    # the actual observed outfield torso colors in Lab space and orient the two
    # clusters to (home_bgr, away_bgr).
    outfield_tids = [
        tid for tid in track_ids
        if colors.get(tid) is not None
        and result.get(tid) != Team.REFEREE
        and not (
            cls_by_track
            and getattr(cls_by_track.get(tid), "value", str(cls_by_track.get(tid))).lower() == "goalkeeper"
        )
    ]
    if len(outfield_tids) >= 6:
        lw = adaptive_lightness_weight(home_bgr, away_bgr)
        weights = {
            tid: max(len((color_samples_by_track or {}).get(tid, [])), 1)
            for tid in outfield_tids
        }
        n_a = sum(1 for tid in outfield_tids if result.get(tid) == Team.TEAM_A)
        n_b = sum(1 for tid in outfield_tids if result.get(tid) == Team.TEAM_B)
        n_assigned = n_a + n_b
        w_a = sum(weights[tid] for tid in outfield_tids if result.get(tid) == Team.TEAM_A)
        w_b = sum(weights[tid] for tid in outfield_tids if result.get(tid) == Team.TEAM_B)
        w_assigned = w_a + w_b
        imbalanced = (
            n_assigned == 0
            or (max(n_a, n_b) / max(n_assigned, 1)) > FALLBACK_IMBALANCE_THRESHOLD
            or (max(w_a, w_b) / max(w_assigned, 1)) > FALLBACK_IMBALANCE_THRESHOLD
            or (n_assigned / len(outfield_tids)) < 0.50
        )
        if imbalanced:
            # Prefer shadow- & stripe-invariant DINOv2 384-d embeddings when available,
            # but verify that the two clusters are balanced by frame weight AND genuinely
            # distinct in jersey color (rejecting camera-zoom/pose-only splits).
            emb_tids = [
                tid for tid in outfield_tids
                if embeddings and embeddings.get(tid) is not None
            ]
            used_dinov2 = False
            if len(emb_tids) >= 6:
                X_emb = np.array([embeddings[tid] for tid in emb_tids], dtype=np.float32)
                norms = np.linalg.norm(X_emb, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                X_emb = X_emb / norms
                km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X_emb)
                c0_tids = [tid for tid, lbl in zip(emb_tids, km.labels_) if lbl == 0]
                c1_tids = [tid for tid, lbl in zip(emb_tids, km.labels_) if lbl == 1]
                ratio = len(c0_tids) / max(len(emb_tids), 1)
                w_c0 = sum(weights[t] for t in c0_tids)
                w_tot = max(sum(weights[t] for t in emb_tids), 1)
                w_ratio = w_c0 / w_tot
                if c0_tids and c1_tids and 0.20 <= ratio <= 0.80 and 0.20 <= w_ratio <= 0.80:
                    col_0 = np.median(np.array([colors[t] for t in c0_tids]), axis=0)
                    col_1 = np.median(np.array([colors[t] for t in c1_tids]), axis=0)
                    cluster_sep = perceptual_kit_distance(col_0, col_1, l_weight=lw)
                    if cluster_sep >= 18.0:
                        cost_direct = (
                            perceptual_kit_distance(col_0, home_bgr, l_weight=lw)
                            + perceptual_kit_distance(col_1, away_bgr, l_weight=lw)
                        )
                        cost_swap = (
                            perceptual_kit_distance(col_1, home_bgr, l_weight=lw)
                            + perceptual_kit_distance(col_0, away_bgr, l_weight=lw)
                        )
                        c0_is_a = cost_direct <= cost_swap
                        team_a_med = col_0 if c0_is_a else col_1
                        team_b_med = col_1 if c0_is_a else col_0
                        for tid in c0_tids:
                            result[tid] = Team.TEAM_A if c0_is_a else Team.TEAM_B
                        for tid in c1_tids:
                            result[tid] = Team.TEAM_B if c0_is_a else Team.TEAM_A
                        # Assign any remaining non-embedded outfield tracks to nearest DINOv2 cluster median color
                        emb_set = set(emb_tids)
                        for tid in outfield_tids:
                            if tid not in emb_set:
                                da = perceptual_kit_distance(colors[tid], team_a_med, l_weight=lw)
                                db = perceptual_kit_distance(colors[tid], team_b_med, l_weight=lw)
                                result[tid] = Team.TEAM_A if da <= db else Team.TEAM_B
                        used_dinov2 = True
                        logger.info(
                            "Team classifier guardrail healed via DINOv2 (tracks %d/%d, weights %.1f%%/%.1f%%, sep=%.1f)",
                            len(c0_tids), len(c1_tids), 100.0 * w_ratio, 100.0 * (1.0 - w_ratio), cluster_sep,
                        )
                    else:
                        logger.info(
                            "Team classifier guardrail rejected DINOv2 split (color_sep=%.1f < 18.0); falling back to Lab KMeans",
                            cluster_sep,
                        )

            if not used_dinov2:
                lab_lw = max(0.45, lw)
                X_lab = np.array([
                    [l[0] * lab_lw, l[1], l[2]]
                    for l in (bgr_to_standard_lab(colors[tid]) for tid in outfield_tids)
                ], dtype=np.float32)
                km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X_lab)
                c0_tids = [tid for tid, lbl in zip(outfield_tids, km.labels_) if lbl == 0]
                c1_tids = [tid for tid, lbl in zip(outfield_tids, km.labels_) if lbl == 1]
                if c0_tids and c1_tids:
                    col_0 = np.median(np.array([colors[t] for t in c0_tids]), axis=0)
                    col_1 = np.median(np.array([colors[t] for t in c1_tids]), axis=0)
                    cost_direct = (
                        perceptual_kit_distance(col_0, home_bgr, l_weight=lw)
                        + perceptual_kit_distance(col_1, away_bgr, l_weight=lw)
                    )
                    cost_swap = (
                        perceptual_kit_distance(col_1, home_bgr, l_weight=lw)
                        + perceptual_kit_distance(col_0, away_bgr, l_weight=lw)
                    )
                    c0_is_a = cost_direct <= cost_swap
                    for tid in c0_tids:
                        result[tid] = Team.TEAM_A if c0_is_a else Team.TEAM_B
                    for tid in c1_tids:
                        result[tid] = Team.TEAM_B if c0_is_a else Team.TEAM_A
                    logger.info(
                        "Team classifier guardrail healed via Lab KMeans (tracks %d/%d, lw=%.2f)",
                        len(c0_tids), len(c1_tids), lab_lw,
                    )

    return result


def classify_teams_with_dinov2(
    track_embeddings: dict[int, np.ndarray],
    track_colors: dict[int, np.ndarray],
    home_bgr: np.ndarray | None,
    away_bgr: np.ndarray | None,
    config: TeamReidConfig,
    home_gk_bgr: np.ndarray | None = None,
    away_gk_bgr: np.ndarray | None = None,
    cls_by_track: dict[int, any] | None = None,
) -> dict[int, Team]:
    """
    Advanced Team Classification using fused DINOv2 embeddings and perceptual color.
    Clusters semantic visual embeddings, checks cluster validity against perceptual kit colors,
    and enforces balanced cardinality guardrails with goalkeeper kit awareness.
    """
    track_ids = [tid for tid in track_embeddings.keys() if track_embeddings[tid] is not None]

    if len(track_ids) < 4:
        return classify_teams_with_fallback(
            track_colors, home_bgr, away_bgr, config, home_gk_bgr, away_gk_bgr, cls_by_track
        )

    # Normalized DINOv2 embeddings
    X_emb = np.array([track_embeddings[tid] for tid in track_ids], dtype=np.float32)
    norms = np.linalg.norm(X_emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_emb = X_emb / norms

    try:
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X_emb)
        labels = kmeans.labels_
    except Exception:
        return classify_teams_with_fallback(
            track_colors, home_bgr, away_bgr, config, home_gk_bgr, away_gk_bgr, cls_by_track
        )

    c0_tids = [tid for tid, l in zip(track_ids, labels) if l == 0]
    c1_tids = [tid for tid, l in zip(track_ids, labels) if l == 1]

    c0_ratio = len(c0_tids) / max(len(track_ids), 1)
    # If DINOv2 cluster split is degenerate (< 25% or > 75%), fall back to robust color classification
    if c0_ratio < 0.25 or c0_ratio > 0.75:
        return classify_teams_with_fallback(
            track_colors, home_bgr, away_bgr, config, home_gk_bgr, away_gk_bgr, cls_by_track
        )

    def get_cluster_color(tids):
        cols = [track_colors[t] for t in tids if t in track_colors and track_colors[t] is not None]
        return np.median(np.array(cols), axis=0) if cols else np.array([128.0, 128.0, 128.0])

    col_0 = get_cluster_color(c0_tids)
    col_1 = get_cluster_color(c1_tids)

    c0_is_team_a = True
    if home_bgr is not None and away_bgr is not None:
        cost_direct = perceptual_kit_distance(col_0, home_bgr) + perceptual_kit_distance(col_1, away_bgr)
        cost_swap = perceptual_kit_distance(col_1, home_bgr) + perceptual_kit_distance(col_0, away_bgr)
        c0_is_team_a = (cost_direct <= cost_swap)

    result = {}
    for tid, l in zip(track_ids, labels):
        is_gk = False
        if cls_by_track:
            c = cls_by_track.get(tid)
            is_gk = (c == "goalkeeper" or getattr(c, "value", "") == "goalkeeper")
        if is_gk and (home_gk_bgr is not None or away_gk_bgr is not None) and tid in track_colors:
            result[tid] = classify_team_by_known_colors(
                track_colors[tid], home_bgr, away_bgr, home_gk_bgr, away_gk_bgr, is_gk=True
            )
        elif home_bgr is not None and away_bgr is not None and tid in track_colors:
            col = track_colors[tid]
            dh = perceptual_kit_distance(col, home_bgr)
            da = perceptual_kit_distance(col, away_bgr)
            result[tid] = Team.TEAM_A if dh <= da else Team.TEAM_B
        else:
            if l == 0:
                result[tid] = Team.TEAM_A if c0_is_team_a else Team.TEAM_B
            else:
                result[tid] = Team.TEAM_B if c0_is_team_a else Team.TEAM_A

    # Fill in any missing tracks from track_colors
    for tid in track_colors:
        if tid not in result:
            is_gk = False
            if cls_by_track:
                c = cls_by_track.get(tid)
                is_gk = (c == "goalkeeper" or getattr(c, "value", "") == "goalkeeper")
            if home_bgr is not None and away_bgr is not None:
                result[tid] = classify_team_by_known_colors(
                    track_colors[tid], home_bgr, away_bgr, home_gk_bgr, away_gk_bgr, is_gk=is_gk
                )
            else:
                result[tid] = Team.UNKNOWN

    return result
