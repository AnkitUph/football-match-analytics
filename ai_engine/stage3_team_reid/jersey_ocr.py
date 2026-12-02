"""
Stage 3c: Jersey Number OCR (secondary/confirming signal).

Use opportunistically — when it works, it's a near-instant confirm/override
for identity matching in Stage 5. Don't rely on it as a primary signal;
broadcast resolution and player orientation make it unreliable frame to
frame.

HONEST EXPECTATION: on wide broadcast footage (players a few dozen pixels
tall), most individual OCR reads on a torso crop will fail outright or
misread digits. aggregate_jersey_number() is deliberately conservative
(requires multiple independent frames to agree before accepting a number)
specifically because of this — a single lucky high-confidence read is a
known failure mode, not a rare edge case, at this resolution. Expect a
real, possibly large, fraction of tracklets to end up with
jersey_number=None. That's the aggregation working as intended.

HISTORICAL ONE-CROP OBSERVATION (test_11.mp4): tested against the single LARGEST player
bounding box in the entire match (~104x76px, full bbox, no torso crop) —
EasyOCR found zero legible text regions at all (empty result, not a
low-confidence miss). This suggests resolution limited OCR on that crop;
it is not a benchmark across footage. A jersey number is maybe 15-20% of torso height, which on a 104px
full-body box is a handful of pixels, well below what any OCR model can
resolve through broadcast compression. DEFAULT_CONFIG.enable_ocr is set
to False by default; higher-resolution footage still needs a reviewed
accuracy estimate before roster identification relies on OCR output.

An earlier separate Tesseract-based
implementation (CLAHE contrast enhancement, dual-polarity Otsu
binarization, cubic upscaling to 200px height, confidence-weighted
majority voting — a well-designed module in its own right) was tested
against the exact same crop. Zero raw digit candidates on EITHER
polarity, before any confidence filtering. This was a limited manual spot
check, not a comparison of OCR systems or preprocessing methods. Keep OCR
disabled by default and evaluate it only on footage where shirt numbers
are visibly legible. Do not infer accuracy from upscaling or confidence
thresholds alone.
"""

from collections import defaultdict

import numpy as np

from ai_engine.config import TeamReidConfig
from ai_engine.jersey_number_ocr import JerseyNumberReader
from ai_engine.utils.types import Team, Tracklet


def compute_crop_legibility_score(crop: np.ndarray, min_height: int = 48, min_sharpness: float = 20.0) -> float:
    """
    Koshkina & Elder style legibility pre-filter:
    Rejects tiny or motion-blurred player torso crops before running OCR.
    Returns 0.0 for illegible crops, or a positive quality score (height * log1p(sharpness)).
    """
    if crop is None or crop.size == 0:
        return 0.0
    h, w = crop.shape[:2]
    if h < min_height or w < 20:
        return 0.0
    import cv2
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharpness < min_sharpness:
        return 0.0
    return float(h * np.log1p(sharpness))


class JerseyOCR:
    def __init__(self, config: TeamReidConfig):
        self.config = config
        self._reader = None
        self._parseq = None
        self._parseq_tried = False
        self._temporal_reader = JerseyNumberReader()

    def _load_parseq(self):
        if self._parseq_tried:
            return self._parseq
        self._parseq_tried = True
        try:
            import torch
            self._parseq = torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True).eval()
        except Exception:
            self._parseq = None
        return self._parseq

    def _load_reader(self):
        if self._reader is not None:
            return self._reader

        import easyocr
        self._reader = easyocr.Reader(["en"], gpu=False)
        return self._reader

    def read_number(self, crop: np.ndarray, allowed_jerseys: set[int] | None = None) -> tuple[int | None, float]:
        """
        Returns (number, confidence) after legibility gating and optional
        MatchLineup jersey-number whitelist filtering.
        Tries PARSeq (SOTA sports STR) if available, falling back to EasyOCR.
        """
        if compute_crop_legibility_score(crop, min_height=48, min_sharpness=20.0) <= 0.0:
            return None, 0.0

        # 1. Try PARSeq if installed in environment
        parseq = self._load_parseq()
        if parseq is not None:
            try:
                import cv2
                import torch
                from PIL import Image
                from torchvision import transforms

                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                img_size = tuple(parseq.hparams.img_size)
                tf = transforms.Compose([
                    transforms.Resize(img_size, transforms.InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize(0.5, 0.5),
                ])
                tensor = tf(pil_img).unsqueeze(0)
                with torch.no_grad():
                    logits = parseq(tensor)
                    probs = logits.softmax(-1)
                    labels, probs_out = parseq.tokenizer.decode(probs)
                text = (labels[0] or "").strip()
                conf = float(probs_out[0].mean().item()) if len(probs_out[0]) > 0 else 0.0
                if text.isdigit() and 1 <= int(text) <= 99 and conf >= self.config.ocr_min_confidence:
                    num = int(text)
                    if allowed_jerseys is None or num in allowed_jerseys:
                        return num, conf
                return None, 0.0
            except Exception:
                pass

        # 2. EasyOCR fallback (requires taller crop for legibility)
        if crop.shape[0] < 100:
            return None, 0.0
        reader = self._load_reader()
        try:
            results = reader.readtext(crop, allowlist="0123456789")
        except Exception:
            return None, 0.0

        if not results:
            return None, 0.0

        _, text, conf = max(results, key=lambda r: r[2])
        if conf < self.config.ocr_min_confidence or not text.isdigit():
            return None, 0.0
        num = int(text)
        if not (1 <= num <= 99):
            return None, 0.0
        if allowed_jerseys is not None and num not in allowed_jerseys:
            return None, 0.0
        return num, conf


def aggregate_jersey_number(
    readings: list[tuple[int, float]],
    min_agreeing_reads: int = 2,
    allowed_jerseys: set[int] | None = None,
) -> tuple[int | None, float]:
    """
    Majority vote across independent per-frame OCR reads for one tracklet,
    optionally restricted to known squad jersey numbers (`allowed_jerseys`).
    """
    if not readings:
        return None, 0.0

    votes: dict[int, list[float]] = defaultdict(list)
    for number, conf in readings:
        if allowed_jerseys is not None and number not in allowed_jerseys:
            continue
        votes[number].append(conf)

    candidates = [
        (number, len(confs), sum(confs))
        for number, confs in votes.items()
        if len(confs) >= min_agreeing_reads
    ]
    if not candidates:
        return None, 0.0

    candidates.sort(key=lambda c: (c[1], c[2]), reverse=True)
    best_number, best_count, best_conf_sum = candidates[0]
    return best_number, best_conf_sum / best_count


def run_jersey_ocr_for_tracklets(
    tracklets: list[Tracklet],
    video_path: str,
    config: TeamReidConfig,
    max_samples_per_tracklet: int | None = None,
    min_agreeing_reads: int | None = None,
    allowed_jerseys_by_team: dict[Team, set[int]] | None = None,
) -> None:
    """
    Mutates each PLAYER tracklet's .jersey_number/.jersey_number_conf in place.
    Applies a legibility quality gate (height + Laplacian sharpness) and optional
    MatchLineup jersey whitelist before temporal voting.
    """
    import cv2
    from collections import defaultdict

    if max_samples_per_tracklet is None:
        max_samples_per_tracklet = config.ocr_max_samples_per_tracklet
    if min_agreeing_reads is None:
        min_agreeing_reads = config.ocr_min_agreeing_reads

    temporal_reader = JerseyNumberReader()
    ocr = JerseyOCR(config) if temporal_reader.deep_model is None else None

    player_tracklets = [
        t for t in tracklets
        if t.team in (Team.TEAM_A, Team.TEAM_B) and (len(t.detections) >= 8 or len(tracklets) <= 40)
    ]
    if not player_tracklets:
        return

    # Prioritize tallest detections (highest pixel legibility) while maintaining temporal spread
    crops_needed_by_frame: dict[int, list[tuple[Tracklet, tuple]]] = defaultdict(list)
    for t in player_tracklets:
        if not t.detections:
            continue
        ranked_dets = sorted(
            t.detections,
            key=lambda d: (d.bbox[3] - d.bbox[1]),
            reverse=True,
        )[: max_samples_per_tracklet * 2]
        ranked_dets.sort(key=lambda d: d.frame_idx)
        n = len(ranked_dets)
        sample_count = min(max_samples_per_tracklet, n)
        sample_indices = sorted(set(
            round(i * (n - 1) / max(sample_count - 1, 1)) for i in range(sample_count)
        ))
        for idx in sample_indices:
            det = ranked_dets[idx]
            crops_needed_by_frame[det.frame_idx].append((t, det.bbox))

    if not crops_needed_by_frame:
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return

    track_scored_crops: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
    track_readings: dict[int, list] = defaultdict(list)

    try:
        sorted_frames = sorted(crops_needed_by_frame.keys())
        curr_pos = 0

        for target_f in sorted_frames:
            if target_f != curr_pos:
                if 0 < (target_f - curr_pos) <= 8:
                    while curr_pos < target_f:
                        cap.grab()
                        curr_pos += 1
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
                    curr_pos = target_f

            ok, frame = cap.read()
            curr_pos += 1
            if not ok or frame is None:
                continue

            for t, bbox in crops_needed_by_frame[target_f]:
                x1, y1, x2, y2 = map(int, bbox)
                x1, y1 = max(x1, 0), max(y1, 0)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0 or crop.shape[0] < 30 or crop.shape[1] < 12:
                    continue

                # Upper-torso crop (12%-62% height) focuses on jersey back/chest digits
                h_c = crop.shape[0]
                torso_crop = crop[int(h_c * 0.12):max(int(h_c * 0.62), 1), :].copy()
                if torso_crop.size == 0:
                    continue

                legibility = compute_crop_legibility_score(torso_crop, min_height=24, min_sharpness=15.0)
                if legibility <= 0.0:
                    continue

                allowed = allowed_jerseys_by_team.get(t.team) if allowed_jerseys_by_team else None
                if temporal_reader.deep_model is not None:
                    track_scored_crops[t.track_id].append((legibility, torso_crop))
                elif ocr is not None:
                    number, conf = ocr.read_number(torso_crop, allowed_jerseys=allowed)
                    if number is not None:
                        track_readings[t.track_id].append((number, conf))

    finally:
        cap.release()

    for t in player_tracklets:
        allowed = allowed_jerseys_by_team.get(t.team) if allowed_jerseys_by_team else None
        if temporal_reader.deep_model is not None:
            scored = track_scored_crops.get(t.track_id, [])
            if scored:
                scored.sort(key=lambda item: item[0], reverse=True)
                top_crops = [c for _, c in scored[:max_samples_per_tracklet]]
                num, conf = temporal_reader.predict_tracklet_deep(top_crops)
                if num is not None and (allowed is None or num in allowed):
                    t.jersey_number = num
                    t.jersey_number_conf = conf
        else:
            readings = track_readings.get(t.track_id, [])
            if readings:
                jersey_number, jersey_conf = aggregate_jersey_number(
                    readings, min_agreeing_reads, allowed_jerseys=allowed
                )
                t.jersey_number = jersey_number
                t.jersey_number_conf = jersey_conf
