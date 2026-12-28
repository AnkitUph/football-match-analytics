"""
Central configuration for the ai_engine pipeline.

Keep all tunables here rather than scattered across stage modules — when
you're debugging "why did identity X swap after that cut", you want one
place to check thresholds, not five.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

AI_ENGINE_ROOT = Path(__file__).resolve().parent
MODELS_DIR = AI_ENGINE_ROOT / "models"

# Your trained detection weights (best.pt from the Kaggle notebook).
DETECTION_MODEL_PATH = MODELS_DIR / "best.pt"
OPENVINO_MODEL_DIR = MODELS_DIR / "best_openvino_model"


def _resolve_default_detection_model() -> Path:
    """Resolve detection model path from env or available local artifacts."""
    env_model = os.environ.get("AI_ENGINE_DETECTION_MODEL", "").strip()
    if env_model:
        return Path(env_model)
    if OPENVINO_MODEL_DIR.exists():
        return OPENVINO_MODEL_DIR
    return DETECTION_MODEL_PATH


def _resolve_default_device() -> str:
    """Resolve inference device from env, probing OpenVINO GPU with CPU fallback."""
    env_device = os.environ.get("AI_ENGINE_DEVICE", "").strip()
    if env_device:
        return env_device

    model_path = _resolve_default_detection_model()
    is_openvino = model_path.is_dir() or model_path.suffix.lower() == ".xml"
    if is_openvino:
        try:
            import openvino as ov
            devices = ov.Core().available_devices
            if any(d.upper().startswith("GPU") for d in devices):
                return "intel:gpu"
        except Exception:
            pass
        return "intel:cpu"

    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"

# Class index -> label, matches your Kaggle training run.
CLASS_NAMES = {
    0: "ball",
    1: "goalkeeper",
    2: "player",
    3: "referee",
}


# ---------------------------------------------------------------------------
# Stage 1: Detection
# ---------------------------------------------------------------------------

@dataclass
class DetectionConfig:
    model_path: Path = field(default_factory=_resolve_default_detection_model)
    imgsz: int = 640
    conf_thresh: float = 0.12
    # Ball-specific override, matching broadcast detection sensitivity
    ball_conf_thresh: float = 0.12
    iou_thresh: float = 0.45
    device: str = field(default_factory=_resolve_default_device)  # e.g. "intel:gpu", "intel:cpu", "cpu", "cuda:0"
    target_fps: int = 25       # full native 25fps tracking for maximum tracking precision


# ---------------------------------------------------------------------------
# Stage 2: Tracking (BoT-SORT)
# ---------------------------------------------------------------------------

@dataclass
class TrackingConfig:
    tracker_yaml: Path = AI_ENGINE_ROOT / "stage2_tracking" / "botsort.yaml"
    track_buffer: int = 90
    match_thresh: float = 0.8
    new_track_thresh: float = 0.18
    gmc_method: str = "sparseOptFlow"
    enable_stitching: bool = True
    stitch_max_gap_frames: int = 50
    stitch_similarity_thresh: float = 0.85


# ---------------------------------------------------------------------------
# Stage 2.5: Shot boundary detection
# ---------------------------------------------------------------------------

@dataclass
class ShotDetectionConfig:
    # PySceneDetect ContentDetector threshold — lower = more sensitive to cuts.
    content_threshold: float = 27.0
    min_scene_len_frames: int = 8
    # Heuristic thresholds for classifying a shot as usable ("main_wide").
    min_green_ratio: float = 0.35
    min_line_pixels: int = 400


# ---------------------------------------------------------------------------
# Stage 3: Team classification + Re-ID + Jersey OCR
# ---------------------------------------------------------------------------

@dataclass
class TeamReidConfig:
    n_teams: int = 2  # + referee, handled separately
    kmeans_clusters: int = 2
    use_hf_dinov2: bool = True
    hf_model_name: str = "facebook/dinov2-small"
    reid_model_name: str = "facebook/dinov2-small"
    reid_embedding_dim: int = 384
    reid_batch_size: int = 16
    reid_similarity_threshold: float = 0.6  # below this -> not a confident match
    ocr_enabled: bool = True
    ocr_min_confidence: float = 0.5
    # Stage 3c sampling — see ai_engine/stage3_team_reid/jersey_ocr.py.
    # Kept here (not hardcoded in jersey_ocr.py) so they can be tuned
    # without touching pipeline code, same pattern as every other stage.
    ocr_max_samples_per_tracklet: int = 10
    ocr_min_agreeing_reads: int = 2  # reads that must agree before accepting a number


# ---------------------------------------------------------------------------
# Stage 4: Ball tracking
# ---------------------------------------------------------------------------

@dataclass
class BallTrackingConfig:
    interpolation_max_gap_frames: int = 30  # bridge up to ~1.2s — broadcast matches have ~1s cut-away gaps
    kalman_process_noise: float = 1e-2
    kalman_measurement_noise: float = 1e-1


# ---------------------------------------------------------------------------
# Stage 5: Pitch mapping + identity association
# ---------------------------------------------------------------------------

@dataclass
class PitchMappingConfig:
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    max_gallery_size: int = 22
    max_per_team: int = 11
    min_tracklet_duration_sec: float = 0.08  # filter transient single-frame noise tracklets (>=2 frames kept)
    homography_ransac_thresh: float = 5.0


# ---------------------------------------------------------------------------
# Stage 6: Event detection
# ---------------------------------------------------------------------------

@dataclass
class EventDetectionConfig:
    possession_radius_m: float = 3.2
    possession_min_frames: int = 5
    pass_min_ball_speed_change: float = 5.0  # m/s delta, tune empirically


# ---------------------------------------------------------------------------
# Top-level pipeline config
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    shot_detection: ShotDetectionConfig = field(default_factory=ShotDetectionConfig)
    team_reid: TeamReidConfig = field(default_factory=TeamReidConfig)
    ball_tracking: BallTrackingConfig = field(default_factory=BallTrackingConfig)
    pitch_mapping: PitchMappingConfig = field(default_factory=PitchMappingConfig)
    event_detection: EventDetectionConfig = field(default_factory=EventDetectionConfig)

    # Feature flags. Keep optional multi-shot and Re-ID processing explicit
    # until the configured detector and tracker have been reviewed on footage.
    enable_shot_detection: bool = False
    enable_reid: bool = False
    # Lineup-whitelisted, legibility-gated Jersey OCR (only runs on tall,
    # sharp torso crops and filters against MatchLineup squad numbers).
    enable_ocr: bool = True


DEFAULT_CONFIG = PipelineConfig()
