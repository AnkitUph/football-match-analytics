"""
Integration tests for Stages 1 through 6 verifying fixes and module stability.
"""

import numpy as np
import pytest

from ai_engine.config import PipelineConfig, MODELS_DIR
from ai_engine.stage1_detection.model_loader import get_yolo_model
from ai_engine.stage2_5_shot_detection.shot_detector import classify_shot
from ai_engine.stage4_ball_tracking.ball_tracker import interpolate_gaps
from ai_engine.stage5_pitch_mapping.homography_tracker import HomographyTracker
from ai_engine.stage5_pitch_mapping.smart_assist import has_local_pitch_model, _get_local_pitch_model
from ai_engine.stage6_event_detection.events import detect_possession, detect_passes
from ai_engine.utils.types import BallTrajectoryPoint, Detection, MasterIdentity, ObjectClass, PitchPoint, ShotType, Team


def test_stage1_model_loading_and_class_names():
    cfg = PipelineConfig().detection
    if not cfg.model_path.exists():
        pytest.skip(f"Local detection model not present at {cfg.model_path}")
    model = get_yolo_model(cfg)
    assert model is not None
    model_names = getattr(model, "names", None)
    if model_names is not None:
        names = [str(n).lower() for n in (model_names.values() if isinstance(model_names, dict) else model_names)]
        assert "ball" in names
        assert "player" in names


def test_stage2_5_shot_classifier_opencv_shape_resilience():
    cfg = PipelineConfig().shot_detection
    # Blank frame -> OTHER
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    assert classify_shot(blank, cfg) == ShotType.OTHER

    # Green turf dummy frame
    green_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # BGR green: high green channel, moderate red and blue
    green_frame[:, :] = (35, 120, 35)
    # Draw white pitch lines
    for y in range(100, 600, 50):
        green_frame[y:y+3, :] = (255, 255, 255)
    shot_type = classify_shot(green_frame, cfg)
    assert shot_type in (ShotType.MAIN_WIDE, ShotType.CLOSE_UP)


def test_stage4_ball_gap_interpolation():
    cfg = PipelineConfig().ball_tracking
    # 10 frames with ball at x=100+i*5, gap between frames 3 and 7
    balls = {}
    for f in [0, 1, 2, 3, 7, 8, 9]:
        balls[f] = Detection(frame_idx=f, cls=ObjectClass.BALL, conf=0.8, x1=100 + f * 5, y1=200, x2=110 + f * 5, y2=210)
    for f in [4, 5, 6]:
        balls[f] = None

    interpolated = interpolate_gaps(balls, cfg, frame_width=1920, frame_height=1080)
    assert len(interpolated) == 10
    # Gap frames should be flagged as interpolated
    for pt in interpolated:
        if pt.frame_idx in (4, 5, 6):
            assert pt.interpolated is True
            assert pt.x_m is not None
            assert pt.y_m is not None
        else:
            assert pt.interpolated is False


def test_stage5_pitch_keypoint_model_exists():
    if not has_local_pitch_model():
        from ai_engine.stage5_pitch_mapping.smart_assist import detect_pitch_keypoints
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        assert detect_pitch_keypoints(blank, api_key=None) == []
        pytest.skip("Optional local pitch_keypoints_best.pt is not installed")
    model = _get_local_pitch_model()
    assert model is not None


def test_stage5_homography_condition_number_threshold():
    cfg = PipelineConfig().pitch_mapping
    tracker = HomographyTracker(cfg)

    # Realistic 1080p pixel to pitch meter coordinates
    img_pts = [(960.0, 540.0), (1200.0, 300.0), (1200.0, 800.0), (700.0, 300.0), (700.0, 800.0)]
    pitch_pts = [(0.0, 0.0), (20.0, 15.0), (20.0, -15.0), (-20.0, 15.0), (-20.0, -15.0)]
    dummy_frame = np.full((1080, 1920, 3), 60, dtype=np.uint8)

    ok = tracker.bootstrap(dummy_frame, img_pts, pitch_pts)
    assert ok is True
    assert tracker.current_H is not None
    cond = np.linalg.cond(tracker.current_H)
    # Ensure tolerance accommodates broadcast 1080p scale (< 5,000,000)
    assert cond < 5000000


def test_stage6_events_detection():
    cfg = PipelineConfig().event_detection
    # Setup dummy identities
    id1 = MasterIdentity(master_id=1, team=Team.TEAM_A, reid_embedding=[0.0]*384)
    id2 = MasterIdentity(master_id=2, team=Team.TEAM_A, reid_embedding=[0.0]*384)
    id3 = MasterIdentity(master_id=3, team=Team.TEAM_B, reid_embedding=[0.0]*384)

    # Player 1 near (0, 0), Player 2 near (20, 0), Player 3 near (-20, 0)
    for f in range(50):
        id1.trajectory[f] = PitchPoint(x_m=0.0, y_m=0.0)
        id2.trajectory[f] = PitchPoint(x_m=20.0, y_m=0.0)
        id3.trajectory[f] = PitchPoint(x_m=-20.0, y_m=0.0)

    # Ball starts at Player 1, moves to Player 2
    ball_traj = []
    for f in range(25):
        ball_traj.append(BallTrajectoryPoint(frame_idx=f, x_m=0.0, y_m=0.0, interpolated=False))
    for f in range(25, 50):
        ball_traj.append(BallTrajectoryPoint(frame_idx=f, x_m=20.0, y_m=0.0, interpolated=False))

    possession = detect_possession(ball_traj, [id1, id2, id3], cfg)
    assert len(possession) > 0
    passes = detect_passes(possession, [id1, id2, id3])
    # Expect pass from player 1 to player 2
    assert len(passes) >= 1
    assert passes[0].player_master_id == 1
    assert passes[0].target_master_id == 2


def test_upgrade1_legibility_gate_and_lineup_whitelist_ocr():
    from ai_engine.stage3_team_reid.jersey_ocr import (
        aggregate_jersey_number,
        compute_crop_legibility_score,
    )
    # Blank/blurry crop must be rejected by legibility gate
    blurry = np.full((60, 30, 3), 120, dtype=np.uint8)
    assert compute_crop_legibility_score(blurry) == 0.0

    # High-contrast crisp synthetic crop passes legibility gate
    sharp = np.zeros((60, 30, 3), dtype=np.uint8)
    sharp[15:45, 8:22] = 255
    assert compute_crop_legibility_score(sharp) > 0.0

    # Lineup whitelist rejects impossible numbers even with multiple reads
    readings = [(99, 0.95), (99, 0.92), (10, 0.85), (10, 0.82)]
    num, conf = aggregate_jersey_number(readings, min_agreeing_reads=2, allowed_jerseys={2, 10, 19})
    assert num == 10
    assert conf > 0.8


def test_upgrade2_deep_eiou_and_jersey_anchored_stitcher():
    from ai_engine.stage2_tracking.stitcher import compute_expanded_iou, stitch_tracklets
    from ai_engine.utils.types import Tracklet

    assert compute_expanded_iou((100, 100, 140, 200), (145, 100, 185, 200), expand_ratio=0.5) > 0.0

    # Two fragments of same player separated by 10 frames with motion continuity + matching jersey
    t1 = Tracklet(track_id=1, shot_id=0, cls=ObjectClass.PLAYER, team=Team.TEAM_A, jersey_number=10, jersey_number_conf=0.9)
    t2 = Tracklet(track_id=2, shot_id=0, cls=ObjectClass.PLAYER, team=Team.TEAM_A, jersey_number=10, jersey_number_conf=0.9)
    t3 = Tracklet(track_id=3, shot_id=0, cls=ObjectClass.PLAYER, team=Team.TEAM_A, jersey_number=7, jersey_number_conf=0.9)
    for f in range(0, 10):
        t1.detections.append(Detection(frame_idx=f, cls=ObjectClass.PLAYER, conf=0.9, x1=100 + f * 3, y1=200, x2=140 + f * 3, y2=300))
    for f in range(20, 30):
        t2.detections.append(Detection(frame_idx=f, cls=ObjectClass.PLAYER, conf=0.9, x1=155 + (f - 20) * 3, y1=200, x2=195 + (f - 20) * 3, y2=300))
        t3.detections.append(Detection(frame_idx=f, cls=ObjectClass.PLAYER, conf=0.9, x1=155 + (f - 20) * 3, y1=200, x2=195 + (f - 20) * 3, y2=300))

    emb = np.ones(384, dtype=np.float32)
    emb /= np.linalg.norm(emb)
    stitched, mapping = stitch_tracklets(
        {1: t1, 2: t2, 3: t3},
        {1: emb, 2: emb, 3: emb},
        max_gap_frames=30,
        similarity_thresh=0.84,
    )
    # t1 merges with t2 (matching jersey #10), NEVER with t3 (conflicting jersey #7)
    assert mapping[1] == mapping[2]
    assert mapping[3] != mapping[1]


def test_option4_hybrid_goal_verifier_parsing_and_kickoff_reset():
    from ai_engine.stage6_event_detection.goal_verifier import _parse_score_text, has_kickoff_reset

    assert _parse_score_text("0-0") == (0, 0)
    assert _parse_score_text("40-0") == (0, 0)
    assert _parse_score_text("1:0") == (1, 0)
    assert _parse_score_text("1-05") == (1, 0)
    assert _parse_score_text("2-1") == (2, 1)
    assert _parse_score_text("invalid") is None

    # Kickoff reset: ball at center spot, Team A in negative half, Team B in positive half
    ball = [BallTrajectoryPoint(frame_idx=500, x_m=0.5, y_m=-0.4, interpolated=False)]
    ids = []
    for k in range(3):
        ia = MasterIdentity(master_id=k + 1, team=Team.TEAM_A, reid_embedding=[0.0] * 384)
        ia.trajectory[500] = PitchPoint(x_m=-10.0 - k * 5.0, y_m=0.0)
        ib = MasterIdentity(master_id=k + 10, team=Team.TEAM_B, reid_embedding=[0.0] * 384)
        ib.trajectory[500] = PitchPoint(x_m=10.0 + k * 5.0, y_m=0.0)
        ids.extend([ia, ib])
    assert has_kickoff_reset(450, ball, ids, window_frames=100) is True


