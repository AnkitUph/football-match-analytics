"""
Stage 6b: Hybrid Multi-Modal Goal Verifier.

Combines three complementary signals to achieve high-precision automatic goal
detection across both TV broadcasts and raw/amateur football footage:

  1. Primary (Broadcast): Scorebug / Scoreboard OCR Delta
     - Auto-locates the TV scoreboard using the match's home/away short names
       (e.g. CHE / BUR) in the top corners.
     - Samples the upscaled score pill coarsely (every 30s) and uses binary
       search to pinpoint the exact second a score increments (+1) and holds
       steady across consecutive samples (immune to fouls, injuries, saves,
       and VAR reversals).
  2. Confirming Signal: Audio Crowd-Roar Energy Spike (FFmpeg 8kHz mono RMS)
     - Extracts 1-second audio energy in < 2 seconds to pinpoint the exact
       moment of the goal within the 15-60s window preceding a scorebug flip,
       and to separate loud goal celebrations from quiet injury stoppages.
  3. Fallback (Amateur / No Scoreboard): Center-Circle Kickoff Reset
     - Verifies that after a sustained celebration/replay cut (>= 20s), play
       resumes near the center spot (|x| <= 7m, |y| <= 7m) with both teams
       separated on opposite halves of the halfway line.
"""

import logging
import re
import subprocess
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_EASYOCR_READER = None


def _get_easyocr_reader():
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr
        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _EASYOCR_READER


def _parse_score_text(text: str) -> tuple[int, int] | None:
    """Parse a score string like '0-0', '1-0', '2:1' into (left, right)."""
    if not text:
        return None
    cleaned = text.strip().replace(":", "-").replace("—", "-").replace("–", "-")
    # Prefer strict single-digit pair around separator so stray border artifacts
    # (e.g. '40-0' or '1-05' from pill edge borders) still parse cleanly as (0, 0) / (1, 0).
    m = re.search(r"(\d)\s*[-]\s*(\d)", cleaned)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    digits = re.findall(r"\d", cleaned)
    if len(digits) == 2:
        return (int(digits[0]), int(digits[1]))
    return None


def _read_score_pill(reader, frame: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[int, int] | None:
    """Crop, 4x upscale with border padding (raw + Otsu fallback), and OCR the score pill."""
    x1, y1, x2, y2 = roi
    h, w = frame.shape[:2]
    pill = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if pill.size == 0 or pill.shape[0] < 6 or pill.shape[1] < 10:
        return None

    gray = cv2.cvtColor(pill, cv2.COLOR_BGR2GRAY) if pill.ndim == 3 else pill
    up = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    padded_bw = cv2.copyMakeBorder(bw, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=int(bw[0, 0]))

    bg_val = int(np.median(up[0, :]))
    padded_gray = cv2.copyMakeBorder(up, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=bg_val)

    # Try padded Otsu first (highest hit rate on thin digits like '1'), then raw grayscale
    for img in (padded_bw, padded_gray):
        try:
            results = reader.readtext(img, allowlist="0123456789-:")
        except Exception:
            continue
        if not results:
            continue
        results.sort(key=lambda r: min(p[0] for p in r[0]))
        combined = " ".join(t for _, t, c in results if c >= 0.25)
        parsed = _parse_score_text(combined)
        if parsed is not None:
            return parsed
        for _, t, c in sorted(results, key=lambda r: -r[2]):
            if c >= 0.25:
                parsed = _parse_score_text(t)
                if parsed is not None:
                    return parsed
    return None


def _team_match_tokens(short_name: str, full_name: str = "") -> list[str]:
    """Return uppercase tokens that can identify a team on any TV scorebug (e.g. FCB or BAYERN)."""
    generic = {"FC", "CF", "SC", "AS", "AC", "CD", "UD", "RB", "SV", "TSG", "VFB", "VFL", "1.", "DE", "LA", "EL"}
    tokens = []
    short = (short_name or "").strip().upper()
    if len(short) >= 2:
        tokens.append(short[:3])
        if len(short) > 3:
            tokens.append(short)
    for word in re.findall(r"[A-Za-z0-9]+", (full_name or "").upper()):
        if len(word) >= 4 and word not in generic:
            tokens.append(word)
    # Deduplicate preserving order
    seen, out = set(), []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _locate_scorebug_roi(
    cap: cv2.VideoCapture,
    reader,
    total_frames: int,
    home_short: str,
    away_short: str,
    home_name: str = "",
    away_name: str = "",
) -> tuple[tuple[int, int, int, int], bool] | None:
    """
    Auto-locate the TV scorebug pill ROI (x1, y1, x2, y2) and whether home is on the left.
    Probes up to 5 frames in top-left and top-right regions and matches either 3-letter
    abbreviations (CHE/BUR) or full/partial club names (BAYERN/LEVERKUSEN).
    """
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    if h <= 0 or w <= 0:
        return None

    h_tokens = _team_match_tokens(home_short, home_name)
    a_tokens = _team_match_tokens(away_short, away_name)
    if not h_tokens or not a_tokens:
        return None

    corners = [
        (0, 0, int(w * 0.62), int(h * 0.16)),          # top-left / wide Bundesliga bar
        (int(w * 0.38), 0, w, int(h * 0.16)),          # top-right
    ]
    probe_fracs = (0.10, 0.25, 0.45, 0.65, 0.80)

    def _matches_any(text: str, tokens: list[str]) -> bool:
        up = text.upper()
        return any(tok in up for tok in tokens)

    for frac in probe_fracs:
        fidx = min(total_frames - 1, max(0, int(total_frames * frac)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        for cx1, cy1, cx2, cy2 in corners:
            crop = frame[cy1:cy2, cx1:cx2]
            try:
                boxes = reader.readtext(crop)
            except Exception:
                continue

            # Case 1: Compact broadcast scorebugs (e.g. Sky Sports "MC 0-2 LIV") where
            # EasyOCR merges both team tokens and the score into a single text box.
            combined_hit = next(
                (
                    (b, t) for b, t, c in boxes
                    if c >= 0.35 and _matches_any(t, h_tokens) and _matches_any(t, a_tokens)
                ),
                None,
            )
            if combined_hit is not None:
                cb, ct = combined_hit
                up_ct = ct.upper()
                h_pos = min((up_ct.find(tok) for tok in h_tokens if tok in up_ct), default=0)
                a_pos = min((up_ct.find(tok) for tok in a_tokens if tok in up_ct), default=len(up_ct))
                home_on_left = h_pos < a_pos
                x1 = int(min(p[0] for p in cb)) - 2
                y1 = int(min(p[1] for p in cb)) - 2
                x2 = int(max(p[0] for p in cb)) + 2
                y2 = int(max(p[1] for p in cb)) + 2
                roi = (cx1 + max(0, x1), cy1 + max(0, y1), cx1 + x2, cy1 + y2)
                if _read_score_pill(reader, frame, roi) is not None:
                    logger.info(
                        "Auto-located compact broadcast scorebug ROI=%s (home_on_left=%s) at frame=%d",
                        roi, home_on_left, fidx,
                    )
                    return roi, home_on_left

            # Case 2: Separate left/right team boxes flanking the score pill.
            h_box = next((b for b, t, c in boxes if c >= 0.35 and _matches_any(t, h_tokens)), None)
            a_box = next((b for b, t, c in boxes if c >= 0.35 and _matches_any(t, a_tokens) and b is not h_box), None)
            if h_box is None or a_box is None:
                continue

            h_cx = float(np.mean([p[0] for p in h_box]))
            a_cx = float(np.mean([p[0] for p in a_box]))
            home_on_left = h_cx < a_cx
            left_box, right_box = (h_box, a_box) if home_on_left else (a_box, h_box)

            lx_max = int(max(p[0] for p in left_box))
            rx_min = int(min(p[0] for p in right_box))
            if rx_min - lx_max < 12:
                # Score might be directly below or adjacent; expand slightly
                lx_max = int(min(p[0] for p in left_box))
                rx_min = int(max(p[0] for p in right_box))

            y1 = int(min(min(p[1] for p in left_box), min(p[1] for p in right_box))) - 2
            y2 = int(max(max(p[1] for p in left_box), max(p[1] for p in right_box))) + 2
            roi = (cx1 + lx_max + 2, cy1 + y1, cx1 + rx_min - 2, cy1 + y2)

            if _read_score_pill(reader, frame, roi) is not None:
                logger.info(
                    "Auto-located broadcast scorebug ROI=%s (home_on_left=%s) at frame=%d",
                    roi, home_on_left, fidx,
                )
                return roi, home_on_left

    return None


def detect_scoreboard_goal_deltas(
    video_path: str,
    home_short: str,
    away_short: str,
    fps: float = 25.0,
    coarse_step_sec: float = 90.0,
    home_name: str = "",
    away_name: str = "",
) -> tuple[bool, list[dict[str, Any]]]:
    """
    Detects confirmed goal events from broadcast scorebug changes.

    Returns:
      (scoreboard_found: bool, deltas: list[dict])
      Each delta: {
          "side": "team_a" | "team_b",
          "update_frame": int,
          "minute": int,
          "score_before": (home, away),
          "score_after": (home, away),
      }
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return False, []

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS) or fps
        if total_frames <= 0:
            return False, []

        reader = _get_easyocr_reader()
        located = _locate_scorebug_roi(
            cap, reader, total_frames, home_short, away_short,
            home_name=home_name, away_name=away_name,
        )
        if located is None:
            return False, []

        roi, home_on_left = located
        step_frames = max(1, int(round(coarse_step_sec * actual_fps)))

        def read_home_away(fidx: int) -> tuple[int, int] | None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total_frames - 1, max(0, fidx)))
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            raw = _read_score_pill(reader, frame, roi)
            if raw is None:
                return None
            return raw if home_on_left else (raw[1], raw[0])

        # Coarse sweep every 30s
        samples: list[tuple[int, tuple[int, int]]] = []
        for fidx in range(0, total_frames, step_frames):
            sc = read_home_away(fidx)
            if sc is not None:
                samples.append((fidx, sc))

        if len(samples) < 3:
            return False, []

        # Walk samples with persistence confirmation (>= 2 consecutive matching samples)
        confirmed_score = samples[0][1]
        deltas: list[dict[str, Any]] = []
        i = 1
        while i < len(samples):
            fidx, sc = samples[i]
            dh = sc[0] - confirmed_score[0]
            da = sc[1] - confirmed_score[1]
            # Valid single-goal increment: exactly one side increased by +1
            if (dh == 1 and da == 0) or (dh == 0 and da == 1):
                # Require persistence on the next valid sample (filters OCR glitches & VAR reversals)
                next_confirm = (i + 1 < len(samples) and samples[i + 1][1] == sc) or (i == len(samples) - 1)
                if next_confirm:
                    # Binary search between previous confirmed frame and fidx to pinpoint exact flip second
                    lo = samples[i - 1][0]
                    hi = fidx
                    for _ in range(5):
                        if (hi - lo) <= int(actual_fps * 2):
                            break
                        mid = (lo + hi) // 2
                        mid_sc = read_home_away(mid)
                        if mid_sc == sc:
                            hi = mid
                        elif mid_sc == confirmed_score:
                            lo = mid
                        else:
                            lo = mid

                    side = "team_a" if dh == 1 else "team_b"
                    deltas.append({
                        "side": side,
                        "update_frame": hi,
                        "minute": max(1, round((hi / actual_fps) / 60.0)),
                        "score_before": confirmed_score,
                        "score_after": sc,
                    })
                    confirmed_score = sc
            i += 1

        return True, deltas
    except Exception as exc:
        logger.warning("Scoreboard goal delta detection failed (%s); falling back", exc)
        return False, []
    finally:
        cap.release()


def extract_audio_roar_peaks(
    video_path: str,
    fps: float = 25.0,
    z_threshold: float = 1.9,
) -> list[int]:
    """
    Extracts 1-second RMS audio energy via FFmpeg (< 2s for 45 min) and returns
    frame indices of crowd-roar energy spikes (z-score >= z_threshold).
    """
    try:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", video_path, "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
        if proc.returncode != 0 or not proc.stdout:
            return []
        pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
        n_secs = len(pcm) // 8000
        if n_secs < 10:
            return []
        rms = np.sqrt(np.mean(pcm[: n_secs * 8000].reshape(n_secs, 8000) ** 2, axis=1))
        mean_r = float(np.mean(rms))
        std_r = float(np.std(rms))
        if std_r < 1e-3:
            return []
        z = (rms - mean_r) / std_r
        return [int(sec * fps) for sec in range(n_secs) if z[sec] >= z_threshold]
    except Exception:
        return []


def has_kickoff_reset(
    after_frame: int,
    ball_trajectory: list,
    identities: list,
    window_frames: int = 500,
) -> bool:
    """
    Verifies whether play resumes with a center-circle kickoff reset within
    [after_frame, after_frame + window_frames]:
      - Ball appears near center spot (|x| <= 7.0m, |y| <= 7.0m)
      - Both teams' median x coordinates lie on opposite halves (med_a * med_b < 0).
    """
    from ai_engine.utils.types import Team

    center_frames = [
        p.frame_idx for p in ball_trajectory
        if after_frame <= p.frame_idx <= (after_frame + window_frames)
        and p.x_m is not None and p.y_m is not None
        and abs(p.x_m) <= 7.0 and abs(p.y_m) <= 7.0
    ]
    if not center_frames:
        return False

    sample_frames = set(center_frames[:: max(1, len(center_frames) // 10)])
    xs_a, xs_b = [], []
    for ident in identities:
        if ident.team not in (Team.TEAM_A, Team.TEAM_B):
            continue
        for f in sample_frames:
            pt = ident.trajectory.get(f)
            if pt and pt.x_m is not None:
                if ident.team == Team.TEAM_A:
                    xs_a.append(pt.x_m)
                else:
                    xs_b.append(pt.x_m)

    if len(xs_a) >= 3 and len(xs_b) >= 3:
        med_a = float(np.median(xs_a))
        med_b = float(np.median(xs_b))
        return (med_a * med_b) < 0 and abs(med_a - med_b) >= 8.0
    return False


def verify_goals_hybrid(
    video_path: str,
    home_short: str,
    away_short: str,
    recorded_shots: list[dict[str, Any]],
    ball_trajectory: list,
    identities: list,
    celebration_blocks: list[tuple[int, int]],
    fps: float = 25.0,
    home_name: str = "",
    away_name: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Hybrid Multi-Modal Goal Verification:
      - Mode A (Broadcast Scorebug found): Scoreboard OCR deltas are authoritative
        for goal count & scoring side. Each delta links backward (0-75s) to the
        best matching shot by that team (boosted by audio roar peaks) or creates a
        verified goal entry at the audio peak if the shot was occluded.
      - Mode B (No Scoreboard — Amateur/Raw footage): Keeps a shot's is_goal=True
        only when confirmed by (a) center-circle kickoff reset after the celebration
        block OR (b) sustained audio crowd-roar spike right after the shot.

    Mutates recorded_shots in place and returns (recorded_shots, summary_info).
    """
    roar_frames = extract_audio_roar_peaks(video_path, fps=fps)
    scoreboard_found, deltas = detect_scoreboard_goal_deltas(
        video_path, home_short=home_short, away_short=away_short, fps=fps,
        home_name=home_name, away_name=away_name,
    )

    if scoreboard_found:
        # Reset heuristic is_goal flags — scoreboard delta is authoritative on TV broadcasts
        for s in recorded_shots:
            if s.get("is_goal"):
                s["is_goal"] = False
                s["outcome"] = "On Target" if s.get("is_on_target") else "Off Target"

        used_shot_indices = set()
        for delta in deltas:
            side = delta["side"]
            upd_f = delta["update_frame"]
            # Goals typically happen 10-75s before the TV scorebug increments
            lookback_start = max(0, upd_f - int(75 * fps))

            # Find nearest audio crowd-roar peak in the lookback window
            window_roars = [rf for rf in roar_frames if lookback_start <= rf <= upd_f]
            roar_anchor = window_roars[0] if window_roars else max(0, upd_f - int(25 * fps))

            candidates = [
                (idx, s) for idx, s in enumerate(recorded_shots)
                if idx not in used_shot_indices
                and s.get("team") == side
                and lookback_start <= int(s.get("frame_idx", 0)) <= upd_f
            ]
            if candidates:
                best_idx, best_shot = min(
                    candidates,
                    key=lambda item: abs(int(item[1].get("frame_idx", 0)) - roar_anchor),
                )
                best_shot["is_goal"] = True
                best_shot["is_on_target"] = True
                best_shot["outcome"] = "Goal"
                used_shot_indices.add(best_idx)
            else:
                # Shot was occluded or occurred during a cut; record verified scoreboard goal
                goal_frame = roar_anchor
                goal_min = max(1, round((goal_frame / fps) / 60.0))
                recorded_shots.append({
                    "frame_idx": goal_frame,
                    "minute": goal_min,
                    "track_id": None,
                    "team": side,
                    "pitch_x": -40.0 if side == "team_a" else 40.0,
                    "pitch_y": 0.0,
                    "target_goal_x": -52.5 if side == "team_a" else 52.5,
                    "target_goal_y": 0.0,
                    "distance_m": 12.5,
                    "speed_mps": 18.0,
                    "alignment": 0.95,
                    "xg": 0.30,
                    "is_on_target": True,
                    "is_goal": True,
                    "outcome": "Goal",
                })

        recorded_shots.sort(key=lambda s: int(s.get("frame_idx", 0)))
        return recorded_shots, {
            "mode": "scoreboard_ocr+audio",
            "scoreboard_deltas": len(deltas),
            "audio_roar_peaks": len(roar_frames),
            "verified_goals": sum(1 for s in recorded_shots if s.get("is_goal")),
        }

    # --- Mode B: No TV scorebug found (amateur/raw footage) ---
    # Require kickoff reset OR audio crowd-roar confirmation on heuristic goals
    for s in recorded_shots:
        if not s.get("is_goal"):
            continue
        sf = int(s.get("frame_idx", 0))
        has_roar = any(sf <= rf <= sf + int(12 * fps) for rf in roar_frames)
        matching_block = next(
            (blk for blk in celebration_blocks if 0 <= (blk[0] - sf) <= 400 and (blk[1] - blk[0]) >= 500),
            None,
        )
        has_kickoff = (
            has_kickoff_reset(matching_block[1], ball_trajectory, identities)
            if matching_block is not None
            else False
        )
        if not (has_roar or has_kickoff):
            s["is_goal"] = False
            s["outcome"] = "On Target" if s.get("is_on_target") else "Off Target"

    return recorded_shots, {
        "mode": "kickoff_reset+audio_fallback",
        "scoreboard_deltas": 0,
        "audio_roar_peaks": len(roar_frames),
        "verified_goals": sum(1 for s in recorded_shots if s.get("is_goal")),
    }
