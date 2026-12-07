"""
Stage 6: Rule-Based Event Detection.

Operates only on frames with valid pitch coordinates — i.e. frames inside
MAIN_WIDE shot segments where Stage 5's homography succeeded. Events
during close-ups/replays are skipped here; if you want continuity across
those gaps later, that's a future enhancement (e.g. carrying possession
state across a cut using the last known state), not part of this stub.
"""

from collections import Counter, defaultdict, deque

from ai_engine.config import EventDetectionConfig
from ai_engine.utils.types import BallTrajectoryPoint, Event, MasterIdentity, ObjectClass, Team


def detect_possession(
    ball_trajectory: list[BallTrajectoryPoint],
    identities: list[MasterIdentity],
    config: EventDetectionConfig,
) -> list[Event]:
    """
    For each frame with a valid ball position, finds the closest player
    within config.possession_radius_m. A possession event confirms when
    one player is the majority closest-within-radius player across a
    rolling time window — NOT strict consecutive-frame matching.

    WHY MAJORITY VOTE, NOT STRICT CONSECUTIVE MATCHING (found via testing
    on real footage): a naive "same closest player for N consecutive
    frames, reset on any change" approach fails on real contested-ball
    situations. Tested on a real 50/50 challenge in match footage: two
    players' distances to the ball flickered back and forth (0.9m-3.7m)
    as they both contested it — the closest player legitimately
    alternated between them frame to frame. Strict consecutive matching
    never confirmed possession at all, resetting its counter on every
    flicker. Majority vote across a rolling window tolerates this kind
    of brief flicker while still correctly NOT firing during genuinely
    unresolved scrappy passages (validated: an earlier contested moment
    in the same clip, where the closest player changed between 4
    different tracklets with no clear majority, correctly produced no
    event).

    WHY A TIME-BASED WINDOW, NOT A SAMPLE-COUNT WINDOW: ball_trajectory
    may be sampled at a different rate than the player tracking data
    (e.g. Stage 4's ball extraction at a lower target_fps than Stage 2's
    tracker) — using config.possession_min_frames as a raw sample count
    silently changes the real time window depending on ball_trajectory's
    sample rate. This function converts to a sample count internally
    using fps, so behavior stays consistent regardless of how densely
    ball_trajectory happens to be sampled.
    """
    RADIUS = config.possession_radius_m
    MIN_WINDOW_SEC = config.possession_min_frames / 25.0  # config value assumed relative to 25fps baseline
    ball_fps_estimate = _estimate_sample_rate(ball_trajectory)
    window_size = max(2, round(MIN_WINDOW_SEC * ball_fps_estimate))

    identity_by_id = {i.master_id: i for i in identities}
    recent: deque = deque(maxlen=window_size)
    events: list[Event] = []
    current_holder: int | None = None

    valid_points = [p for p in ball_trajectory if p.x_m is not None]
    for point in valid_points:
        closest_id, closest_dist = None, float("inf")
        for identity in identities:
            if identity.team in (Team.REFEREE, Team.UNKNOWN):
                continue
            pos = identity.trajectory.get(point.frame_idx)
            if pos is None:
                continue
            dist = ((pos.x_m - point.x_m) ** 2 + (pos.y_m - point.y_m) ** 2) ** 0.5
            if dist < closest_dist:
                closest_dist = dist
                closest_id = identity.master_id

        within_radius = closest_id if closest_dist <= RADIUS else None
        recent.append(within_radius)

        if len(recent) == window_size:
            candidates = [c for c in recent if c is not None]
            if candidates:
                winner, count = Counter(candidates).most_common(1)[0]
                if count >= window_size * 0.6 and winner != current_holder:
                    current_holder = winner
                    events.append(
                        Event(
                            event_type="possession_change",
                            frame_idx=point.frame_idx,
                            player_master_id=winner,
                        )
                    )

    return events


def _estimate_sample_rate(trajectory: list[BallTrajectoryPoint]) -> float:
    """Estimates the effective sample rate of a trajectory from its frame
    index spacing, so time-based windows stay correct regardless of the
    trajectory's actual sampling density."""
    frame_indices = sorted(p.frame_idx for p in trajectory if p.x_m is not None)
    if len(frame_indices) < 2:
        return 25.0  # fallback assumption
    diffs = [b - a for a, b in zip(frame_indices, frame_indices[1:])]
    avg_step = sum(diffs) / len(diffs)
    return 25.0 / avg_step if avg_step > 0 else 25.0


def detect_passes(
    possession_events: list[Event],
    identities: list[MasterIdentity],
) -> list[Event]:
    """
    A pass = consecutive possession changes where the ball moves from one
    player to a DIFFERENT player on the SAME team. A possession change to
    a player on the OPPOSING team is a turnover/interception, not a pass
    — this function only emits "pass" events, turnovers are silently
    skipped (not tracked as a separate event type yet; add one if you
    need it later, the distinction is already computed here).

    DELIBERATELY SIMPLE v1: uses possession_change events as the anchor
    (already validated — see detect_possession's real-footage testing),
    rather than also gating on ball speed/vector change as the original
    Stage 6 roadmap suggested. Reasoning: possession detection is already
    a solid, tested signal; adding a speed-based secondary check adds
    real complexity (what threshold? validated against what data?) without
    a demonstrated need yet. Revisit if this v1 produces obviously wrong
    results in practice (e.g. counting a loose-ball scramble as a pass).
    """
    team_by_id = {i.master_id: i.team for i in identities}
    identity_by_id = {i.master_id: i for i in identities}
    events: list[Event] = []

    for prev_event, next_event in zip(possession_events, possession_events[1:]):
        passer_team = team_by_id.get(prev_event.player_master_id)
        receiver_team = team_by_id.get(next_event.player_master_id)
        if passer_team is None or receiver_team is None or passer_team == Team.REFEREE or receiver_team == Team.REFEREE:
            continue
        if passer_team != receiver_team:
            continue  # turnover, not a pass
        if prev_event.player_master_id == next_event.player_master_id:
            continue

        p1 = identity_by_id.get(prev_event.player_master_id)
        p2 = identity_by_id.get(next_event.player_master_id)
        if p1 and (getattr(p1, "cls", None) in (ObjectClass.REFEREE, ObjectClass.BALL) or p1.team == Team.REFEREE):
            continue
        if p2 and (getattr(p2, "cls", None) in (ObjectClass.REFEREE, ObjectClass.BALL) or p2.team == Team.REFEREE):
            continue
        pos1 = p1.trajectory.get(prev_event.frame_idx) if p1 else None
        pos2 = p2.trajectory.get(next_event.frame_idx) if p2 else None
        dist = 0.0
        if pos1 and pos2:
            dist = round(((pos2.x_m - pos1.x_m) ** 2 + (pos2.y_m - pos1.y_m) ** 2) ** 0.5, 1)
        else:
            d1 = getattr(p1, "pixel_detections", {}).get(prev_event.frame_idx) if p1 else None
            d2 = getattr(p2, "pixel_detections", {}).get(next_event.frame_idx) if p2 else None
            if d1 and d2:
                scale_m = 1.8 / max(10.0, ((d1.y2 - d1.y1) + (d2.y2 - d2.y1)) / 2.0)
                dist_px = ((d2.center[0] - d1.center[0]) ** 2 + (d2.center[1] - d1.center[1]) ** 2) ** 0.5
                dist = round(dist_px * scale_m, 1)

        dt_frames = next_event.frame_idx - prev_event.frame_idx
        dt_sec = max(0.04, dt_frames / 25.0)
        speed = round(dist / dt_sec, 1)

        # Kinematic filters: pass must cover at least 8.1m, take >= 5 frames, and speed <= 32.0 m/s
        if dist < 8.1 or dt_frames < 5 or speed > 32.0:
            continue

        events.append(
            Event(
                event_type="pass",
                frame_idx=next_event.frame_idx,
                player_master_id=prev_event.player_master_id,
                target_master_id=next_event.player_master_id,
                metadata={
                    "start_frame": prev_event.frame_idx,
                    "distance_m": dist,
                    "speed_mps": speed,
                    "start_x": round(pos1.x_m, 2) if pos1 else 0.0,
                    "start_y": round(pos1.y_m, 2) if pos1 else 0.0,
                    "end_x": round(pos2.x_m, 2) if pos2 else 0.0,
                    "end_y": round(pos2.y_m, 2) if pos2 else 0.0,
                    "is_completed": True,
                },
            )
        )

    return events


def compute_continuous_possession(
    ball_trajectory: list[BallTrajectoryPoint],
    identities: list[MasterIdentity],
    fps: float = 25.0,
    control_radius_m: float = 3.0,
) -> dict:
    """
    Computes frame-by-frame ball possession across all frames using hybrid 2D/3D tracking:
    - Finds the closest player to the ball at each frame using metric pitch distance
      when available, falling back to normalized player bounding-box proximity.
    - If distance <= control_radius_m, attributes possession to that player's team.
    - If distance > control_radius_m (ball in flight or uncontested), attributes to the
      most recent controlling team for up to 1.5 seconds (38 frames).
    - Returns:
      - 'percentages': {Team.TEAM_A: float, Team.TEAM_B: float}
      - 'frame_counts': {Team.TEAM_A: int, Team.TEAM_B: int}
      - 'possession_events': list[Event] (discrete possession_change events)
    """
    from ai_engine.utils.types import Team

    identity_by_id = {i.master_id: i for i in identities}
    team_by_id = {i.master_id: i.team for i in identities}

    valid_points = [
        p for p in ball_trajectory
        if p.x_m is not None or getattr(p, "x_px", None) is not None
    ]
    if not valid_points:
        return {
            "percentages": {Team.TEAM_A: 50.0, Team.TEAM_B: 50.0},
            "frame_counts": {Team.TEAM_A: 0, Team.TEAM_B: 0},
            "possession_events": [],
        }

    frame_counts = {Team.TEAM_A: 0, Team.TEAM_B: 0}
    possession_events = []

    current_holder_id = None
    current_team = None
    frames_since_control = 0
    max_carry_frames = int(1.5 * fps)

    # Debounce discrete possession change events AND team switches with a rolling window
    # Prevents 1-frame defender flicker during passes or contested tackles
    window_size = 5
    recent_closest: deque = deque(maxlen=window_size)
    recent_teams: deque = deque(maxlen=window_size)
    event_holder_id = None

    # Pre-index players by frame_idx: frame_idx -> [(identity, pos, det)]
    # Drastically reduces inner loop from N_points * N_identities (80M) to N_points * 22
    identities_by_frame = defaultdict(list)
    for identity in identities:
        if getattr(identity, "cls", None) in (ObjectClass.REFEREE, ObjectClass.BALL) or identity.team == Team.REFEREE:
            continue
        for f, pos in identity.trajectory.items():
            identities_by_frame[f].append((identity, pos, None))
        for f, det in getattr(identity, "pixel_detections", {}).items():
            if f not in identity.trajectory:
                identities_by_frame[f].append((identity, None, det))

    for point in valid_points:
        # Do not let Kalman-interpolated ball frames flip possession to a nearby defender;
        # carry existing team control cleanly across brief interpolated gaps.
        if getattr(point, "interpolated", False):
            frames_since_control += 1
            if frames_since_control > max_carry_frames:
                current_team = None
            if current_team in frame_counts:
                frame_counts[current_team] += 1
            continue

        closest_id, closest_dist = None, float("inf")
        has_pitch = (point.x_m is not None)
        bx, by = (point.x_m, point.y_m) if has_pitch else (point.x_px, point.y_px)

        cands = identities_by_frame.get(point.frame_idx, [])
        for identity, pos, det in cands:
            if has_pitch and pos is not None:
                d = ((pos.x_m - bx) ** 2 + (pos.y_m - by) ** 2) ** 0.5
                if d < closest_dist:
                    closest_dist = d
                    closest_id = identity.master_id
            elif det is not None and getattr(point, "x_px", None) is not None:
                feet_x, feet_y = (det.x1 + det.x2) / 2.0, det.y2
                h_box = max(10.0, det.y2 - det.y1)
                d_px = ((point.x_px - feet_x) ** 2 + (point.y_px - feet_y) ** 2) ** 0.5
                d_norm = d_px / h_box
                d_equiv = d_norm * 2.0
                if d_norm <= 1.05 and d_equiv < closest_dist:
                    closest_dist = d_equiv
                    closest_id = identity.master_id

        if closest_id is not None and closest_dist <= control_radius_m:
            p_team = team_by_id.get(closest_id)
            if p_team in frame_counts:
                frames_since_control = 0
                recent_teams.append(p_team)
                if current_team is None:
                    current_team = p_team
                else:
                    # Switch team only when the new team holds majority in rolling window
                    top_team, top_cnt = Counter(recent_teams).most_common(1)[0]
                    if top_cnt >= 3:
                        current_team = top_team
            recent_closest.append(closest_id)
        else:
            frames_since_control += 1
            if frames_since_control > max_carry_frames:
                current_team = None
                recent_teams.clear()
            recent_closest.append(None)

        if current_team in frame_counts:
            frame_counts[current_team] += 1

        if len(recent_closest) == window_size:
            candidates = [c for c in recent_closest if c is not None]
            if candidates:
                winner, count = Counter(candidates).most_common(1)[0]
                if count >= 3 and winner != event_holder_id:
                    event_holder_id = winner
                    w_team = team_by_id.get(winner)
                    if w_team in frame_counts:
                        possession_events.append(
                            Event(
                                event_type="possession_change",
                                frame_idx=point.frame_idx,
                                player_master_id=winner,
                                metadata={
                                    "team": w_team.value if hasattr(w_team, "value") else str(w_team),
                                    "dist_m": round(closest_dist, 2),
                                },
                            )
                        )

    total_frames = sum(frame_counts.values())
    if total_frames > 0:
        pct_a = round(100.0 * frame_counts[Team.TEAM_A] / total_frames, 1)
        pct_b = round(100.0 - pct_a, 1)
    else:
        pct_a, pct_b = 50.0, 50.0

    return {
        "percentages": {Team.TEAM_A: pct_a, Team.TEAM_B: pct_b},
        "frame_counts": frame_counts,
        "possession_events": possession_events,
    }


def detect_passes_with_metadata(
    possession_events: list[Event],
    identities: list[MasterIdentity],
    ball_trajectory: list[BallTrajectoryPoint] | None = None,
    fps: float = 25.0,
) -> list[dict]:
    """
    Extracts pass events with complete metadata:
    - start and arrival frame indices
    - passer track_id and receiver track_id
    - passer team and receiver team
    - start pitch coordinates and end pitch coordinates
    - pass distance in meters
    - is_completed (True if teammate received, False if intercepted/turnover)
    """
    identity_by_id = {i.master_id: i for i in identities}
    team_by_id = {i.master_id: i.team for i in identities}

    passes = []
    for prev_ev, next_ev in zip(possession_events, possession_events[1:]):
        p1_id = prev_ev.player_master_id
        p2_id = next_ev.player_master_id
        if p1_id == p2_id:
            continue

        t1 = team_by_id.get(p1_id)
        t2 = team_by_id.get(p2_id)
        if t1 is None or t2 is None or t1 == Team.REFEREE or t2 == Team.REFEREE:
            continue

        p1_ident = identity_by_id.get(p1_id)
        p2_ident = identity_by_id.get(p2_id)
        if p1_ident and (getattr(p1_ident, "cls", None) in (ObjectClass.REFEREE, ObjectClass.BALL) or p1_ident.team == Team.REFEREE):
            continue
        if p2_ident and (getattr(p2_ident, "cls", None) in (ObjectClass.REFEREE, ObjectClass.BALL) or p2_ident.team == Team.REFEREE):
            continue
        pos1 = p1_ident.trajectory.get(prev_ev.frame_idx) if p1_ident else None
        pos2 = p2_ident.trajectory.get(next_ev.frame_idx) if p2_ident else None

        sx = round(pos1.x_m, 2) if pos1 else 0.0
        sy = round(pos1.y_m, 2) if pos1 else 0.0
        ex = round(pos2.x_m, 2) if pos2 else 0.0
        ey = round(pos2.y_m, 2) if pos2 else 0.0

        if pos1 and pos2:
            dist = round(((ex - sx) ** 2 + (ey - sy) ** 2) ** 0.5, 1)
        else:
            d1 = getattr(p1_ident, "pixel_detections", {}).get(prev_ev.frame_idx) if p1_ident else None
            d2 = getattr(p2_ident, "pixel_detections", {}).get(next_ev.frame_idx) if p2_ident else None
            if d1 and d2:
                scale_m = 1.8 / max(10.0, ((d1.y2 - d1.y1) + (d2.y2 - d2.y1)) / 2.0)
                dist_px = ((d2.center[0] - d1.center[0]) ** 2 + (d2.center[1] - d1.center[1]) ** 2) ** 0.5
                dist = round(dist_px * scale_m, 1)
            else:
                dist = 0.0

        dt_frames = next_ev.frame_idx - prev_ev.frame_idx
        dt_sec = max(0.04, dt_frames / fps)
        speed = round(dist / dt_sec, 1)

        is_completed = (t1 == t2)
        video_minute = max(1, round((prev_ev.frame_idx / fps) / 60.0))

        if is_completed:
            # Completed pass between teammates: covers >= 8.1m, >= 5 frames, speed <= 32.0 m/s
            if dist < 8.1 or dt_frames < 5 or speed > 32.0:
                continue
        else:
            # Intercepted pass attempt: ball actively played in flight across distance
            if dist < 12.0 or dt_frames < 20 or speed > 32.0:
                continue

        passes.append({
            "frame_idx": next_ev.frame_idx,
            "start_frame": prev_ev.frame_idx,
            "minute": video_minute,
            "passer_track_id": p1_id,
            "receiver_track_id": p2_id,
            "passer_team": t1.value if hasattr(t1, "value") else str(t1),
            "receiver_team": t2.value if hasattr(t2, "value") else str(t2),
            "start_x": sx,
            "start_y": sy,
            "end_x": ex,
            "end_y": ey,
            "distance_m": dist,
            "speed_mps": speed,
            "is_completed": is_completed,
        })

    return passes


def detect_corner_kicks(
    ball_trajectory: list[BallTrajectoryPoint],
    identities: list[MasterIdentity],
    fps: float = 25.0,
) -> list[dict]:
    """
    Detects genuine corner kicks:
    - Ball originates strictly near a corner arc (|x| >= 48.5m, |y| >= 29.5m).
    - Requires a set-piece pause / low-speed setup (< 4.5 m/s) right before
      delivery so open-play wing dribbles/crosses aren't miscounted as corners.
    - Ball must then travel >= 10.0m into the penalty box (|x| >= 33.0, |y| <= 20.5).
    - Cooldown of 15s (375 frames) prevents double-counting a single corner sequence.
    - Credits the attacking team for that goal using infer_team_defending_goals.
    """
    valid_points = [p for p in ball_trajectory if p.x_m is not None and p.y_m is not None]
    corners = []
    cooldown_frames = int(round(15.0 * fps))
    last_corner_frame = -cooldown_frames

    team_defending_goal = infer_team_defending_goals(identities, ball_trajectory=valid_points) if identities else {}

    for idx, cur in enumerate(valid_points):
        if (cur.frame_idx - last_corner_frame) < cooldown_frames:
            continue

        if abs(cur.x_m) >= 48.5 and abs(cur.y_m) >= 29.5:
            # Verify set-piece dwell / low-speed setup before the kick
            prev_pts = [
                p for p in valid_points[max(0, idx - 12):idx]
                if 0 < (cur.frame_idx - p.frame_idx) <= 15
            ]
            is_dead_ball = True
            if prev_pts:
                prev = prev_pts[-1]
                dt = max(1, cur.frame_idx - prev.frame_idx) / fps
                pre_speed = (((cur.x_m - prev.x_m) ** 2 + (cur.y_m - prev.y_m) ** 2) ** 0.5) / dt
                if pre_speed > 4.5:
                    is_dead_ball = False
            if not is_dead_ball:
                continue

            # Check if ball is delivered clearly into the penalty box (>= 10m travel)
            enters_box = any(
                8 <= (nxt.frame_idx - cur.frame_idx) <= 75
                and abs(nxt.x_m) >= 33.0
                and abs(nxt.y_m) <= 20.5
                and (((nxt.x_m - cur.x_m) ** 2 + (nxt.y_m - cur.y_m) ** 2) ** 0.5) >= 10.0
                for nxt in valid_points[idx + 1:idx + 60]
            )
            if enters_box:
                target_goal = (52.5, 0.0) if cur.x_m > 0 else (-52.5, 0.0)
                attacking_teams = [t for t, def_g in team_defending_goal.items() if def_g != target_goal]
                inferred_team = attacking_teams[0].value if attacking_teams else None

                closest_id, closest_team = None, inferred_team
                best_d = float("inf")
                for ident in identities:
                    if ident.team in (Team.REFEREE, Team.UNKNOWN):
                        continue
                    pos = ident.trajectory.get(cur.frame_idx)
                    if pos:
                        d = ((pos.x_m - cur.x_m) ** 2 + (pos.y_m - cur.y_m) ** 2) ** 0.5
                        if d <= 5.0 and d < best_d:
                            best_d = d
                            closest_id = ident.master_id
                            if closest_team is None:
                                closest_team = ident.team.value if hasattr(ident.team, "value") else str(ident.team)

                corners.append({
                    "frame_idx": cur.frame_idx,
                    "minute": max(1, round((cur.frame_idx / fps) / 60.0)),
                    "team": closest_team or ("team_a" if cur.x_m > 0 else "team_b"),
                    "track_id": closest_id,
                    "pitch_x": round(cur.x_m, 2),
                    "pitch_y": round(cur.y_m, 2),
                })
                last_corner_frame = cur.frame_idx

    return corners


def infer_team_defending_goals(
    identities: list[MasterIdentity],
    cls_by_track: dict[int, "ObjectClass"] | None = None,
    ball_trajectory: list["BallTrajectoryPoint"] | None = None,
) -> dict["Team", tuple[float, float]]:
    """
    Infers which goal each team is defending ((52.5, 0.0) or (-52.5, 0.0)).
    Uses a principled hierarchy of football domain signals:
    1. Goalkeeper Spatial Anchors (Ground truth: goalkeepers are stationed at the defending goal).
    2. Team spatial medians when teams occupy opposite pitch halves (median_A * median_B < 0).
    3. Aggregated consensus of high-velocity shots towards goal across the match.
    4. Defensive line depth (offside principle: defending team's deepest players are closer to defending goal).
    5. Team spatial medians fallback.
    """
    from ai_engine.utils.types import ObjectClass, Team

    team_defending_goal: dict[Team, tuple[float, float]] = {}
    if not identities:
        return team_defending_goal

    team_xs: dict[Team, list[float]] = {Team.TEAM_A: [], Team.TEAM_B: []}
    gk_xs: dict[Team, list[float]] = {Team.TEAM_A: [], Team.TEAM_B: []}

    for ident in identities:
        if ident.team not in team_xs:
            continue
        ident_cls = getattr(ident, "cls", None)
        if ident_cls in (ObjectClass.BALL, ObjectClass.REFEREE):
            continue
        if cls_by_track:
            c = cls_by_track.get(ident.master_id)
            if c in (ObjectClass.BALL, ObjectClass.REFEREE) or getattr(c, "value", "") in ("ball", "referee"):
                continue

        xs = [pt.x_m for pt in ident.trajectory.values() if pt.x_m is not None and abs(pt.x_m) <= 52.5]
        team_xs[ident.team].extend(xs)
        is_gk = (
            ident_cls == ObjectClass.GOALKEEPER
            or getattr(ident, "cls_name", None) == "goalkeeper"
            or (cls_by_track and (
                cls_by_track.get(ident.master_id) == ObjectClass.GOALKEEPER
                or getattr(cls_by_track.get(ident.master_id), "value", "") == "goalkeeper"
            ))
        )
        if is_gk:
            gk_xs[ident.team].extend(xs)

    # 1. Goalkeeper Signal (Strongest ground truth in football)
    # A true goalkeeper defending goal (+52.5, 0.0) is stationed deep in the penalty area (x >= 30.0m).
    # A true goalkeeper defending goal (-52.5, 0.0) is stationed deep in the penalty area (x <= -30.0m).
    gk_pos_team: Team | None = None
    gk_neg_team: Team | None = None
    for team in (Team.TEAM_A, Team.TEAM_B):
        if len(gk_xs[team]) >= 10:
            med_gk = sorted(gk_xs[team])[len(gk_xs[team]) // 2]
            if med_gk >= 30.0:
                if gk_pos_team is None or med_gk > sorted(gk_xs[gk_pos_team])[len(gk_xs[gk_pos_team]) // 2]:
                    gk_pos_team = team
            elif med_gk <= -30.0:
                if gk_neg_team is None or med_gk < sorted(gk_xs[gk_neg_team])[len(gk_xs[gk_neg_team]) // 2]:
                    gk_neg_team = team

    if gk_pos_team and gk_neg_team and gk_pos_team != gk_neg_team:
        return {gk_pos_team: (52.5, 0.0), gk_neg_team: (-52.5, 0.0)}
    elif gk_pos_team and not gk_neg_team:
        opp = Team.TEAM_B if gk_pos_team == Team.TEAM_A else Team.TEAM_A
        return {gk_pos_team: (52.5, 0.0), opp: (-52.5, 0.0)}
    elif gk_neg_team and not gk_pos_team:
        opp = Team.TEAM_B if gk_neg_team == Team.TEAM_A else Team.TEAM_A
        return {gk_neg_team: (-52.5, 0.0), opp: (52.5, 0.0)}

    # 2. Team spatial medians (if clearly in opposite pitch halves)
    team_medians = {}
    for team in (Team.TEAM_A, Team.TEAM_B):
        if team_xs[team]:
            s = sorted(team_xs[team])
            team_medians[team] = s[len(s) // 2]

    if Team.TEAM_A in team_medians and Team.TEAM_B in team_medians:
        if team_medians[Team.TEAM_A] * team_medians[Team.TEAM_B] < 0:
            if team_medians[Team.TEAM_A] < team_medians[Team.TEAM_B]:
                return {Team.TEAM_A: (-52.5, 0.0), Team.TEAM_B: (52.5, 0.0)}
            else:
                return {Team.TEAM_A: (52.5, 0.0), Team.TEAM_B: (-52.5, 0.0)}

    # 3. Aggregated Candidate Shot Consensus across the match (not a 1-frame deflection!)
    if ball_trajectory:
        ball_pts = {p.frame_idx: p for p in ball_trajectory if p.x_m is not None and p.y_m is not None}
        sorted_frames = sorted(ball_pts.keys())
        shot_votes: dict[tuple[float, float], dict[Team, int]] = {
            (52.5, 0.0): {Team.TEAM_A: 0, Team.TEAM_B: 0},
            (-52.5, 0.0): {Team.TEAM_A: 0, Team.TEAM_B: 0},
        }
        for i in range(len(sorted_frames) - 3):
            f_cur = sorted_frames[i]
            f_next = sorted_frames[i + 2]
            if f_next - f_cur > 4:
                continue
            b_cur = ball_pts[f_cur]
            b_next = ball_pts[f_next]
            dx = (b_next.x_m - b_cur.x_m)
            dy = (b_next.y_m - b_cur.y_m)
            dt = (f_next - f_cur) / 25.0
            speed = (dx ** 2 + dy ** 2) ** 0.5 / max(dt, 1e-3)
            # High speed strike >= 12.0 m/s heading towards goal from attacking third (|x| >= 18m)
            if speed >= 12.0 and abs(b_cur.x_m) >= 18.0:
                target_g = (52.5, 0.0) if dx > 0 and b_cur.x_m > 0 else ((-52.5, 0.0) if dx < 0 and b_cur.x_m < 0 else None)
                if target_g is not None:
                    # Find kicker within 1.8m
                    kicker_team = None
                    min_dist = float("inf")
                    for ident in identities:
                        if ident.team not in (Team.TEAM_A, Team.TEAM_B):
                            continue
                        pos = ident.trajectory.get(f_cur)
                        if pos:
                            d = ((pos.x_m - b_cur.x_m) ** 2 + (pos.y_m - b_cur.y_m) ** 2) ** 0.5
                            if d < min_dist and d <= 1.8:
                                min_dist = d
                                kicker_team = ident.team
                    if kicker_team:
                        shot_votes[target_g][kicker_team] += 1

        # Check if shot votes give an unambiguous consensus
        votes_pos = shot_votes[(52.5, 0.0)]
        if votes_pos[Team.TEAM_B] > votes_pos[Team.TEAM_A] + 1:
            return {Team.TEAM_A: (52.5, 0.0), Team.TEAM_B: (-52.5, 0.0)}
        elif votes_pos[Team.TEAM_A] > votes_pos[Team.TEAM_B] + 1:
            return {Team.TEAM_B: (52.5, 0.0), Team.TEAM_A: (-52.5, 0.0)}

    # 4. Defensive Line Depth (Offside principle: defending team's deepest players are closer to defending goal)
    for team in (Team.TEAM_A, Team.TEAM_B):
        if len(team_xs[team]) < 50:
            break
    else:
        # If play is predominantly in the positive half
        all_xs = team_xs[Team.TEAM_A] + team_xs[Team.TEAM_B]
        overall_med = sorted(all_xs)[len(all_xs) // 2]
        if overall_med > 10.0:
            # Positive half: 90th percentile of defending team is deeper towards +52.5m
            p90_a = sorted(team_xs[Team.TEAM_A])[int(len(team_xs[Team.TEAM_A]) * 0.90)]
            p90_b = sorted(team_xs[Team.TEAM_B])[int(len(team_xs[Team.TEAM_B]) * 0.90)]
            if p90_a > p90_b + 2.0:
                return {Team.TEAM_A: (52.5, 0.0), Team.TEAM_B: (-52.5, 0.0)}
            elif p90_b > p90_a + 2.0:
                return {Team.TEAM_B: (52.5, 0.0), Team.TEAM_A: (-52.5, 0.0)}
        elif overall_med < -10.0:
            # Negative half: 10th percentile of defending team is deeper towards -52.5m
            p10_a = sorted(team_xs[Team.TEAM_A])[int(len(team_xs[Team.TEAM_A]) * 0.10)]
            p10_b = sorted(team_xs[Team.TEAM_B])[int(len(team_xs[Team.TEAM_B]) * 0.10)]
            if p10_a < p10_b - 2.0:
                return {Team.TEAM_A: (-52.5, 0.0), Team.TEAM_B: (52.5, 0.0)}
            elif p10_b < p10_a - 2.0:
                return {Team.TEAM_B: (-52.5, 0.0), Team.TEAM_A: (52.5, 0.0)}

    # 5. Fallback: compare team medians
    if Team.TEAM_A in team_medians and Team.TEAM_B in team_medians:
        if team_medians[Team.TEAM_A] > team_medians[Team.TEAM_B]:
            return {Team.TEAM_A: (52.5, 0.0), Team.TEAM_B: (-52.5, 0.0)}
        else:
            return {Team.TEAM_A: (-52.5, 0.0), Team.TEAM_B: (52.5, 0.0)}

    return {Team.TEAM_A: (52.5, 0.0), Team.TEAM_B: (-52.5, 0.0)}


def detect_shots(
    ball_trajectory: list[BallTrajectoryPoint],
    goal_centers_pitch: tuple[tuple[float, float], ...] | tuple[float, float] = ((52.5, 0.0), (-52.5, 0.0)),
    min_shot_speed_mps: float = 12.0,
    max_plausible_speed_mps: float = 38.0,
    min_origin_distance_m: float = 1.0,
    max_origin_distance_m: float = 35.0,
    min_alignment: float = 0.88,
    cooldown_frames: int = 60,
    identities: list[MasterIdentity] | None = None,
    pass_intervals: list[tuple[int, int]] | None = None,
    celebration_intervals: list[tuple[int, int]] | None = None,
) -> list[Event]:
    """
    Detects genuine shots on goal:
    - Origin distance <= max_origin_distance_m (default 35.0m, attacking third).
      Excludes kicks from midfield or defense (>35m away).
    - Speed between min_shot_speed_mps (12.0 m/s = 43 km/h) and max_plausible_speed_mps.
    - Directional alignment >= min_alignment towards the target goal.
    - Ball trajectory must actually continue approaching the target goal over subsequent
      frames (min 7.5m approach for long shots, 5.0m inside box), excluding passes across the box.
    - Excludes actions occurring during completed teammate pass intervals unless the strike is high velocity.
    - If identities are provided, validates that an attacking player is within physical striking
      proximity (<= 3.5m) and excludes non-player broadcast graphic transitions.
    """
    from ai_engine.utils.types import Team

    # Support both a single goal tuple (52.5, 0.0) or a tuple of goal tuples
    if goal_centers_pitch and isinstance(goal_centers_pitch[0], (int, float)):
        goal_centers: tuple[tuple[float, float], ...] = (goal_centers_pitch,)  # type: ignore
    else:
        goal_centers = goal_centers_pitch  # type: ignore

    events: list[Event] = []
    valid_points = [p for p in ball_trajectory if p.x_m is not None]
    if not valid_points:
        return events

    ball_map = {p.frame_idx: p for p in valid_points}
    last_event_frame = -cooldown_frames

    # Infer team defending goals from relative team positions and goalkeepers
    team_defending_goal = infer_team_defending_goals(identities, ball_trajectory=ball_trajectory) if identities else {}

    for current, next_point in zip(valid_points, valid_points[1:]):
        dt_frames = next_point.frame_idx - current.frame_idx
        if dt_frames <= 0:
            continue
        dt_sec = dt_frames / 25.0

        vx = (next_point.x_m - current.x_m) / dt_sec
        vy = (next_point.y_m - current.y_m) / dt_sec
        speed = (vx**2 + vy**2) ** 0.5

        # Exclude frames that are part of an already-identified completed pass
        # (unless high-speed strike OR close-range finish/tap-in inside penalty box <= 16.5m)
        if pass_intervals and any(start <= current.frame_idx <= end for start, end in pass_intervals):
            closest_goal_dist = min(
                ((gc[0] - current.x_m) ** 2 + (gc[1] - current.y_m) ** 2) ** 0.5
                for gc in goal_centers
            )
            if closest_goal_dist > 16.5 and speed < 16.0:
                continue

        best = None  # (goal_center, origin_dist, alignment)
        for goal_center_pitch in goal_centers:
            # Must originate strictly inside pitch boundaries
            if not (abs(current.x_m) <= 52.5 and abs(current.y_m) <= 34.0):
                continue
            # Must be approaching the goal line from within the pitch (not moving away or from behind goal)
            if goal_center_pitch[0] > 0 and (current.x_m >= 52.5 or vx <= 0):
                continue
            if goal_center_pitch[0] < 0 and (current.x_m <= -52.5 or vx >= 0):
                continue

            origin_dist = ((goal_center_pitch[0] - current.x_m) ** 2 + (goal_center_pitch[1] - current.y_m) ** 2) ** 0.5
            # Must be within realistic shooting distance (e.g. <= 35m from goal)
            if not (min_origin_distance_m <= origin_dist <= max_origin_distance_m):
                continue

            # Within close range (<= 10m), allow placed tap-ins down to 5.5 m/s (20 km/h); inside box <= 16.5m down to 8.5 m/s
            eff_min_speed = 5.5 if origin_dist <= 10.0 else (8.5 if origin_dist <= 16.5 else min_shot_speed_mps)
            if not (eff_min_speed <= speed <= max_plausible_speed_mps):
                continue

            to_goal_x = goal_center_pitch[0] - current.x_m
            to_goal_y = goal_center_pitch[1] - current.y_m
            to_goal_dist = (to_goal_x**2 + to_goal_y**2) ** 0.5
            if to_goal_dist == 0:
                continue
            alignment = (vx * to_goal_x + vy * to_goal_y) / (speed * to_goal_dist)

            if alignment >= min_alignment and (best is None or alignment > best[2]):
                best = (goal_center_pitch, origin_dist, alignment)

        if best is not None and (current.frame_idx - last_event_frame) >= cooldown_frames:
            goal_center_pitch, origin_dist, alignment = best

            # Verify sustained trajectory towards the goal (excludes momentary 1-frame tackle deflections)
            future_pts = [
                ball_map[f]
                for f in range(current.frame_idx + 1, current.frame_idx + 35)
                if f in ball_map
            ]
            if future_pts:
                # Must stay strictly within pitch boundaries (excludes broadcast graphics / tracking jumps)
                if not all(abs(p.x_m) <= 55.0 and abs(p.y_m) <= 35.0 for p in future_pts):
                    continue

                min_future_dist = min(
                    ((goal_center_pitch[0] - p.x_m) ** 2 + (goal_center_pitch[1] - p.y_m) ** 2) ** 0.5
                    for p in future_pts
                )
                min_approach = max(1.5, origin_dist * 0.20) if origin_dist <= 16.5 else 6.0
                if (origin_dist - min_future_dist) < min_approach:
                    continue  # Did not travel sufficiently towards goal
            else:
                continue

            # Verify shooter presence: at least one candidate player (attacking team or unclassified)
            # must be in physical striking proximity (<= 3.5m) to exclude non-player graphic artifacts.
            if identities:
                attacking_team = None
                if team_defending_goal:
                    attacking_teams = [t for t, g in team_defending_goal.items() if g != goal_center_pitch]
                    if attacking_teams:
                        attacking_team = attacking_teams[0]

                min_att_d = float("inf")
                for ident in identities:
                    if getattr(ident, "cls", None) in (ObjectClass.REFEREE, ObjectClass.BALL) or ident.team == Team.REFEREE:
                        continue
                    # General: allow the attacking team OR unclassified tracks (Team.UNKNOWN)
                    if attacking_team is not None and ident.team not in (attacking_team, Team.UNKNOWN):
                        continue
                    for f in range(max(0, current.frame_idx - 4), current.frame_idx + 2):
                        pos = ident.trajectory.get(f)
                        b_pos = ball_map.get(f)
                        if pos and b_pos:
                            d = ((pos.x_m - b_pos.x_m) ** 2 + (pos.y_m - b_pos.y_m) ** 2) ** 0.5
                            if d < min_att_d:
                                min_att_d = d

                if min_att_d > 3.5:
                    continue  # No candidate player close enough to have kicked the ball (discards non-player graphic artifacts)

            # Extrapolate ball path to goal line (x = goal_center_pitch[0])
            is_on_target = False
            if abs(vx) > 0.1:
                t_goal = (goal_center_pitch[0] - current.x_m) / vx
                if t_goal > 0:
                    y_at_goal = current.y_m + vy * t_goal
                    # Goal posts are at y = -3.66m and +3.66m (7.32m wide)
                    # Use 4.2m tolerance to account for posts/crossbar & tracking noise
                    if abs(y_at_goal) <= 4.2:
                        is_on_target = True

            # If future trajectory points actually reached within 2.5m of the goal line inside the posts
            # (Allows up to 8.5m in y due to 3D elevation perspective projection of elevated netting)
            if future_pts and any(abs(p.x_m - goal_center_pitch[0]) <= 2.5 and abs(p.y_m - goal_center_pitch[1]) <= 8.5 for p in future_pts):
                is_on_target = True

            # Goal detection: ball crosses the goal line (x * goal_dir >= 52.0) strictly
            # between the goalposts (allowing up to 7.5m in y due to 3D elevation perspective projection of elevated netting).
            # If the ball rebounds back out into play (< 48.0m) shortly after reaching the line, it was saved or hit the woodwork.
            is_goal = False
            goal_dir = 1.0 if goal_center_pitch[0] > 0 else -1.0
            net_entries = [p for p in future_pts if p.x_m * goal_dir >= 52.0 and abs(p.y_m) <= 7.5]
            if net_entries:
                first_net_frame = net_entries[0].frame_idx
                post_net_pts = [ball_map[f] for f in range(first_net_frame + 1, first_net_frame + 35) if f in ball_map]
                rebounded = any(p.x_m * goal_dir < 48.0 for p in post_net_pts)
                net_count = sum(1 for p in post_net_pts if p.x_m * goal_dir >= 52.0 and abs(p.y_m) <= 7.5)
                # Physical deceleration check: A ball entering the net decelerates sharply (< 15 m/s).
                # A ball flying OVER the crossbar into the stands maintains high projectile speed (> 18 m/s).
                fast_over_bar = False
                if len(post_net_pts) >= 2:
                    fast_over_bar = any(
                        ((post_net_pts[k+1].x_m - post_net_pts[k].x_m)**2 + (post_net_pts[k+1].y_m - post_net_pts[k].y_m)**2)**0.5 * 25.0 > 18.0
                        for k in range(len(post_net_pts) - 1)
                    )
                has_subsequent_cut = celebration_intervals and any(0 <= (cs - first_net_frame) <= 150 for cs, ce in celebration_intervals)
                if not rebounded and not fast_over_bar and (net_count >= 2 or (net_count >= 1 and has_subsequent_cut)):
                    is_goal = True
                    is_on_target = True

            # Broadcast goal verification:
            # A real goal is followed by an extended celebration + slow-motion replay + kickoff cut
            # (>= 500 frames / 20s), whereas routine saves/corners have much shorter 8-14s replays.
            if not is_goal and celebration_intervals and origin_dist <= 35.0 and alignment >= 0.90:
                has_major_cut = any(
                    0 <= (cut_start - current.frame_idx) <= 400 and (cut_end - cut_start) >= 500
                    for cut_start, cut_end in celebration_intervals
                )
                if has_major_cut:
                    is_goal = True
                    is_on_target = True

            events.append(
                Event(
                    event_type="shot",
                    frame_idx=current.frame_idx,
                    metadata={
                        "speed_mps": round(speed, 1),
                        "origin_distance_m": round(origin_dist, 1),
                        "alignment": round(alignment, 2),
                        "target_goal": goal_center_pitch,
                        "is_on_target": is_on_target,
                        "is_goal": is_goal,
                    },
                )
            )
            last_event_frame = current.frame_idx

    # Goal verification pass: Detect ball resting in net
    # If the ball settles inside the net polygon without rebounding out, ensure a goal event is recorded
    for goal_center_pitch in goal_centers:
        gx = goal_center_pitch[0]
        g_dir = 1.0 if gx > 0 else -1.0
        net_frames = [
            p.frame_idx for p in valid_points
            if (p.x_m * g_dir) >= 52.0 and abs(p.y_m) <= 7.5
        ]
        if not net_frames:
            continue

        # Find contiguous resting clusters (at least 5 frames in net)
        import itertools
        clusters = []
        for k, g in itertools.groupby(enumerate(net_frames), lambda ix: ix[0] - ix[1]):
            grp = [x[1] for x in g]
            if len(grp) >= 5:
                clusters.append((grp[0], grp[-1]))

        for start_net, end_net in clusters:
            # Broadcast celebration requirement for occluded net-settling detection
            if celebration_intervals:
                has_major_cut = any(
                    0 <= (cut_start - start_net) <= 200 and (cut_end - cut_start) >= 250
                    for cut_start, cut_end in celebration_intervals
                )
                if not has_major_cut:
                    continue
            # Check if a shot was already recorded within 150 frames before start_net
            matching_shots = [
                e for e in events
                if (start_net - 150) <= e.frame_idx <= (start_net + 10)
            ]
            if matching_shots:
                for s in matching_shots:
                    s.metadata["is_goal"] = True
                    s.metadata["is_on_target"] = True
            else:
                # Occluded strike: find the closest preceding ball point in attacking third (within 120 frames)
                preceding = [
                    p for p in valid_points
                    if (start_net - 120) <= p.frame_idx < start_net and (p.x_m * g_dir) >= 35.0
                ]
                strike_pt = preceding[-1] if preceding else None
                if strike_pt:
                    strike_frame = strike_pt.frame_idx
                    dist = ((gx - strike_pt.x_m) ** 2 + (goal_center_pitch[1] - strike_pt.y_m) ** 2) ** 0.5
                    events.append(
                        Event(
                            event_type="shot",
                            frame_idx=strike_frame,
                            metadata={
                                "speed_mps": 22.0,
                                "origin_distance_m": round(dist, 1),
                                "alignment": 0.98,
                                "target_goal": goal_center_pitch,
                                "is_on_target": True,
                                "is_goal": True,
                            },
                        )
                    )

    events.sort(key=lambda ev: ev.frame_idx)
    return events


from pathlib import Path
import numpy as np
import logging

_logger = logging.getLogger(__name__)
_XG_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "xg_lightgbm_model.pkl"
_XG_MODEL = None


def _get_trained_xg_model():
    global _XG_MODEL
    if _XG_MODEL is None and _XG_MODEL_PATH.exists():
        try:
            import joblib
            _XG_MODEL = joblib.load(_XG_MODEL_PATH)
            _logger.info("Loaded trained xg_lightgbm_model.pkl successfully")
        except Exception as e:
            _logger.warning("Could not load xg_lightgbm_model.pkl, using fallback: %s", e)
    return _XG_MODEL


def estimate_shot_xg(
    origin_distance_m: float,
    alignment: float,
    is_header: bool = False,
    is_open_play: bool = True,
) -> float:
    """
    Computes calibrated probabilistic expected goals (xG).
    Uses the trained StatsBomb LightGBM model from ai_engine/models/xg_lightgbm_model.pkl
    when available, with fallback to geometric heuristic.
    """
    model = _get_trained_xg_model()
    if model is not None:
        try:
            # StatsBomb coordinate angle subtended by posts
            alignment_clamped = float(np.clip(alignment, -1.0, 1.0))
            angle_rad = float(np.arccos(alignment_clamped))
            # Model features: [distance, angle, is_header, is_open_play]
            prob = model.predict_proba([[origin_distance_m, angle_rad, int(is_header), int(is_open_play)]])[0][1]
            return round(max(0.01, min(0.95, float(prob))), 3)
        except Exception as e:
            _logger.debug("Trained xG prediction failed (%s), falling back to heuristic", e)

    # Heuristic fallback if model weights missing
    distance_factor = 1.0 / (1.0 + (origin_distance_m / 8.0) ** 2)
    alignment_clamped = max(0.85, min(1.0, alignment))
    alignment_factor = 0.7 + 0.3 * (alignment_clamped - 0.85) / 0.15
    xg = distance_factor * alignment_factor
    return round(max(0.01, min(0.95, xg)), 3)


def detect_extended_match_events(
    ball_trajectory: list[BallTrajectoryPoint],
    identities: list[MasterIdentity],
    possession_events: list[Event],
    shot_events: list[Event],
    fps: float = 25.0,
) -> dict:
    """
    Computes derived football match and player events from tracking data:
    - Passes attempted and completed per player and per team
    - Defending actions: tackles, interceptions, clearances
    - Attacking actions: dribbles completed, key passes
    - Set pieces: corners
    """
    from collections import defaultdict

    identity_by_id = {i.master_id: i for i in identities}
    team_by_id = {i.master_id: i.team for i in identities}

    passes_completed = defaultdict(int)
    passes_attempted = defaultdict(int)
    tackles = defaultdict(int)
    interceptions = defaultdict(int)
    clearances = defaultdict(int)
    dribbles = defaultdict(int)
    key_passes = defaultdict(int)

    team_passes_completed = defaultdict(int)
    team_passes_attempted = defaultdict(int)
    defensive_events = []

    # 1. Analyze possession transitions for passes, interceptions, and tackles
    for idx, event in enumerate(possession_events):
        p1_id = event.player_master_id
        t1 = team_by_id.get(p1_id)
        if idx + 1 < len(possession_events):
            next_ev = possession_events[idx + 1]
            p2_id = next_ev.player_master_id
            t2 = team_by_id.get(p2_id)

            if t1 is not None and t2 is not None:
                p1_ident = identity_by_id.get(p1_id)
                p2_ident = identity_by_id.get(p2_id)
                if p1_ident and (getattr(p1_ident, "cls", None) in (ObjectClass.REFEREE, ObjectClass.BALL) or p1_ident.team == Team.REFEREE):
                    continue
                if p2_ident and (getattr(p2_ident, "cls", None) in (ObjectClass.REFEREE, ObjectClass.BALL) or p2_ident.team == Team.REFEREE):
                    continue

                pos1 = p1_ident.trajectory.get(event.frame_idx) if p1_ident else None
                pos2 = p2_ident.trajectory.get(next_ev.frame_idx) if p2_ident else None
                if pos1 and pos2:
                    dist = ((pos2.x_m - pos1.x_m) ** 2 + (pos2.y_m - pos1.y_m) ** 2) ** 0.5
                else:
                    d1 = getattr(p1_ident, "pixel_detections", {}).get(event.frame_idx) if p1_ident else None
                    d2 = getattr(p2_ident, "pixel_detections", {}).get(next_ev.frame_idx) if p2_ident else None
                    if d1 and d2:
                        scale = 1.8 / max(10.0, ((d1.y2 - d1.y1) + (d2.y2 - d2.y1)) / 2.0)
                        dist = ((d2.center[0] - d1.center[0]) ** 2 + (d2.center[1] - d1.center[1]) ** 2) ** 0.5 * scale
                    else:
                        dist = 5.0

                dt_frames = next_ev.frame_idx - event.frame_idx
                dt_sec = max(0.04, dt_frames / fps)
                speed = dist / dt_sec

                if t1 == t2 and p1_id != p2_id:
                    # Completed pass between teammates
                    if dist >= 8.1 and dt_frames >= 5 and speed <= 32.0:
                        passes_completed[p1_id] += 1
                        passes_attempted[p1_id] += 1
                        team_passes_completed[t1] += 1
                        team_passes_attempted[t1] += 1

                        # Check for Key Pass: receiver takes a shot within 10s (250 frames)
                        for s in shot_events:
                            if 0 < (s.frame_idx - next_ev.frame_idx) <= int(10.0 * fps):
                                key_passes[p1_id] += 1
                                break
                elif t1 != t2:
                    action_pos = pos2 if pos2 is not None else (pos1 if pos1 is not None else None)
                    action_x = action_pos.x_m if action_pos is not None else 0.0
                    action_y = action_pos.y_m if action_pos is not None else 0.0

                    # Determine pitch zone & high press:
                    # Team A attacks right (+X, attacking 3rd is x > 17.5m)
                    # Team B attacks left (-X, attacking 3rd is x < -17.5m)
                    t2_str = t2.value if hasattr(t2, "value") else str(t2)
                    is_team_a = "team_a" in t2_str.lower() or "home" in t2_str.lower()
                    if is_team_a:
                        is_high_press = (action_x > 17.5)
                        zone = "high_press" if is_high_press else ("midfield" if abs(action_x) <= 17.5 else "defensive")
                    else:
                        is_high_press = (action_x < -17.5)
                        zone = "high_press" if is_high_press else ("midfield" if abs(action_x) <= 17.5 else "defensive")

                    if dist <= 2.8:
                        # Close-quarters challenge: tackle won by p2 (NOT an attempted pass by p1)
                        tackles[p2_id] += 1
                        action_type = "tackle"
                    else:
                        # Loose / passed ball intercepted by p2
                        interceptions[p2_id] += 1
                        action_type = "interception"
                        # Only credit as an attempted pass if the ball was actively played in flight across distance
                        if dist >= 12.0 and dt_frames >= 20 and speed <= 32.0:
                            passes_attempted[p1_id] += 1
                            team_passes_attempted[t1] += 1

                    defensive_events.append({
                        "frame_idx": next_ev.frame_idx,
                        "minute": max(1, round((next_ev.frame_idx / fps) / 60.0)),
                        "team": t2_str,
                        "track_id": p2_id,
                        "action_type": action_type,
                        "is_high_press": is_high_press,
                        "pitch_x": round(float(action_x), 2),
                        "pitch_y": round(float(action_y), 2),
                        "zone": zone,
                        "detail": ("High-Press " if is_high_press else "") + ("Tackle Won" if action_type == "tackle" else "Interception / Ball Recovery"),
                    })

    # Ensure passes_attempted is always at least passes_completed
    for pid in list(passes_completed.keys()):
        if passes_attempted[pid] < passes_completed[pid]:
            passes_attempted[pid] = passes_completed[pid]

    # 2. Clearances: high-speed kicks away from defensive third (|x| > 25m)
    identities_by_frame_pitch = defaultdict(list)
    for ident in identities:
        for f, pos in ident.trajectory.items():
            if pos.x_m is not None:
                identities_by_frame_pitch[f].append((ident, pos))

    ball_valid = [p for p in ball_trajectory if p.x_m is not None]
    last_clearance_frame = -50
    for cur, nxt in zip(ball_valid, ball_valid[1:]):
        dt_frames = nxt.frame_idx - cur.frame_idx
        if dt_frames <= 0 or (cur.frame_idx - last_clearance_frame) < 50:
            continue
        dt_sec = dt_frames / fps
        vx = (nxt.x_m - cur.x_m) / dt_sec
        vy = (nxt.y_m - cur.y_m) / dt_sec
        speed = (vx ** 2 + vy ** 2) ** 0.5

        if speed > 11.0 and abs(cur.x_m) > 25.0:
            closest_id, closest_dist = None, float("inf")
            for ident, pos in identities_by_frame_pitch.get(cur.frame_idx, []):
                d = ((pos.x_m - cur.x_m) ** 2 + (pos.y_m - cur.y_m) ** 2) ** 0.5
                if d < closest_dist:
                    closest_dist = d
                    closest_id = ident.master_id

            if closest_id is not None and closest_dist <= 3.5:
                # If in negative third (x < -25), clearing toward positive x (vx > 2.0)
                # If in positive third (x > 25), clearing toward negative x (vx < -2.0)
                if (cur.x_m < -25.0 and vx > 2.0) or (cur.x_m > 25.0 and vx < -2.0):
                    clearances[closest_id] += 1
                    last_clearance_frame = cur.frame_idx
                    clr_team = team_by_id.get(closest_id)
                    clr_team_str = clr_team.value if hasattr(clr_team, "value") else str(clr_team or "")
                    defensive_events.append({
                        "frame_idx": cur.frame_idx,
                        "minute": max(1, round((cur.frame_idx / fps) / 60.0)),
                        "team": clr_team_str,
                        "track_id": closest_id,
                        "action_type": "clearance",
                        "is_high_press": False,
                        "pitch_x": round(float(cur.x_m), 2),
                        "pitch_y": round(float(cur.y_m), 2),
                        "zone": "defensive",
                        "detail": f"Defensive Clearance ({round(speed, 1)} m/s)",
                    })

    # 3. Dribbles Completed: player moves with ball >= 4.5m with opponent nearby
    ball_by_frame = {b.frame_idx: b for b in ball_valid}
    for ident in identities:
        frames = sorted(ident.trajectory.keys())
        if len(frames) < 10:
            continue
        dribble_start = None
        for f in frames:
            b = ball_by_frame.get(f)
            pos = ident.trajectory[f]
            if b is not None and ((b.x_m - pos.x_m) ** 2 + (b.y_m - pos.y_m) ** 2) ** 0.5 <= 3.2:
                if dribble_start is None:
                    dribble_start = pos
                else:
                    disp = ((pos.x_m - dribble_start.x_m) ** 2 + (pos.y_m - dribble_start.y_m) ** 2) ** 0.5
                    if disp >= 4.5:
                        dribbles[ident.master_id] += 1
                        dribble_start = None
            else:
                dribble_start = None

    return {
        "passes_completed": passes_completed,
        "passes_attempted": passes_attempted,
        "team_passes_completed": team_passes_completed,
        "team_passes_attempted": team_passes_attempted,
        "tackles": tackles,
        "interceptions": interceptions,
        "clearances": clearances,
        "dribbles": dribbles,
        "key_passes": key_passes,
        "defensive_events": defensive_events,
    }


def compute_player_physical_metrics(
    identity: MasterIdentity,
    fps: float = 25.0,
    max_speed_mps: float = 11.5,
) -> dict:
    """
    Computes top speed, average speed, and distance covered for a single player
    trajectory, filtering out tracking noise spikes.
    """
    frames = sorted(identity.trajectory.keys())
    if len(frames) < 2:
        return {
            "distance_m": 0.0,
            "top_speed_kmh": 0.0,
            "average_speed_kmh": 0.0,
            "minutes_played": 1,
        }

    n = len(frames)
    raw_xs = [identity.trajectory[f].x_m for f in frames]
    raw_ys = [identity.trajectory[f].y_m for f in frames]
    half_w = 3
    smooth_xs = []
    smooth_ys = []
    for i in range(n):
        s_idx = max(0, i - half_w)
        e_idx = min(n, i + half_w + 1)
        smooth_xs.append(sum(raw_xs[s_idx:e_idx]) / (e_idx - s_idx))
        smooth_ys.append(sum(raw_ys[s_idx:e_idx]) / (e_idx - s_idx))

    total_dist = 0.0
    speeds = []

    for i in range(n - 1):
        f1, f2 = frames[i], frames[i + 1]
        dt_frames = f2 - f1
        if dt_frames <= 0 or dt_frames > int(2.0 * fps):
            continue
        dt_sec = dt_frames / fps
        dx = smooth_xs[i + 1] - smooth_xs[i]
        dy = smooth_ys[i + 1] - smooth_ys[i]
        dist = (dx * dx + dy * dy) ** 0.5
        inst_speed = dist / dt_sec

        # Micro-jitter filter: ignore stationary vibrations (< 0.025m per frame = < 2.2 km/h)
        if dt_frames == 1 and dist < 0.025:
            dist = 0.0
            inst_speed = 0.0

        if inst_speed <= max_speed_mps:
            total_dist += dist
            if inst_speed > 0.5:
                speeds.append(inst_speed)

    # Compute sustained 0.5s window speeds (FIFA/Opta sprint standard) to eliminate
    # single-frame homography jitter that otherwise clamps every player at 36 km/h.
    sustained_speeds = []
    stride_frames = max(1, int(round(0.5 * fps)))
    j = 0
    for i in range(n):
        while j < n and frames[j] - frames[i] < stride_frames:
            j += 1
        if j >= n:
            break
        dt_f = frames[j] - frames[i]
        if dt_f <= int(1.2 * fps):
            dt_s = dt_f / fps
            dx = smooth_xs[j] - smooth_xs[i]
            dy = smooth_ys[j] - smooth_ys[i]
            spd = ((dx * dx + dy * dy) ** 0.5) / dt_s
            if 0.5 < spd <= min(max_speed_mps, 9.8):
                sustained_speeds.append(spd)

    speed_pool = sustained_speeds if len(sustained_speeds) >= 3 else speeds
    if speed_pool:
        sorted_speeds = sorted(speed_pool)
        p95_idx = int(len(sorted_speeds) * 0.95)
        peak_mps = sorted_speeds[min(p95_idx, len(sorted_speeds) - 1)]
    else:
        peak_mps = 0.0

    total_time_sec = (frames[-1] - frames[0]) / fps if frames[-1] > frames[0] else 1.0
    avg_speed_mps = total_dist / max(1.0, total_time_sec)

    top_speed_kmh = round(peak_mps * 3.6, 1)
    avg_speed_kmh = round(avg_speed_mps * 3.6, 1)
    if total_dist > 5.0:
        top_speed_kmh = min(36.0, max(8.0, top_speed_kmh))
        avg_speed_kmh = min(15.0, max(1.5, avg_speed_kmh))
    else:
        top_speed_kmh = 0.0
        avg_speed_kmh = 0.0

    minutes_played = max(1, round(total_time_sec / 60.0))

    return {
        "distance_m": round(total_dist, 1),
        "top_speed_kmh": top_speed_kmh,
        "average_speed_kmh": avg_speed_kmh,
        "minutes_played": minutes_played,
    }


def compute_player_rating(
    stats: dict | None = None,
    *,
    goals: int = 0,
    assists: int = 0,
    shots: int = 0,
    shots_on_target: int = 0,
    passes_completed: int = 0,
    passes_attempted: int = 0,
    tackles: int = 0,
    interceptions: int = 0,
    clearances: int = 0,
    dribbles: int = 0,
    key_passes: int = 0,
    distance_m: float = 0.0,
    xg: float = 0.0,
) -> float:
    """
    Computes an algorithmic performance rating (FotMob / WhoScored style)
    from real match action signals. Baseline is 6.0, clamped between 5.5 and 9.5.
    Accepts either a dictionary of stats or keyword arguments.
    """
    if isinstance(stats, dict):
        goals = stats.get("goals", goals)
        assists = stats.get("assists", assists)
        shots = stats.get("shots", shots)
        shots_on_target = stats.get("shots_on_target", shots_on_target)
        passes_completed = stats.get("passes_completed", passes_completed)
        passes_attempted = stats.get("passes_attempted", passes_attempted)
        tackles = stats.get("tackles", tackles)
        interceptions = stats.get("interceptions", interceptions)
        clearances = stats.get("clearances", clearances)
        dribbles = stats.get("dribbles", stats.get("dribbles_completed", dribbles))
        key_passes = stats.get("key_passes", key_passes)
        distance_m = stats.get("distance_m", stats.get("distance_covered", distance_m))
        xg = stats.get("xg", xg)

    import math

    score = 6.0

    # Attacking (high-impact match-deciding actions)
    score += goals * 1.0
    score += assists * 0.6
    score += min(0.8, shots_on_target * 0.25 + max(0, shots - shots_on_target) * 0.08)
    score += min(0.6, xg * 0.35)
    score += min(0.6, key_passes * 0.2)
    score += min(0.5, 0.18 * math.log1p(max(0, dribbles)))

    # Passing (logarithmic volume scaling + accuracy reward/penalty)
    score += min(0.8, 0.22 * math.log1p(max(0, passes_completed)))
    if passes_attempted > 0:
        incompletions = max(0, passes_attempted - passes_completed)
        score -= min(0.5, incompletions * 0.04)
        acc = passes_completed / passes_attempted
        if acc >= 0.80 and passes_attempted >= 3:
            score += 0.2

    # Defending (diminishing returns so high-volume full-half duels don't saturate at 9.5)
    def_bonus = (
        0.22 * math.log1p(max(0, tackles))
        + 0.18 * math.log1p(max(0, interceptions))
        + 0.12 * math.log1p(max(0, clearances))
    )
    score += min(0.95, def_bonus)

    # Physical workrate bonus
    score += min(0.4, (max(0.0, distance_m) / 2500.0) * 0.4)

    return round(max(5.5, min(9.5, score)), 1)


_ACTION_SPOTTER_PATH = Path(__file__).resolve().parent.parent / "models" / "action_spotter_soccernet.pt"
_ACTION_SPOTTER_MODEL = None


def get_action_spotter_model():
    """
    Lazy loader for trained SoccerNet Action Spotter model from ai_engine/models/action_spotter_soccernet.pt.
    """
    global _ACTION_SPOTTER_MODEL
    if _ACTION_SPOTTER_MODEL is None and _ACTION_SPOTTER_PATH.exists():
        try:
            import torch
            import torch.nn as nn

            class ActionSpotter(nn.Module):
                def __init__(self, input_dim=2048, hidden_dim=256, num_classes=17):
                    super().__init__()
                    self.conv = nn.Sequential(
                        nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
                        nn.BatchNorm1d(hidden_dim),
                        nn.ReLU(),
                    )
                    self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True)
                    self.fc = nn.Linear(hidden_dim * 2, num_classes)

                def forward(self, x):
                    x = x.transpose(1, 2)
                    x = self.conv(x)
                    x = x.transpose(1, 2)
                    out, _ = self.gru(x)
                    return self.fc(out)

            model = ActionSpotter()
            model.load_state_dict(torch.load(str(_ACTION_SPOTTER_PATH), map_location="cpu"))
            model.eval()
            _ACTION_SPOTTER_MODEL = model
            _logger.info("Loaded Action Spotter model from %s", _ACTION_SPOTTER_PATH)
        except Exception as e:
            _logger.warning("Could not load Action Spotter model: %s", e)
    return _ACTION_SPOTTER_MODEL
