"""One-call pipeline used by the Colab notebook and the Gradio GUI."""
import cv2
from . import analytics, tactics, teams, tracking


def postprocess(df, fps, first, stride=1, calibration="auto", corners=None, poss_dist=None, min_track_s=2.0):
    """Detections -> validated analytics. Off-pitch detections (staff, subs, crowd) and very short
    track fragments are removed so every table/plot is built from real players only."""
    df = teams.assign_teams(df)
    if calibration == "auto":
        corners = analytics.auto_pitch_corners(first)
    corners_tried = corners
    H = analytics.build_homography(corners) if (calibration != "none" and corners) else None
    metric = H is not None
    df = analytics.add_pitch_coords(df, H)
    calib = analytics.calibration_check(df, metric)
    if calibration == "auto" and corners is None:
        calib = dict(ok=False, inside=None, msg="Auto-detection could not find the pitch, so values are in pixels. "
                                                "Click the 4 pitch corners on the image to get metres.")
    elif metric and calib["inside"] < 0.5:      # a wrong homography must never produce fake metres
        pct = calib["inside"]; metric = False; df = analytics.add_pitch_coords(df, None)
        calib = dict(ok=False, inside=pct, msg=f"Calibration failed: only {pct:.0%} of positions fall on the pitch, so values are "
                                               "shown in pixels (not metres). Click the 4 pitch corners on the image and run again.")
    n_outside = 0
    if metric and calib["inside"] >= 0.5:
        ok = analytics.inside_pitch(df)
        n_outside = int(((~ok) & (df.cls == "player")).sum()); df = df[ok]
    fe = fps / stride
    stats, tracks = analytics.player_stats(df, fe, metric)
    keep = stats.frames / fe >= min_track_s
    n_short = int((~keep).sum()); stats = stats[keep]
    if stats.empty:
        raise ValueError(f"No player track lasted {min_track_s}s - lower 'min track seconds' or the confidence")
    tracks = tracks[tracks.track_id.isin(stats.track_id)]
    df = df[(df.cls == "ball") | df.track_id.isin(stats.track_id)]
    pd_ = poss_dist or (3.0 if metric else 150.0)
    poss = analytics.possession(df, pd_)
    return dict(df=df, stats=stats, tracks=tracks, poss=poss, passes=analytics.pass_events(poss),
                press=tactics.pressure(df, poss, pd_ * 2.5), shape=tactics.team_shape(df),
                space=tactics.space_control_timeline(df, metric), fps=fps, metric=metric, calib=calib,
                corners=corners if metric else None, corners_tried=corners_tried, first=first, stride=int(stride),
                n_outside=n_outside, n_short=n_short, min_track_s=min_track_s)


def analyze(video_path, weights="yolov8s.pt", conf=0.25, imgsz=1280, stride=1, max_frames=300,
            tracker="bytetrack.yaml", calibration="auto", corners=None, player_cls=0, ball_cls=32,
            poss_dist=None, progress_cb=None, min_track_s=2.0):
    cap = cv2.VideoCapture(video_path); ok, first = cap.read(); cap.release()
    if not ok:
        raise ValueError("Cannot read video")
    df, fps = tracking.run_tracking(video_path, weights, conf, imgsz, int(stride), int(max_frames) or None,
                                    progress_cb, tracker, player_cls, ball_cls)
    if df.empty:
        raise ValueError("No detections - lower confidence or use a bigger model")
    return postprocess(df, fps, first, stride, calibration, corners, poss_dist, min_track_s)
