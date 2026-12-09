"""Pitch-space conversion, speed/distance, possession, passes, heatmaps."""
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

PITCH_L, PITCH_W = 105.0, 68.0


def build_homography(corners_px):
    """corners_px: 4 pixel points of the pitch corners ordered TL, TR, BR, BL."""
    dst = np.float32([[0, 0], [PITCH_L, 0], [PITCH_L, PITCH_W], [0, PITCH_W]])
    return cv2.getPerspectiveTransform(np.float32(corners_px), dst)


def add_pitch_coords(df, H=None):
    """Adds px, py: metres on the pitch if H is given, otherwise raw pixels."""
    df = df.copy()
    df["fx"] = (df.x1 + df.x2) / 2
    df["fy"] = np.where(df.cls == "ball", (df.y1 + df.y2) / 2, df.y2)  # feet for players
    if H is not None and len(df):
        pts = df[["fx", "fy"]].values.astype(np.float32).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        df["px"], df["py"] = out[:, 0], out[:, 1]
    else:
        df["px"], df["py"] = df.fx, df.fy
    return df


def player_stats(df, fps, metric, sprint_ms=6.94, max_ms=12.0):
    """Distance / speed per track. Speeds above max_ms (tracking glitches) are discarded."""
    p = df[(df.cls == "player") & (df.track_id >= 0)].sort_values(["track_id", "frame"]).copy()
    g = p.groupby("track_id")
    for c in ("px", "py"):
        p[c + "s"] = g[c].transform(lambda s: s.rolling(5, center=True, min_periods=1).mean())
    g = p.groupby("track_id")
    p["dt"] = g["frame"].diff() / fps
    p["dist"] = np.hypot(g["pxs"].diff(), g["pys"].diff())
    p.loc[p.dt > 1.0, "dist"] = np.nan  # gap in the track
    p["speed"] = p.dist / p.dt
    if metric:
        bad = p.speed > max_ms
        p.loc[bad, ["dist", "speed"]] = np.nan
    thr = sprint_ms if metric else np.inf
    p["sprint_dist"] = np.where(p.speed > thr, p.dist, 0.0)
    team = p.groupby("track_id")["team"].agg(lambda s: s.mode().iat[0])
    st = p.groupby("track_id").agg(frames=("frame", "count"), distance=("dist", "sum"),
                                   avg_speed=("speed", "mean"), max_speed=("speed", "max"),
                                   sprint_dist=("sprint_dist", "sum")).join(team)
    if metric:
        st["avg_speed_kmh"] = st.avg_speed * 3.6
        st["max_speed_kmh"] = st.max_speed * 3.6
    return st.reset_index().sort_values("distance", ascending=False), p


def possession(df, max_dist):
    """Nearest player (with a known team) to the ball, if closer than max_dist."""
    ball = (df[df.cls == "ball"].sort_values("conf", ascending=False)
            .drop_duplicates("frame").set_index("frame"))
    pl = df[(df.cls == "player") & (df.team >= 0)]
    res = []
    for f, g in pl.groupby("frame"):
        if f not in ball.index:
            continue
        d = np.hypot(g.px - ball.at[f, "px"], g.py - ball.at[f, "py"])
        i = d.idxmin()
        if d[i] <= max_dist:
            res.append((f, int(g.at[i, "team"]), int(g.at[i, "track_id"])))
    return pd.DataFrame(res, columns=["frame", "team", "track_id"])


def pass_events(poss, min_run=3):
    """Pass = possession moves to another player of the same team; else turnover."""
    if poss.empty:
        return pd.DataFrame(columns=["frame", "team", "track_id", "type"])
    poss = poss.copy()
    poss["run"] = (poss.track_id != poss.track_id.shift()).cumsum()
    runs = poss.groupby("run").agg(frame=("frame", "first"), team=("team", "first"),
                                   track_id=("track_id", "first"), n=("frame", "size"))
    runs = runs[runs.n >= min_run].reset_index(drop=True)
    runs["prev_team"], runs["prev_player"] = runs.team.shift(), runs.track_id.shift()
    ev = runs.dropna()
    ev = ev[ev.prev_player != ev.track_id].copy()
    ev["type"] = np.where(ev.prev_team == ev.team, "pass", "turnover")
    return ev[["frame", "team", "track_id", "prev_player", "type"]]


def heatmap_fig(d, metric, bins=40):
    L, W = (PITCH_L, PITCH_W) if metric else (d.px.max(), d.py.max())
    h, _, _ = np.histogram2d(d.px, d.py, bins=bins, range=[[0, L], [0, W]])
    h = gaussian_filter(h, 1.5)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.imshow(h.T, origin="lower", extent=[0, L, 0, W], cmap="hot", aspect="auto")
    if metric:  # pitch markings
        ax.plot([L / 2] * 2, [0, W], "w-", lw=1)
        ax.add_patch(plt.Circle((L / 2, W / 2), 9.15, fill=False, ec="w", lw=1))
    ax.set_xlabel("x (m)" if metric else "x (px)")
    ax.set_ylabel("y (m)" if metric else "y (px)")
    if not metric:
        ax.invert_yaxis()
    return fig


def _order(pts):
    """TL, TR, BR, BL. Sort by y (top pair / bottom pair) then by x - robust for wide, flat pitches."""
    pts = np.asarray(pts, dtype=float); pts = pts[np.argsort(pts[:, 1])]
    top, bot = sorted(pts[:2].tolist()), sorted(pts[2:].tolist())
    return [tuple(int(v) for v in p) for p in (top[0], top[1], bot[1], bot[0])]


def auto_pitch_corners(frame_bgr):
    """Experimental: grass mask -> convex hull -> 4 corners (TL, TR, BR, BL). Returns None when the result is not a
    plausible pitch (too small / degenerate). Always verify visually; wide-angle views are only approximately metric."""
    h, w = frame_bgr.shape[:2]
    mask = cv2.inRange(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV), (35, 40, 40), (85, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea)); ha = cv2.contourArea(hull)
    cands = []
    for eps in np.linspace(0.01, 0.1, 20):
        ap = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(ap) == 4:
            cands.append(ap.reshape(4, 2)); break
    cands.append(cv2.boxPoints(cv2.minAreaRect(hull)))
    for pts in cands:
        ordered = _order(pts); quad = np.int32(ordered).reshape(-1, 1, 2); area = cv2.contourArea(quad)
        if ha > 0 and area >= 0.15 * w * h and area / ha >= 0.6 and cv2.isContourConvex(quad):
            return ordered
    return None


def inside_pitch(df, margin=3.0):
    """True for rows whose pitch coordinates fall on the pitch (+/- margin metres)."""
    return ((df.px >= -margin) & (df.px <= PITCH_L + margin) & (df.py >= -margin) & (df.py <= PITCH_W + margin))


def calibration_check(df, metric):
    """Sanity check of the homography: share of player foot points that land on the pitch."""
    if not metric:
        return dict(ok=None, inside=None, msg="No calibration: all values are in pixels.")
    p = df[df.cls == "player"]
    inside = float(inside_pitch(p).mean()) if len(p) else 0.0
    ok = inside >= 0.8
    msg = f"{inside:.0%} of player positions fall on the pitch" + \
          ("." if ok else " - the calibration looks WRONG. Adjust the corners (manual mode).")
    return dict(ok=ok, inside=inside, msg=msg)
