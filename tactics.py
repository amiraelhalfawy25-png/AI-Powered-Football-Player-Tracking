"""Tactical metrics: Voronoi space control, team shape, pressing."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.spatial import ConvexHull
from .analytics import PITCH_L, PITCH_W


def extent(df, metric):
    return (PITCH_L, PITCH_W) if metric else (float(df.px.max()), float(df.py.max()))


def _players(df):
    return df[(df.cls == "player") & (df.team >= 0)]


def space_control(fr, L, W, res=(68, 105)):
    """Voronoi on a grid: each cell belongs to the team of the nearest player."""
    if fr.team.nunique() < 2:
        return None, None
    gx, gy = np.meshgrid(np.linspace(0, L, res[1]), np.linspace(0, W, res[0]))
    grid = np.stack([gx.ravel(), gy.ravel()], 1)
    pts = fr[["px", "py"]].values
    nearest = ((grid[:, None, :] - pts[None]) ** 2).sum(-1).argmin(1)
    owner = fr.team.values[nearest].reshape(res)
    return owner, float((owner == 0).mean() * 100)


def space_control_timeline(df, metric, step=10):
    L, W = extent(df, metric)
    groups = dict(tuple(_players(df).groupby("frame")))
    rows = []
    for f in sorted(groups)[::step]:
        _, p0 = space_control(groups[f], L, W)
        if p0 is not None:
            rows.append((f, p0, 100 - p0))
    return pd.DataFrame(rows, columns=["frame", "team0_%", "team1_%"]).set_index("frame")


def space_control_fig(df, frame, metric):
    L, W = extent(df, metric)
    fr = _players(df[df.frame == frame])
    owner, p0 = space_control(fr, L, W)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    if owner is None:
        ax.text(0.5, 0.5, "Both teams needed", ha="center"); return fig, None
    ax.imshow(owner, origin="lower", extent=[0, L, 0, W], aspect="auto", alpha=.7,
              cmap=ListedColormap(["#ff9999", "#9999ff"]))
    for t, c in ((0, "red"), (1, "blue")):
        s = fr[fr.team == t]; ax.scatter(s.px, s.py, c=c, s=45, edgecolors="k")
    if not metric:
        ax.invert_yaxis()
    ax.set_title(f"Space control - frame {frame}")
    return fig, p0


def team_shape(df, step=10):
    """Per sampled frame & team: centroid, width (y-range), depth (x-range), hull area."""
    rows = []
    for f, g in _players(df).groupby("frame"):
        if f % step:
            continue
        for t, s in g.groupby("team"):
            if len(s) < 4:
                continue
            try:
                area = ConvexHull(s[["px", "py"]].values).volume
            except Exception:
                area = np.nan
            rows.append(dict(frame=f, team=t, cx=s.px.mean(), cy=s.py.mean(),
                             width=s.py.max() - s.py.min(), depth=s.px.max() - s.px.min(), area=area))
    return pd.DataFrame(rows)


def pressure(df, poss, radius):
    """Opponents within `radius` of the ball carrier (pressure faced by the team in possession)."""
    groups = dict(tuple(_players(df).groupby("frame")))
    rows = []
    for f, t, tid in poss[["frame", "team", "track_id"]].itertuples(index=False):
        x = groups.get(f)
        if x is None:
            continue
        c = x[x.track_id == tid]
        if c.empty:
            continue
        opp = x[x.team != t]
        rows.append((f, t, int((np.hypot(opp.px - c.px.iat[0], opp.py - c.py.iat[0]) < radius).sum())))
    return pd.DataFrame(rows, columns=["frame", "team", "opponents_near"])
