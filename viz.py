"""Visualisations - every function returns a matplotlib Figure."""
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from .tactics import extent, space_control

TC = {0: "#e63946", 1: "#1d6fe0", -1: "#888888"}
BGR = {0: (60, 60, 230), 1: (225, 110, 30), -1: (200, 200, 200)}


def draw_pitch(ax, metric, L, W):
    ax.set_facecolor("#2e8b3d")
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], "w-", lw=1.2)
    if metric:
        ax.plot([L / 2] * 2, [0, W], "w-", lw=1.2)
        ax.add_patch(plt.Circle((L / 2, W / 2), 9.15, fill=False, ec="w"))
        for x0, s in ((0, 1), (L, -1)):
            ax.plot([x0, x0 + s * 16.5, x0 + s * 16.5, x0], [W / 2 - 20.16] * 2 + [W / 2 + 20.16] * 2, "w-", lw=1.2)
    ax.set_xlim(0, L); ax.set_ylim((0, W) if metric else (W, 0))
    ax.set_xlabel("x (m)" if metric else "x (px)"); ax.set_ylabel("y (m)" if metric else "y (px)")


def sample_frames(video, df, n=4):
    fr = sorted(df.frame.unique()); picks = fr[::max(len(fr) // n, 1)][:n]
    cap = cv2.VideoCapture(video); fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, f in zip(axs.ravel(), picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1); ok, img = cap.read()
        if not ok:
            continue
        for d in df[df.frame == f].itertuples():
            p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
            if d.cls == "ball":
                cv2.circle(img, ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2), 14, (0, 255, 255), 3)
            else:
                cv2.rectangle(img, p1, p2, BGR.get(int(d.team), BGR[-1]), 3)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.set_title(f"frame {f}")
    cap.release(); fig.tight_layout(); return fig


def detection_timeline(df):
    c = df.groupby(["frame", "cls"]).size().unstack(fill_value=0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4))
    for k, col in (("player", "tab:blue"), ("ball", "orange")):
        if k in c:
            a.plot(c.index, c[k], label=k, color=col)
        b.hist(df[df.cls == k].conf, bins=20, alpha=.6, label=k, color=col)
    a.set_title("Detections per frame"); a.set_xlabel("frame"); a.legend()
    b.set_title("Confidence distribution"); b.legend(); return fig


def team_colors(df):
    p = df[(df.cls == "player") & df.r.notna()].groupby("track_id").agg(
        r=("r", "median"), g=("g", "median"), b=("b", "median"), team=("team", "first"), n=("r", "size"))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(p.r, p.b, c=np.clip(p[["r", "g", "b"]].values / 255, 0, 1), s=60 + p.n / 5,
               edgecolors=[TC[int(t)] for t in p.team], linewidths=2)
    ax.set_xlabel("median R"); ax.set_ylabel("median B"); ax.set_title("Jersey colour per track (edge = team)")
    return fig


def trajectories(df, metric, team=None):
    L, W = extent(df, metric); fig, ax = plt.subplots(figsize=(10, 6.5)); draw_pitch(ax, metric, L, W)
    pl = df[(df.cls == "player") & (df.track_id >= 0)]
    if team is not None:
        pl = pl[pl.team == team]
    for _, g in pl.groupby("track_id"):
        ax.plot(g.px, g.py, color=TC[int(g.team.iloc[0])], alpha=.6, lw=1)
    ax.set_title("Player trajectories" + (f" - team {team}" if team is not None else "")); return fig


def ball_path(df, metric):
    L, W = extent(df, metric); fig, ax = plt.subplots(figsize=(10, 6.5)); draw_pitch(ax, metric, L, W)
    b = df[df.cls == "ball"].sort_values("conf", ascending=False).drop_duplicates("frame").sort_values("frame")
    ax.plot(b.px, b.py, color="w", lw=.6, alpha=.5)
    sc = ax.scatter(b.px, b.py, c=b.frame, cmap="plasma", s=12); fig.colorbar(sc, label="frame")
    ax.set_title("Ball trajectory"); return fig


def speed_distribution(stats, tracks, metric):
    k, u = (3.6, "km/h") if metric else (1, "px/s")
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.5))
    for t in (0, 1):
        s = tracks[tracks.team == t].speed.dropna() * k
        if len(s):
            a.hist(s, bins=40, alpha=.6, color=TC[t], label=f"team {t}", density=True)
    a.set_xlabel(f"speed ({u})"); a.legend(); a.set_title("Speed distribution")
    b.boxplot([stats[stats.team == t].distance.dropna() for t in (0, 1)])
    b.set_xticklabels(["team 0", "team 1"])
    b.set_title("Distance per player (" + ("m" if metric else "px") + ")"); return fig


def top_players(stats, n=10, metric=True):
    s = stats.head(n).iloc[::-1]; fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh("#" + s.track_id.astype(str), s.distance, color=[TC[int(t)] for t in s.team])
    ax.set_title("Top players by distance"); ax.set_xlabel("m" if metric else "px"); return fig


def cumulative_distance(tracks):
    c = tracks[tracks.team >= 0].groupby(["team", "frame"]).dist.sum().groupby(level=0).cumsum()
    fig, ax = plt.subplots(figsize=(10, 4))
    for t in (0, 1):
        if t in c.index.get_level_values(0):
            ax.plot(c[t].index, c[t].values, color=TC[t], label=f"team {t}")
    ax.set_title("Cumulative team distance"); ax.set_xlabel("frame"); ax.legend(); return fig


def possession_plot(poss, win=250):
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1, 2]})
    if poss.empty:
        a.text(.5, .5, "No possession data", ha="center"); return fig
    sh = poss.team.value_counts().sort_index()
    a.pie(sh, labels=[f"team {i}" for i in sh.index], colors=[TC[i] for i in sh.index], autopct="%1.0f%%")
    s = poss.sort_values("frame").set_index("frame").team.eq(0).astype(float).rolling(win, min_periods=1).mean() * 100
    b.plot(s.index, s, color=TC[0]); b.axhline(50, color="k", ls="--"); b.set_ylim(0, 100)
    b.set_title(f"Team 0 possession % (rolling {win} samples)"); return fig


def pass_network(df, passes, team, metric):
    L, W = extent(df, metric); fig, ax = plt.subplots(figsize=(10, 6.5)); draw_pitch(ax, metric, L, W)
    pos = df[(df.cls == "player") & (df.team == team)].groupby("track_id")[["px", "py"]].mean()
    e = passes if passes.empty else passes[(passes.type == "pass") & (passes.team == team)]
    if len(e):
        for (a, b), n in e.groupby([e.prev_player.astype(int), e.track_id.astype(int)]).size().items():
            if a in pos.index and b in pos.index:
                ax.plot([pos.px[a], pos.px[b]], [pos.py[a], pos.py[b]], color="w", lw=1 + 2 * n, alpha=.7)
    ax.scatter(pos.px, pos.py, s=300, c=TC[team], edgecolors="w", zorder=3)
    for t, r in pos.iterrows():
        ax.text(r.px, r.py, str(t), ha="center", va="center", color="w", fontsize=8, zorder=4)
    ax.set_title(f"Pass network - team {team}"); return fig


def voronoi_grid(df, metric, n=4):
    L, W = extent(df, metric); fr = sorted(df.frame.unique()); picks = fr[::max(len(fr) // n, 1)][:n]
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, f in zip(axs.ravel(), picks):
        g = df[(df.frame == f) & (df.cls == "player") & (df.team >= 0)]
        owner, p0 = space_control(g, L, W)
        if owner is None:
            continue
        ax.axis("on")
        ax.imshow(owner, origin="lower", extent=[0, L, 0, W], aspect="auto", alpha=.7, vmin=0, vmax=1,
                  cmap=ListedColormap(["#ff9999", "#9999ff"]))
        for t in (0, 1):
            s = g[g.team == t]; ax.scatter(s.px, s.py, c=TC[t], edgecolors="k")
        if not metric:
            ax.invert_yaxis()
        ax.set_title(f"frame {f}: team 0 controls {p0:.0f}%")
    fig.tight_layout(); return fig


def shape_plot(shape):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    if shape.empty:
        return fig
    for ax, k in zip(axs, ("width", "depth", "area")):
        for t in (0, 1):
            s = shape[shape.team == t]; ax.plot(s.frame, s[k], color=TC[t], label=f"team {t}")
        ax.set_title(f"team {k}"); ax.legend()
    return fig


def empty_fig(msg):
    fig, ax = plt.subplots(figsize=(8, 2.5)); ax.axis("off")
    ax.text(.5, .5, msg, ha="center", va="center", fontsize=11, color="#555", wrap=True); return fig


def calib_image(first, corners):
    img = cv2.cvtColor(first.copy(), cv2.COLOR_BGR2RGB); k = img.shape[1] / 1280
    if corners:
        cv2.polylines(img, [np.int32(corners)], True, (255, 255, 0), max(3, int(4 * k)))
        for (x, y), n in zip(corners, ("TL", "TR", "BR", "BL")):
            cv2.putText(img, n, (int(x) + 10, int(y) + int(40 * k)), 0, 1.2 * k, (255, 255, 0), max(2, int(3 * k)))
    return cv2.resize(img, None, fx=1 / k, fy=1 / k) if k > 1 else img


def speed_profile(tracks, tid, metric):
    t = tracks[tracks.track_id == tid]; k, u = (3.6, "km/h") if metric else (1, "px/s")
    fig, ax = plt.subplots(figsize=(8, 3.5)); ax.plot(t.frame, t.speed * k, lw=1)
    ax.set_title(f"Speed - track #{tid}"); ax.set_ylabel(u); ax.set_xlabel("frame"); return fig


def space_timeline(space):
    if space.empty:
        return empty_fig("Not enough frames with both teams")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(space.index, space["team0_%"], color=TC[0], label="team 0"); ax.plot(space.index, space["team1_%"], color=TC[1], label="team 1")
    ax.set_ylim(0, 100); ax.set_title("Space control (%)"); ax.set_xlabel("frame"); ax.legend(); return fig


def pressure_plot(press):
    if press.empty:
        return empty_fig("No ball-carrier frames to measure pressure")
    m = press.groupby("team").opponents_near.mean(); fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([f"team {t}" for t in m.index], m.values, color=[TC[int(t)] for t in m.index])
    ax.set_title("Avg opponents near the ball carrier"); return fig


def metrics_bar(m):
    fig, ax = plt.subplots(figsize=(7, 3.5)); ks = ["precision", "recall", "f1", "mota"]
    bars = ax.bar(ks, [max(m[k], 0) for k in ks], color="seagreen"); ax.set_ylim(0, 1.05)
    for b, k in zip(bars, ks):
        ax.text(b.get_x() + b.get_width() / 2, max(m[k], 0) + .02, f"{m[k]:.2f}", ha="center")
    ax.set_title("Tracking accuracy vs ground truth"); return fig
