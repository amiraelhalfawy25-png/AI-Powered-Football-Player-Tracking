"""Interactive Plotly charts for the GUI (dark theme, transparent background)."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter
from .tactics import space_control

C0, C1, CU = "#ff4d5e", "#3b9cff", "#9aa4b2"
TCOL = {0: C0, 1: C1, -1: CU}; TNAME = {0: "Team 0", 1: "Team 1", -1: "Unknown"}


def lbl(t, i):
    return f"{'T%d' % int(t) if t >= 0 else '?'}-#{int(i)}"


def _base(fig, title="", h=440):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
                      title=dict(text=title, x=.02, font=dict(size=16)), margin=dict(l=45, r=20, t=55, b=45),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
                      hoverlabel=dict(bgcolor="#0b1f17"))
    return fig


def empty(msg):
    f = go.Figure(); f.add_annotation(text=msg, showarrow=False, font=dict(size=14, color="#9aa4b2"))
    f.update_xaxes(visible=False); f.update_yaxes(visible=False); return _base(f, "", 220)


def _pitch(fig, metric, L, W, h=520):
    _base(fig, fig.layout.title.text or "", h); fig.update_layout(plot_bgcolor="#0f3d24")
    line = dict(color="rgba(255,255,255,.55)", width=1.5)
    if metric:
        sh = [dict(type="rect", x0=0, y0=0, x1=L, y1=W, line=line), dict(type="line", x0=L / 2, y0=0, x1=L / 2, y1=W, line=line),
              dict(type="circle", x0=L / 2 - 9.15, y0=W / 2 - 9.15, x1=L / 2 + 9.15, y1=W / 2 + 9.15, line=line)]
        sh += [dict(type="rect", x0=a, y0=W / 2 - 20.16, x1=b, y1=W / 2 + 20.16, line=line) for a, b in ((0, 16.5), (L - 16.5, L))]
        fig.update_layout(shapes=sh)
    fig.update_xaxes(range=[0, L], showgrid=False, zeroline=False, constrain="domain", title="x (m)" if metric else "x (px)")
    fig.update_yaxes(range=[0, W] if metric else [W, 0], showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1, constrain="domain",
                     title="y (m)" if metric else "y (px)")
    return fig


def heatmap(sub, metric, L, W, title="Heatmap", bins=(52, 34)):
    fig = go.Figure(); fig.update_layout(title_text=title)
    if len(sub) > 5:
        h, xe, ye = np.histogram2d(sub.px, sub.py, bins=bins, range=[[0, L], [0, W]]); h = gaussian_filter(h, 1.2)
        fig.add_trace(go.Heatmap(z=h.T, x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2, zsmooth="best", showscale=False,
                                 colorscale=[[0, "rgba(255,255,0,0)"], [.25, "rgba(255,210,0,.55)"], [.6, "rgba(255,90,0,.85)"], [1, "rgba(220,0,40,.95)"]],
                                 hovertemplate="x %{x:.0f}, y %{y:.0f}<extra></extra>"))
    return _pitch(fig, metric, L, W)


def trajectories(df, metric, L, W, team=None):
    fig = go.Figure(); fig.update_layout(title_text="Player trajectories (hover for player id)")
    pl = df[(df.cls == "player") & (df.track_id >= 0)]
    if team is not None:
        pl = pl[pl.team == team]
    for tid, g in pl.groupby("track_id"):
        g = g.iloc[::max(len(g) // 500, 1)]; t = int(g.team.iloc[0]); n = lbl(t, tid)
        fig.add_trace(go.Scatter(x=g.px, y=g.py, mode="lines", line=dict(color=TCOL[t], width=2), opacity=.8, name=n,
                                 showlegend=False, hovertemplate=n + "<br>x %{x:.1f}, y %{y:.1f}<extra></extra>"))
    return _pitch(fig, metric, L, W)


def replay(df, metric, L, W, fps, max_frames=120):
    pl = {f: g for f, g in df[df.cls == "player"].groupby("frame")}
    ball = df[df.cls == "ball"].sort_values("conf", ascending=False).drop_duplicates("frame").set_index("frame")
    fr = sorted(pl); fr = fr[::max(len(fr) // max_frames, 1)]

    def traces(f):
        out = []
        for t in (0, 1, -1):
            g = pl[f][pl[f].team == t]
            out.append(go.Scatter(x=g.px, y=g.py, mode="markers+text", name=TNAME[t], text=g.track_id.astype(int).astype(str),
                                  textfont=dict(size=9, color="white"), marker=dict(size=20, color=TCOL[t], line=dict(color="white", width=1.5)),
                                  hovertemplate=TNAME[t] + " #%{text}<extra></extra>"))
        b = ball.loc[[f]] if f in ball.index else ball.iloc[0:0]
        out.append(go.Scatter(x=b.px, y=b.py, mode="markers", name="Ball", marker=dict(size=11, color="#ffe14d", line=dict(color="black", width=1.5))))
        return out
    fig = go.Figure(data=traces(fr[0]), frames=[go.Frame(data=traces(f), name=str(f)) for f in fr])
    anim = lambda a: dict(frame=dict(duration=a, redraw=True), transition=dict(duration=0))
    fig.update_layout(
        title_text="Match replay on the pitch ▶ press play or drag the slider",
        updatemenus=[dict(type="buttons", x=.02, y=-.12, showactive=False, buttons=[
            dict(label="▶ Play", method="animate", args=[None, dict(**anim(120), fromcurrent=True)]),
            dict(label="⏸ Pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
        sliders=[dict(x=.15, len=.83, y=-.08, currentvalue=dict(prefix="time: "),
                      steps=[dict(method="animate", label=f"{f / fps:.1f}s", args=[[str(f)], dict(mode="immediate", **anim(0))]) for f in fr])])
    return _pitch(fig, metric, L, W, 580)


def voronoi(df, metric, L, W, fps, n=25):
    pl = {f: g[g.team >= 0] for f, g in df[df.cls == "player"].groupby("frame")}
    fr = [f for f in sorted(pl) if pl[f].team.nunique() == 2]; fr = fr[::max(len(fr) // n, 1)]
    if not fr:
        return empty("Both teams are needed for space control")
    xs, ys = np.linspace(0, L, 52), np.linspace(0, W, 34); info = {}

    def traces(f):
        g = pl[f]; owner, p0 = space_control(g, L, W, (34, 52)); info[f] = p0
        out = [go.Heatmap(z=owner, x=xs, y=ys, zmin=0, zmax=1, showscale=False, hoverinfo="skip",
                          colorscale=[[0, "rgba(255,77,94,.35)"], [1, "rgba(59,156,255,.35)"]])]
        out += [go.Scatter(x=g[g.team == t].px, y=g[g.team == t].py, mode="markers", name=TNAME[t],
                           marker=dict(size=13, color=TCOL[t], line=dict(color="white", width=1.5))) for t in (0, 1)]
        return out
    frames = [go.Frame(data=traces(f), name=str(f)) for f in fr]
    fig = go.Figure(data=frames[0].data, frames=frames)
    fig.update_layout(title_text="Space control (Voronoi): area closest to each team",
                      sliders=[dict(x=.05, len=.9, y=-.08, currentvalue=dict(prefix="time: "), steps=[
                          dict(method="animate", label=f"{f / fps:.1f}s · T0 {info[f]:.0f}%",
                               args=[[str(f)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for f in fr])])
    return _pitch(fig, metric, L, W, 540)


def rank(stats, col, label, n=10):
    s = stats.dropna(subset=[col]).nlargest(n, col).iloc[::-1]
    fig = go.Figure(go.Bar(x=s[col], y=[lbl(t, i) for t, i in zip(s.team, s.track_id)], orientation="h",
                           marker_color=[TCOL[int(t)] for t in s.team], hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
    return _base(fig, f"Top {len(s)} players - {label}", 420)


def speed_hist(tracks, metric):
    fig, k = go.Figure(), (3.6 if metric else 1)
    for t in (0, 1):
        s = tracks[tracks.team == t].speed.dropna() * k
        if len(s):
            fig.add_trace(go.Histogram(x=s, name=TNAME[t], marker_color=TCOL[t], opacity=.65, nbinsx=40, histnorm="probability density"))
    fig.update_layout(barmode="overlay"); fig.update_xaxes(title="km/h" if metric else "px/s")
    if metric:
        fig.add_vline(x=25, line_dash="dot", line_color="#ffe14d", annotation_text="sprint 25 km/h")
    return _base(fig, "Speed distribution", 420)


def cumulative(tracks, fps):
    c = tracks[tracks.team >= 0].groupby(["team", "frame"]).dist.sum().groupby(level=0).cumsum(); fig = go.Figure()
    for t in (0, 1):
        if t in c.index.get_level_values(0):
            fig.add_trace(go.Scatter(x=c[t].index / fps, y=c[t].values, name=TNAME[t], line=dict(color=TCOL[t], width=3)))
    fig.update_xaxes(title="time (s)"); return _base(fig, "Cumulative team distance", 380)


def speed_profile(tracks, tid, metric, fps):
    t = tracks[tracks.track_id == tid]; k = 3.6 if metric else 1
    fig = go.Figure(go.Scatter(x=t.frame / fps, y=t.speed * k, line=dict(color="#34d399", width=2), fill="tozeroy"))
    fig.update_xaxes(title="time (s)"); fig.update_yaxes(title="km/h" if metric else "px/s"); return _base(fig, f"Speed profile - track #{tid}", 340)


def possession_fig(poss, fps, win=250):
    sh = poss.team.value_counts().sort_index()
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "domain"}, {"type": "xy"}]], column_widths=[.32, .68])
    fig.add_trace(go.Pie(labels=[TNAME[i] for i in sh.index], values=sh.values, hole=.55, marker=dict(colors=[TCOL[i] for i in sh.index])), 1, 1)
    s = poss.sort_values("frame").set_index("frame").team.eq(0).astype(float).rolling(win, min_periods=1).mean() * 100
    fig.add_trace(go.Scatter(x=s.index / fps, y=s.values, name="Team 0 %", line=dict(color=C0, width=3), fill="tozeroy"), 1, 2)
    fig.add_shape(type="line", xref="x domain", yref="y", x0=0, x1=1, y0=50, y1=50, line=dict(color="white", dash="dot", width=1))
    fig.update_yaxes(range=[0, 100], col=2)
    fig.update_xaxes(title="time (s)", col=2); return _base(fig, "Ball possession (nearest player to the ball)", 380)


def pass_network(df, passes, team, metric, L, W):
    fig = go.Figure(); fig.update_layout(title_text=f"Pass network - {TNAME[team]}")
    pos = df[(df.cls == "player") & (df.team == team)].groupby("track_id")[["px", "py"]].mean()
    e = passes if passes.empty else passes[(passes.type == "pass") & (passes.team == team)]
    if len(e):
        for (a, b), n in e.groupby([e.prev_player.astype(int), e.track_id.astype(int)]).size().items():
            if a in pos.index and b in pos.index:
                fig.add_trace(go.Scatter(x=[pos.px[a], pos.px[b]], y=[pos.py[a], pos.py[b]], mode="lines", showlegend=False,
                                         line=dict(color="rgba(255,255,255,.75)", width=1 + 2 * n), hovertemplate=f"#{a} → #{b}: {n} pass(es)<extra></extra>"))
    fig.add_trace(go.Scatter(x=pos.px, y=pos.py, mode="markers+text", text=[str(i) for i in pos.index], showlegend=False,
                             marker=dict(size=24, color=TCOL[team], line=dict(color="white", width=2)), textfont=dict(color="white")))
    return _pitch(fig, metric, L, W)


def space_fig(space, fps):
    if space.empty:
        return empty("Not enough frames with both teams")
    fig = go.Figure()
    for t, col in ((0, "team0_%"), (1, "team1_%")):
        fig.add_trace(go.Scatter(x=space.index / fps, y=space[col], name=TNAME[t], stackgroup="one", line=dict(color=TCOL[t])))
    fig.update_xaxes(title="time (s)"); fig.update_yaxes(title="% of pitch", range=[0, 100]); return _base(fig, "Space control over time", 360)


def shape_fig(shape, fps):
    if shape.empty:
        return empty("Not enough frames with both teams")
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Width", "Depth", "Hull area"))
    for j, k in enumerate(("width", "depth", "area"), 1):
        for t in (0, 1):
            s = shape[shape.team == t]; fig.add_trace(go.Scatter(x=s.frame / fps, y=s[k], name=TNAME[t], line=dict(color=TCOL[t]), showlegend=j == 1), 1, j)
    return _base(fig, "Team shape", 340)


def pressure_fig(press):
    if press.empty:
        return empty("No ball-carrier frames to measure pressure")
    m = press.groupby("team").opponents_near.mean()
    return _base(go.Figure(go.Bar(x=[TNAME[t] for t in m.index], y=m.values, marker_color=[TCOL[t] for t in m.index])), "Avg opponents near the ball carrier", 340)


def metrics_fig(m):
    ks = ["precision", "recall", "f1", "mota"]; v = [max(m[k], 0) for k in ks]
    fig = go.Figure(go.Bar(x=[k.upper() for k in ks], y=v, text=[f"{m[k]:.2f}" for k in ks], textposition="outside", marker_color="#34d399"))
    fig.update_yaxes(range=[0, 1.1]); return _base(fig, "Accuracy vs ground truth", 360)
