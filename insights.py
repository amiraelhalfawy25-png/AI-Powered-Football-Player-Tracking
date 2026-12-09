"""Auto-generated, data-driven explanations + KPI cards (everything computed from the analysed video)."""
import pandas as pd
from .viz_plotly import lbl


def _fe(res): return res["fps"] / res["stride"]


def kpi_html(res):
    d, st, m, cal = res["df"], res["stats"], res["metric"], res["calib"]
    nf = d.frame.nunique(); secs = nf / _fe(res); ball = d[d.cls == "ball"].frame.nunique() / max(nf, 1)
    poss, pas = res["poss"], res["passes"]
    sh = poss.team.value_counts(normalize=True).mul(100) if len(poss) else pd.Series(dtype=float)
    n_pass = int((pas.type == "pass").sum()) if len(pas) else 0
    bar = (f"<div class='posbar'><div class='p0' style='width:{sh.get(0, 0):.0f}%'>{sh.get(0, 0):.0f}%</div>"
           f"<div class='p1' style='width:{sh.get(1, 0):.0f}%'>{sh.get(1, 0):.0f}%</div></div>") if len(sh) else "<small>no possession data</small>"
    state = "ok" if cal["ok"] else ("bad" if cal["ok"] is False else "na")
    card = lambda ic, v, t, extra="": f"<div class='kpi'><div class='ic'>{ic}</div><div class='v'>{v}</div><div class='t'>{t}</div>{extra}</div>"
    return ("<div class='kpis'>" + card("👥", len(st), "players tracked") + card("⏱", f"{secs:.0f}s", f"{nf} frames analysed")
            + card("🎯", f"{ball:.0%}", "ball visibility") + card("🔁", n_pass, "passes detected")
            + card("⚽", "Possession", "Team 0 vs Team 1", bar)
            + card("📐", "Metres" if m else "Pixels", cal["msg"], "") .replace("class='kpi'", f"class='kpi {state}'") + "</div>")


def _longest_spell(poss, fps):
    p = poss.sort_values("frame"); run = (p.team != p.team.shift()).cumsum()
    g = p.groupby(run).agg(team=("team", "first"), a=("frame", "min"), b=("frame", "max"))
    r = g.loc[(g.b - g.a).idxmax()]; return int(r.team), (r.b - r.a) / fps


def insights(res):
    s, m, fe = res["stats"], res["metric"], _fe(res); u = "m" if m else "px"; su = "km/h" if m else "px/s"
    spd = "max_speed_kmh" if m else "max_speed"; out = {}
    row = lambda r: lbl(r.team, r.track_id)
    L = ["💡 **What this shows:** distance and speed of each tracked player (smoothed positions; impossible speeds are discarded)."]
    if s.distance.notna().any():
        a = s.loc[s.distance.idxmax()]; L.append(f"🏃 **{row(a)}** covered the most ground: **{a.distance:.0f} {u}** in {a.frames / fe:.0f}s tracked.")
    if s[spd].notna().any():
        a = s.loc[s[spd].idxmax()]; L.append(f"⚡ Top speed: **{row(a)}** at **{a[spd]:.1f} {su}**.")
    if m and s.sprint_dist.max() >= 1:
        a = s.loc[s.sprint_dist.idxmax()]; L.append(f"🔥 Most sprinting (>25 km/h): **{row(a)}** with {a.sprint_dist:.0f} m.")
    L.append("_Totals only cover the time each player was followed by the tracker._"); out["players"] = "\n\n".join(L)

    g = s[s.team >= 0].groupby("team").distance.mean(); L = ["💡 **What this shows:** workload of each team, using the *average per player* (fair even if the tracker lost someone)."]
    if len(g) == 2:
        hi, lo = (0, 1) if g[0] >= g[1] else (1, 0)
        L.append(f"📊 **Team {hi}** ran **{(g[hi] / max(g[lo], 1e-9) - 1) * 100:.0f}% more** per player ({g[hi]:.0f} vs {g[lo]:.0f} {u}).")
    elif len(g) == 1:
        L.append("Only one team was identified - team colours may be too similar.")
    out["teams"] = "\n\n".join(L)

    poss, pas, L = res["poss"], res["passes"], ["💡 **What this shows:** who has the ball (nearest player within the possession radius). _An estimate, not official stats._"]
    if len(poss):
        sh = poss.team.value_counts(normalize=True).mul(100)
        L.append("⚽ Possession: " + " · ".join(f"**Team {t}: {v:.0f}%**" for t, v in sh.items()) + ".")
        t, sec = _longest_spell(poss, res["fps"]); L.append(f"⏳ Longest spell: **Team {t}** (~{sec:.1f}s).")
    if len(pas):
        c = pas.groupby(["team", "type"]).size()
        L.append("🔁 " + " · ".join(f"Team {t}: **{c.get((t, 'pass'), 0)}** passes / {c.get((t, 'turnover'), 0)} turnovers" for t in (0, 1)))
    else:
        L.append("No passes detected in this clip (the ball may be hard to see).")
    out["possession"] = "\n\n".join(L)

    L = ["💡 **What this shows:** Voronoi space control (area closer to each team), team width/depth, and pressure on the ball carrier."]
    if len(res["space"]):
        a = res["space"].mean(); L.append(f"🗺 Average space control: **Team 0 {a['team0_%']:.0f}%** vs **Team 1 {a['team1_%']:.0f}%**.")
    if len(res["shape"]):
        a = res["shape"].groupby("team")[["width", "depth"]].mean()
        L.append("↔ Average shape: " + " · ".join(f"**Team {t}** {r.width:.0f}×{r.depth:.0f} {u} (width×depth)" for t, r in a.iterrows()))
    if len(res["press"]):
        a = res["press"].groupby("team").opponents_near.mean()
        L.append("🎯 Pressure faced: " + " · ".join(f"Team {t}: {v:.1f} opponents nearby" for t, v in a.items()))
    out["tactics"] = "\n\n".join(L)
    return out
