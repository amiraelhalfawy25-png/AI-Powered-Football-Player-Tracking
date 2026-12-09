"""One-click PDF match report (matplotlib PdfPages, no extra dependency)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from . import analytics, tactics


def _table(ax, df, title):
    ax.axis("off"); ax.set_title(title, fontsize=12, loc="left")
    t = ax.table(cellText=df.round(1).values, colLabels=list(df.columns), loc="upper center")
    t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.3)


def build_report(path, res):
    df, stats, poss, passes, metric = res["df"], res["stats"], res["poss"], res["passes"], res["metric"]
    unit = "m" if metric else "px"
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.suptitle("Match Analysis Report", fontsize=18)
        ax = fig.add_axes([0.08, 0.62, 0.84, 0.3]); ax.axis("off")
        pc = poss.team.value_counts(normalize=True).mul(100).round(1).to_dict() if len(poss) else {}
        n_pass = int((passes.type == "pass").sum()) if len(passes) else 0
        ax.text(0, 1, f"Frames: {df.frame.nunique()}   Players tracked: {len(stats)}   Unit: {unit}\n"
                      f"Possession % (team: share): {pc}\nPasses: {n_pass}   "
                      f"Turnovers: {len(passes) - n_pass}", va="top", fontsize=11)
        ts = stats[stats.team >= 0].groupby("team").agg(
            players=("track_id", "count"), distance=("distance", "sum"), sprint=("sprint_dist", "sum")).reset_index()
        _table(fig.add_axes([0.08, 0.35, 0.84, 0.2]), ts, f"Team workload ({unit})")
        pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        top = stats.head(15)[["track_id", "team", "frames", "distance", "avg_speed", "max_speed"]]
        _table(fig.add_axes([0.08, 0.5, 0.84, 0.42]), top, f"Top 15 players by distance ({unit})")
        pdf.savefig(fig); plt.close(fig)

        for t in (0, 1):
            sub = df[(df.cls == "player") & (df.team == t)]
            if len(sub) > 5:
                f = analytics.heatmap_fig(sub, metric); f.suptitle(f"Team {t} heatmap")
                pdf.savefig(f); plt.close(f)
        frames = sorted(df.frame.unique())
        f, _ = tactics.space_control_fig(df, frames[len(frames) // 2], metric)
        pdf.savefig(f); plt.close(f)
    return path
