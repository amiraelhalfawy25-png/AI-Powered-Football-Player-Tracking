"""Gradio GUI - dark football theme, interactive Plotly charts, auto-generated insights.
Everything shown is computed from the analysed video."""
import os, re, tempfile, urllib.parse, zipfile
import cv2
import numpy as np
import pandas as pd
import gradio as gr
from . import analytics, evaluation, insights as ins, pipeline, render, report, tactics, viz_plotly as vp
from .viz import calib_image

_lbl = vp.lbl
NOOP = getattr(gr, "skip", None) or gr.update

_SVG = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1050 680' preserveAspectRatio='xMidYMid slice'>"
        "<g fill='none' stroke='white' stroke-opacity='.07' stroke-width='3'><rect x='20' y='20' width='1010' height='640'/>"
        "<line x1='525' y1='20' x2='525' y2='660'/><circle cx='525' cy='340' r='91'/><rect x='20' y='138' width='165' height='404'/>"
        "<rect x='865' y='138' width='165' height='404'/><circle cx='525' cy='340' r='4'/></g></svg>")
BG = "url(\"data:image/svg+xml," + urllib.parse.quote(_SVG) + "\")"

CSS = """
:root, .dark, .gradio-container { color-scheme: dark;
 --body-background-fill: transparent; --background-fill-primary: rgba(10,28,21,.78); --background-fill-secondary: rgba(255,255,255,.05);
 --block-background-fill: rgba(10,28,21,.70); --block-border-color: rgba(52,211,153,.18); --border-color-primary: rgba(52,211,153,.18);
 --body-text-color: #e8f3ec; --body-text-color-subdued: #9db8a9; --block-label-background-fill: rgba(16,185,129,.16);
 --block-label-text-color: #6ee7b7; --block-title-text-color: #d7efe2; --input-background-fill: rgba(255,255,255,.07);
 --button-primary-background-fill: linear-gradient(135deg,#10b981,#059669); --button-primary-background-fill-hover: linear-gradient(135deg,#34d399,#10b981);
 --button-primary-text-color: #04130c; --color-accent-soft: rgba(16,185,129,.2); --table-even-background-fill: rgba(255,255,255,.03);
 --table-odd-background-fill: rgba(255,255,255,.07); --shadow-drop-lg: 0 10px 30px rgba(0,0,0,.35); }
.gradio-container { background: BGSVG center/cover fixed no-repeat,
  radial-gradient(circle at 15% 0%, rgba(16,185,129,.28), transparent 40%), radial-gradient(circle at 92% 8%, rgba(59,130,246,.25), transparent 36%),
  repeating-linear-gradient(90deg, rgba(255,255,255,.03) 0 90px, rgba(0,0,0,0) 90px 180px),
  linear-gradient(160deg,#04130c 0%,#08201a 48%,#0b1a2e 100%) fixed !important; max-width: 1400px !important; }
.hero { padding: 26px 30px; border-radius: 22px; margin-bottom: 14px; position: relative; overflow: hidden;
  background: linear-gradient(120deg, rgba(16,185,129,.28), rgba(59,130,246,.22)); border: 1px solid rgba(110,231,183,.3); box-shadow: 0 12px 40px rgba(0,0,0,.4); }
.hero h1 { margin: 0; font-size: 2.1rem; font-weight: 800; background: linear-gradient(90deg,#fff,#6ee7b7 55%,#7dd3fc); -webkit-background-clip: text; color: transparent; }
.hero p { margin: 6px 0 14px; color: #bfe3d0; }
.hero .ball { position: absolute; right: 28px; top: 14px; font-size: 3.4rem; animation: roll 4s ease-in-out infinite; }
@keyframes roll { 0%,100% { transform: translateX(0) rotate(0); } 50% { transform: translateX(-46px) rotate(-300deg); } }
.chip { display: inline-block; margin: 3px 6px 3px 0; padding: 5px 13px; border-radius: 999px; font-size: .82rem; font-weight: 600;
  background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.16); }
.welcome { padding: 22px 26px; border-radius: 18px; background: rgba(10,28,21,.7); border: 1px dashed rgba(110,231,183,.4); line-height: 1.8; }
.welcome h3 { margin-top: 0; color: #6ee7b7; } .welcome li b { color: #7dd3fc; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 4px 0 10px; }
.kpi { padding: 14px 16px; border-radius: 16px; background: linear-gradient(160deg, rgba(16,185,129,.18), rgba(255,255,255,.04));
  border: 1px solid rgba(110,231,183,.25); box-shadow: 0 6px 20px rgba(0,0,0,.3); transition: transform .2s; }
.kpi:hover { transform: translateY(-3px); } .kpi .ic { font-size: 1.4rem; } .kpi .v { font-size: 1.7rem; font-weight: 800; color: #fff; }
.kpi .t { font-size: .78rem; color: #a9cdb9; } .kpi.ok { border-color: #34d399; } .kpi.bad { border-color: #f87171; background: rgba(248,113,113,.14); }
.posbar { display: flex; height: 22px; border-radius: 11px; overflow: hidden; margin-top: 8px; font-size: .74rem; font-weight: 700; }
.posbar .p0 { background: #ff4d5e; padding-left: 8px; } .posbar .p1 { background: #3b9cff; padding-right: 8px; text-align: right; flex-grow: 1; }
.insight { padding: 4px 18px; border-radius: 14px; border-left: 4px solid #34d399; background: rgba(52,211,153,.09); }
button[role="tab"] { font-weight: 700 !important; border-radius: 12px 12px 0 0 !important; }
button[role="tab"][aria-selected="true"] { color: #6ee7b7 !important; border-bottom: 3px solid #34d399 !important; }
button.primary { font-weight: 800 !important; letter-spacing: .3px; box-shadow: 0 8px 22px rgba(16,185,129,.4) !important; }
footer { display: none !important; }
""".replace("BGSVG", BG)

HERO = """<div class='hero'><div class='ball'>⚽</div><h1>AI Football Player Tracking &amp; Analytics</h1>
<p>Upload a raw match video — detection, tracking, teams, pitch mapping and tactics are computed for you.</p>
<span class='chip'>🎯 Detect</span><span class='chip'>🧭 Track</span><span class='chip'>👕 Teams</span><span class='chip'>📐 Pitch map</span><span class='chip'>📊 Analytics</span><span class='chip'>🧠 Insights</span></div>"""
WELCOME = """<div class='welcome'><h3>How it works</h3><ol><li><b>Upload</b> a raw match video (or pick a clip from the dataset). Analysis starts automatically.</li>
<li>Check the <b>pitch calibration</b> box — the yellow outline must cover the pitch.</li>
<li>Explore the tabs: <b>Players</b>, <b>Teams</b>, <b>Possession</b>, <b>Tactics</b> — every chart is interactive (hover, zoom, play).</li>
<li>Upload the <b>annotation CSV</b> to measure real accuracy (Precision / Recall / MOTA).</li></ol>
<small>Tip: start with 200–300 frames; raise “Max frames” in Settings for longer analysis.</small></div>"""

def players_table(res):
    s, metric, fe = res["stats"], res["metric"], res["fps"] / res["stride"]
    t = pd.DataFrame({"Player": [_lbl(a, b) for a, b in zip(s.team, s.track_id)], "Time tracked (s)": (s.frames / fe).values})
    if metric:
        t["Distance (m)"], t["Avg speed (km/h)"] = s.distance.values, s.avg_speed_kmh.values
        t["Max speed (km/h)"], t["Sprint distance (m)"] = s.max_speed_kmh.values, s.sprint_dist.values
    else:
        t["Distance (px)"], t["Avg speed (px/s)"], t["Max speed (px/s)"] = s.distance.values, s.avg_speed.values, s.max_speed.values
    return t.round(1)


def team_table(res):
    s, poss, pas, press = res["stats"], res["poss"], res["passes"], res["press"]
    u = "m" if res["metric"] else "px"
    share = poss.team.value_counts(normalize=True).mul(100) if len(poss) else pd.Series(dtype=float)
    pr = press.groupby("team").opponents_near.mean() if len(press) else pd.Series(dtype=float)
    rows = []
    for t in (0, 1):
        x = s[s.team == t]
        if x.empty:
            continue
        n_pass = int(((pas.team == t) & (pas.type == "pass")).sum()) if len(pas) else 0
        rows.append({"Team": f"Team {t}", "Players": len(x), f"Total distance ({u})": x.distance.sum(),
                     f"Avg per player ({u})": x.distance.mean(), f"Sprint distance ({u})": x.sprint_dist.sum(),
                     "Possession (%)": share.get(t, np.nan), "Passes": n_pass, "Avg pressure faced": pr.get(t, np.nan)})
    return pd.DataFrame(rows).round(1)


def events_table(res):
    p = res["passes"]
    if p.empty:
        return pd.DataFrame(columns=["Time (s)", "Event", "Team", "From", "To"])
    return pd.DataFrame({"Time (s)": (p.frame / res["fps"]).round(1).values, "Event": p.type.values,
                         "Team": p.team.astype(int).values, "From": [f"#{int(x)}" for x in p.prev_player],
                         "To": [f"#{int(x)}" for x in p.track_id]})


def eval_outputs(res, gt_file):
    if not gt_file:
        return (pd.DataFrame({"Info": ["Upload the annotation CSV to get real accuracy numbers."]}),
                vp.empty("No ground truth uploaded"))
    gt = evaluation.load_soccertrack_gt(getattr(gt_file, "name", gt_file))
    m = evaluation.evaluate(res["df"], gt, res["stride"])
    names = ["Precision", "Recall", "F1", "MOTA", "ID switches", "TP", "FP", "FN"]
    vals = [m["precision"], m["recall"], m["f1"], m["mota"], m["id_switches"], m["tp"], m["fp"], m["fn"]]
    return pd.DataFrame({"Metric": names, "Value": pd.Series([round(v, 3) if isinstance(v, float) else int(v) for v in vals], dtype=object)}), vp.metrics_fig(m)


def export_zip(res, tables):
    d = tempfile.mkdtemp(); files = []
    for name, t in tables.items():
        files.append(f"{d}/{name}.csv"); t.to_csv(files[-1], index=False)
    files.append(f"{d}/detections.csv"); res["df"].drop(columns=["r", "g", "b"], errors="ignore").to_csv(files[-1], index=False)
    try:
        files.append(report.build_report(f"{d}/match_report.pdf", res))
    except Exception as e:
        files.append(f"{d}/report_error.txt"); open(files[-1], "w").write(str(e))
    z = f"{d}/results.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in files:
            zf.write(f, os.path.basename(f))
    return z



RANK = {True: {"Distance (m)": "distance", "Top speed (km/h)": "max_speed_kmh", "Avg speed (km/h)": "avg_speed_kmh", "Sprint distance (m)": "sprint_dist"},
        False: {"Distance (px)": "distance", "Top speed (px/s)": "max_speed", "Avg speed (px/s)": "avg_speed"}}


def rank_view(res, choice):
    if not res:
        return vp.empty("Run the analysis first")
    cols = RANK[res["metric"]]; col = cols.get(choice) or next(iter(cols.values()))
    return _safe(lambda: vp.rank(res["stats"], col, choice or "distance"))


def team_view(res, choice):
    if not res:
        return vp.empty("Run the analysis first"), vp.empty("")
    d, m = res["df"], res["metric"]; L, W = tactics.extent(d, m)
    t = {"Team 0": 0, "Team 1": 1}.get(choice); pl = d[d.cls == "player"]; sub = pl if t is None else pl[pl.team == t]
    return (_safe(lambda: vp.heatmap(sub, m, L, W, f"Heatmap - {choice or 'All players'}"), len(sub) > 5, "Not enough data"),
            _safe(lambda: vp.trajectories(d, m, L, W, t)))


def player_view(res, label):
    if not res or not label:
        return vp.empty("Run the analysis first"), vp.empty("")
    tid = int(re.search(r"#(\d+)", label).group(1)); d, m = res["df"], res["metric"]; L, W = tactics.extent(d, m)
    sub = d[(d.cls == "player") & (d.track_id == tid)]
    return (_safe(lambda: vp.heatmap(sub, m, L, W, f"Heatmap {label}"), len(sub) > 5, "Too few points"),
            _safe(lambda: vp.speed_profile(res["tracks"], tid, m, res["fps"]), len(sub) > 5, "Too few points"))


def _safe(fn, ok=True, msg="Not enough data"):
    if not ok:
        return vp.empty(msg)
    try:
        return fn()
    except Exception as e:  # show the reason in the chart instead of crashing the GUI
        return vp.empty(f"Could not draw ({type(e).__name__}: {e})")


def run_analysis(video, clip, gt_file, model, custom, conf, max_frames, tracker, calib, corners_txt, min_s, progress_cb=None):
    prog = progress_cb or (lambda v, t="": None)
    video = video or clip or None
    if not video:
        raise gr.Error("Upload a video or pick a dataset clip first")
    corners = None
    if calib == "manual":
        try:
            v = [float(x) for x in re.split(r"[,\s;]+", (corners_txt or "").strip())]
            assert len(v) == 8
            corners = list(zip(v[0::2], v[1::2]))
        except Exception:
            raise gr.Error("Manual corners: 8 numbers = TLx,TLy,TRx,TRy,BRx,BRy,BLx,BLy (pixels)")
    use_custom = bool(custom) and os.path.exists(custom)
    try:
        res = pipeline.analyze(video, custom if use_custom else model, conf, 1280, 1, int(max_frames), tracker, calib, corners,
                               0, 1 if use_custom else 32, min_track_s=min_s, progress_cb=lambda v: prog(0.7 * v, "Detecting & tracking..."))
    except ValueError as e:
        raise gr.Error(str(e))
    prog(0.72, "Rendering video...")
    out = render.render_video(video, res["df"], os.path.join(tempfile.mkdtemp(), "tracked.mp4"), 1, None, lambda v: prog(0.72 + 0.2 * v, "Rendering video..."))
    prog(0.95, "Building charts...")
    d, st, tr, m, fps = res["df"], res["stats"], res["tracks"], res["metric"], res["fps"]; L, W = tactics.extent(d, m)
    two = st.team.isin([0, 1]).any(); labels = [_lbl(a, b) for a, b in zip(st.team, st.track_id)]
    text = ins.insights(res); tabs = dict(players=players_table(res), team_tbl=team_table(res), events=events_table(res))
    ev, evf = eval_outputs(res, gt_file); hp, sp = player_view(res, labels[0]); hs, tj = team_view(res, "All")
    net = lambda t: _safe(lambda: vp.pass_network(d, res["passes"], t, m, L, W), len(res["passes"]) > 0, "No passes detected")
    box = lambda k: f"<div class='insight'>\n\n{text[k]}\n\n</div>"
    return dict(
        results=gr.Column(visible=True), welcome=gr.HTML(visible=False), kpi=ins.kpi_html(res), video=out,
        replay=_safe(lambda: vp.replay(d, m, L, W, fps)), calib_img=calib_image(res["first"], res["corners_tried"]), calib_msg=res["calib"]["msg"],
        ins_players=box("players"), ins_teams=box("teams"), ins_poss=box("possession"), ins_tactics=box("tactics"),
        players=tabs["players"], rank_dd=gr.Dropdown(choices=list(RANK[m]), value=list(RANK[m])[0]), rank=rank_view(res, list(RANK[m])[0]),
        speed=_safe(lambda: vp.speed_hist(tr, m), two, "Team classification needed"), cum=_safe(lambda: vp.cumulative(tr, fps), two, "Team classification needed"),
        player_dd=gr.Dropdown(choices=labels, value=labels[0]), heat_p=hp, speed_p=sp,
        team_tbl=tabs["team_tbl"], team_dd=gr.Radio(["All", "Team 0", "Team 1"], value="All"), heat_sel=hs, traj=tj,
        shape=_safe(lambda: vp.shape_fig(res["shape"], fps)),
        poss=_safe(lambda: vp.possession_fig(res["poss"], fps), len(res["poss"]) > 0, "Ball not close to any player - no possession data"),
        events=tabs["events"], net0=net(0), net1=net(1), vor=_safe(lambda: vp.voronoi(d, m, L, W, fps), two, "Both teams needed"),
        space=_safe(lambda: vp.space_fig(res["space"], fps)), press=_safe(lambda: vp.pressure_fig(res["press"])),
        eval_tbl=ev, eval_plot=evf, download=export_zip(res, tabs), state=res)


KEYS = ["results", "welcome", "kpi", "video", "replay", "calib_img", "calib_msg", "ins_players", "ins_teams", "ins_poss", "ins_tactics",
        "players", "rank_dd", "rank", "speed", "cum", "player_dd", "heat_p", "speed_p", "team_tbl", "team_dd", "heat_sel", "traj", "shape",
        "poss", "events", "net0", "net1", "vor", "space", "press", "eval_tbl", "eval_plot", "download", "state"]


PICK_HELP = ("**Click the 4 pitch corners in this order:** ① top-left (far-left) → ② top-right (far-right) → ③ bottom-right (near-right) "
             "→ ④ bottom-left (near-left). Use the closest visible point on the touchlines. A 5th click starts over. "
             "After the 4th click calibration switches to *manual* — then press **▶ Run analysis**. "
             "_Wide-angle / stitched views are only approximately metric._")


def draw_picks(base, pts):
    img = base.copy(); k = max(img.shape[1] / 1280, 1)
    if len(pts) > 1:
        cv2.polylines(img, [np.int32(pts)], len(pts) == 4, (255, 255, 0), max(2, int(3 * k)))
    for i, (x, y) in enumerate(pts):
        cv2.circle(img, (int(x), int(y)), int(9 * k), (255, 60, 60), -1)
        cv2.putText(img, ["TL", "TR", "BR", "BL"][i], (int(x) + 12, int(y) - 12), 0, 0.9 * k, (255, 255, 0), max(2, int(2 * k)))
    return img


def load_preview(video=None, clip=None):
    src = video or clip
    cap = cv2.VideoCapture(src) if src else None
    ok, f = cap.read() if cap is not None else (False, None)
    if cap is not None:
        cap.release()
    if not ok:
        return gr.Column(visible=False), None, None, PICK_HELP
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB); k = max(rgb.shape[1] / 1600, 1.0)
    base = cv2.resize(rgb, None, fx=1 / k, fy=1 / k) if k > 1 else rgb
    return gr.Column(visible=True), base, dict(base=base, scale=k, pts=[]), PICK_HELP


def on_pick(st, evt: gr.SelectData):
    if not st:
        return NOOP(), NOOP(), NOOP(), NOOP(), NOOP()
    pts = [] if len(st["pts"]) >= 4 else list(st["pts"])
    pts.append((float(evt.index[0]), float(evt.index[1]))); st = dict(st, pts=pts); img = draw_picks(st["base"], pts)
    if len(pts) < 4:
        return img, st, NOOP(), NOOP(), f"Point {len(pts)}/4 set — next: {['TR', 'BR', 'BL'][len(pts) - 1]}."
    txt = ",".join(f"{v * st['scale']:.0f}" for p in pts for v in p)
    return img, st, txt, "manual", "✅ 4 corners set (calibration = manual). Press **▶ Run analysis**."


def on_reset(st):
    if not st:
        return NOOP(), NOOP(), NOOP(), NOOP(), PICK_HELP
    st = dict(st, pts=[]); return st["base"], st, "", NOOP(), PICK_HELP


def list_clips(path):
    vdir = os.path.join(path, "wide_view", "videos") if path else None
    found = [(f, os.path.join(vdir, f)) for f in sorted(os.listdir(vdir)) if f.endswith(".mp4")] if vdir and os.path.isdir(vdir) else []
    return [("— none (use upload) —", "")] + found


def _theme():
    return gr.themes.Soft(primary_hue="emerald", secondary_hue="blue", neutral_hue="slate")


def build_app(path=None):
    C = {}
    if int(gr.__version__.split(".")[0]) >= 6:     # Gradio 6 takes css/theme in launch()
        blocks = gr.Blocks(title="AI Football Analytics")
    else:
        blocks = gr.Blocks(title="AI Football Analytics", css=CSS, theme=_theme())
    with blocks as demo:
        gr.HTML(HERO)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=320):
                vid = gr.Video(label="① Upload a RAW match video (no boxes drawn)")
                clip = gr.Dropdown(list_clips(path), value="", label="…or pick a raw clip from the dataset")
                auto = gr.Checkbox(True, label="⚡ Auto-run when a video is selected")
                gt = gr.File(label="② Annotation CSV (optional → real accuracy numbers)", file_types=[".csv"])
                with gr.Accordion("⚙ Settings", open=False):
                    model = gr.Dropdown(["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], value="yolov8s.pt", label="Model")
                    custom = gr.Textbox(label="Fine-tuned weights path (optional, classes 0=player 1=ball)")
                    conf = gr.Slider(0.05, 0.9, 0.25, step=0.05, label="Confidence")
                    mf = gr.Slider(50, 3000, 300, step=50, label="Max frames")
                    trk = gr.Radio(["bytetrack.yaml", "botsort.yaml"], value="bytetrack.yaml", label="Tracker")
                    cal = gr.Radio(["auto", "manual", "none"], value="auto", label="Pitch calibration")
                    corners = gr.Textbox(label="Manual corners (pixels): TLx,TLy,TRx,TRy,BRx,BRy,BLx,BLy")
                    mins = gr.Slider(0, 10, 2, step=0.5, label="Ignore tracks shorter than (s)")
                go = gr.Button("▶ Run analysis", variant="primary", size="lg")
            with gr.Column(scale=3):
                with gr.Column(visible=False) as picker_col:
                    gr.Markdown("### 📐 Pitch calibration — click the 4 corners (needed for metres)")
                    pick_msg = gr.Markdown(PICK_HELP); picker_img = gr.Image(show_label=False, interactive=False)
                    reset_btn = gr.Button("↺ Reset corners", size="sm")
                pick_state = gr.State()
                C["welcome"] = gr.HTML(WELCOME)
                with gr.Column(visible=False) as results:
                    C["results"] = results
                    C["kpi"] = gr.HTML()
                    with gr.Tabs():
                        with gr.Tab("🏟 Overview"):
                            C["video"] = gr.Video(label="Tracked video (validated players only)")
                            C["replay"] = gr.Plot(label="Match replay")
                            with gr.Accordion("📐 Pitch calibration check — the yellow outline must cover the pitch", open=True):
                                C["calib_img"] = gr.Image(show_label=False); C["calib_msg"] = gr.Markdown()
                        with gr.Tab("🏃 Players"):
                            C["ins_players"] = gr.Markdown(); C["players"] = gr.Dataframe(interactive=False)
                            C["rank_dd"] = gr.Dropdown(label="Rank players by"); C["rank"] = gr.Plot()
                            with gr.Row():
                                C["speed"] = gr.Plot(); C["cum"] = gr.Plot()
                            C["player_dd"] = gr.Dropdown(label="🔍 Inspect a player")
                            with gr.Row():
                                C["heat_p"] = gr.Plot(); C["speed_p"] = gr.Plot()
                        with gr.Tab("🆚 Teams"):
                            C["ins_teams"] = gr.Markdown(); C["team_tbl"] = gr.Dataframe(interactive=False)
                            C["team_dd"] = gr.Radio(["All", "Team 0", "Team 1"], value="All", label="Show")
                            C["heat_sel"] = gr.Plot(); C["traj"] = gr.Plot(); C["shape"] = gr.Plot()
                        with gr.Tab("⚽ Possession"):
                            C["ins_poss"] = gr.Markdown(); C["poss"] = gr.Plot(); C["events"] = gr.Dataframe(interactive=False)
                            with gr.Row():
                                C["net0"] = gr.Plot(); C["net1"] = gr.Plot()
                        with gr.Tab("🧠 Tactics"):
                            C["ins_tactics"] = gr.Markdown(); C["vor"] = gr.Plot(); C["space"] = gr.Plot(); C["press"] = gr.Plot()
                        with gr.Tab("📏 Accuracy"):
                            C["eval_tbl"] = gr.Dataframe(interactive=False); C["eval_plot"] = gr.Plot()
                        with gr.Tab("⬇ Export"):
                            C["download"] = gr.File(label="results.zip (CSV tables + detections + PDF report)")
        C["state"] = gr.State()

        def fn(video, clip_, gt_, model_, custom_, conf_, mf_, trk_, cal_, corners_, mins_, progress=gr.Progress()):
            r = run_analysis(video, clip_, gt_, model_, custom_, conf_, mf_, trk_, cal_, corners_, mins_, lambda v, t="": progress(v, desc=t))
            return [r[k] for k in KEYS]

        def fn_auto(video, clip_, gt_, model_, custom_, conf_, mf_, trk_, cal_, corners_, mins_, auto_, progress=gr.Progress()):
            if not auto_ or not (video or clip_):
                return [NOOP() for _ in KEYS]
            return fn(video, clip_, gt_, model_, custom_, conf_, mf_, trk_, cal_, corners_, mins_, progress)
        ins_ = [vid, clip, gt, model, custom, conf, mf, trk, cal, corners, mins]; outs = [C[k] for k in KEYS]
        go.click(fn, ins_, outs, api_name="analyze")
        pv = [picker_col, picker_img, pick_state, pick_msg]; pk = [picker_img, pick_state, corners, cal, pick_msg]
        vid.upload(lambda v: load_preview(v, None), [vid], pv, api_name=False).then(fn_auto, ins_ + [auto], outs, api_name=False)
        clip.change(lambda c: load_preview(None, c), [clip], pv, api_name=False).then(fn_auto, ins_ + [auto], outs, api_name=False)
        picker_img.select(on_pick, [pick_state], pk, api_name=False); reset_btn.click(on_reset, [pick_state], pk, api_name=False)
        C["rank_dd"].change(rank_view, [C["state"], C["rank_dd"]], C["rank"], api_name=False)
        C["team_dd"].change(team_view, [C["state"], C["team_dd"]], [C["heat_sel"], C["traj"]], api_name=False)
        C["player_dd"].change(player_view, [C["state"], C["player_dd"]], [C["heat_p"], C["speed_p"]], api_name=False)
    return demo


def launch_app(path=None, **kw):
    demo = build_app(path)
    try:
        return demo.launch(css=CSS, theme=_theme(), **kw)     # Gradio 6
    except TypeError:
        return demo.launch(**kw)                               # Gradio 4/5 (css already in Blocks)
