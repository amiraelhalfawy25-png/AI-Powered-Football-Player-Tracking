"""Run several (model, tracker) configs on the same clip and compare against ground truth."""
import time
import pandas as pd
from .tracking import run_tracking
from .evaluation import evaluate


def run_benchmark(video, gt, configs, stride, max_frames, conf, imgsz, progress_cb=None):
    rows = []
    for i, (name, cfg) in enumerate(configs.items()):
        t0 = time.time()
        df, _ = run_tracking(video, conf=conf, imgsz=imgsz, stride=stride, max_frames=max_frames, **cfg)
        el = time.time() - t0
        m = evaluate(df, gt, stride) if len(df) else dict(precision=0, recall=0, f1=0, mota=0, id_switches=0)
        rows.append(dict(config=name, proc_fps=df.frame.nunique() / el if el else 0,
                         **{k: m[k] for k in ("precision", "recall", "f1", "mota", "id_switches")}))
        if progress_cb:
            progress_cb((i + 1) / len(configs))
    return pd.DataFrame(rows).set_index("config")
