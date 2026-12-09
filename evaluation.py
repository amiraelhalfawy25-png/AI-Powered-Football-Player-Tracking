"""Compare predicted tracks with SoccerTrack ground truth (precision/recall/F1, ID switches, MOTA)."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def load_soccertrack_gt(csv_path):
    """Vectorised version of the notebook's parser. Columns come in groups of 4:
    (height, left, top, width); the last 4 columns are the ball."""
    raw = pd.read_csv(csv_path)
    ids, data = raw.iloc[0], raw.iloc[3:]
    frames = pd.to_numeric(data["TeamID"], errors="coerce")
    cols = raw.columns[1:-4]
    out = []
    for i in range(0, len(cols) - 3, 4):
        c = cols[i:i + 4]
        h, l, t, w = (pd.to_numeric(data[x], errors="coerce") for x in c)
        ok = (h > 0) & (w > 0) & frames.notna()
        out.append(pd.DataFrame(dict(
            frame=frames[ok].astype(int), gt_id=str(ids[c[0]]), team=0 if i < 44 else 1,
            x1=l[ok], y1=t[ok], x2=(l + w)[ok], y2=(t + h)[ok])))
    return pd.concat(out, ignore_index=True)


def _iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def evaluate(pred, gt, stride=1, iou_thr=0.5):
    pred = pred[pred.cls == "player"]
    last_frame = pred.frame.max()
    gt = gt[(gt.frame <= last_frame) & ((gt.frame - 1) % stride == 0)]
    pg = {f: g for f, g in pred.groupby("frame")}
    tp = fp = fn = idsw = 0
    last = {}
    cols = ["x1", "y1", "x2", "y2"]
    for f, g in gt.groupby("frame"):
        p = pg.get(f)
        if p is None or p.empty:
            fn += len(g); continue
        iou = _iou(g[cols].values, p[cols].values)
        r, c = linear_sum_assignment(1 - iou)
        ok = iou[r, c] >= iou_thr
        r, c = r[ok], c[ok]
        tp += len(r); fn += len(g) - len(r); fp += len(p) - len(r)
        for ri, ci in zip(r, c):
            gid, pid = g.iloc[ri].gt_id, p.iloc[ci].track_id
            if gid in last and last[gid] != pid:
                idsw += 1
            last[gid] = pid
    n_gt = max(tp + fn, 1)
    prec, rec = tp / max(tp + fp, 1), tp / n_gt
    return dict(precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9),
                id_switches=idsw, mota=1 - (fn + fp + idsw) / n_gt, tp=tp, fp=fp, fn=fn)


def load_soccertrack_ball(csv_path):
    raw = pd.read_csv(csv_path); data = raw.iloc[3:]
    frames = pd.to_numeric(data["TeamID"], errors="coerce")
    h, l, t, w = (pd.to_numeric(data[x], errors="coerce") for x in raw.columns[-4:])
    ok = (h > 0) & (w > 0) & frames.notna()
    return pd.DataFrame(dict(frame=frames[ok].astype(int), x1=l[ok], y1=t[ok], x2=(l + w)[ok], y2=(t + h)[ok]))
