"""Convert a SoccerTrack video + annotation CSV to a YOLO dataset (class 0 = player, 1 = ball).
Train/val are split chronologically (no leakage between neighbouring frames).
  python finetune/prepare_dataset.py --video v.mp4 --csv a.csv --out data/soccer --every 15 --prefix m1
Run once per match with a different --prefix to build a bigger dataset."""
import argparse, os, sys
import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.evaluation import load_soccertrack_gt, load_soccertrack_ball

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--csv", required=True)
ap.add_argument("--out", default="data/soccer"); ap.add_argument("--every", type=int, default=15)
ap.add_argument("--val", type=float, default=0.2); ap.add_argument("--prefix", default="m1")
a = ap.parse_args()

pl = {f: g for f, g in load_soccertrack_gt(a.csv).groupby("frame")}
ball = {f: g for f, g in load_soccertrack_ball(a.csv).groupby("frame")}
cap = cv2.VideoCapture(a.video)
n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
picks = list(range(1, n_total + 1, a.every))
split_at = int(len(picks) * (1 - a.val))
for sp in ("train", "val"):
    os.makedirs(f"{a.out}/images/{sp}", exist_ok=True); os.makedirs(f"{a.out}/labels/{sp}", exist_ok=True)

n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    n += 1
    if (n - 1) % a.every:
        continue
    sp = "train" if picks.index(n) < split_at else "val"
    H, W = frame.shape[:2]
    lines = []
    for cid, src in ((0, pl.get(n)), (1, ball.get(n))):
        if src is None:
            continue
        for r in src.itertuples():
            x1, y1, x2, y2 = max(r.x1, 0), max(r.y1, 0), min(r.x2, W), min(r.y2, H)
            if x2 - x1 > 1 and y2 - y1 > 1:
                lines.append(f"{cid} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
    name = f"{a.prefix}_{n:06d}"
    cv2.imwrite(f"{a.out}/images/{sp}/{name}.jpg", frame)
    open(f"{a.out}/labels/{sp}/{name}.txt", "w").write("\n".join(lines))
cap.release()
open(f"{a.out}/dataset.yaml", "w").write(
    f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n  1: ball\n")
print("Done ->", f"{a.out}/dataset.yaml")
