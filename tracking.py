"""Detection + multi-object tracking (YOLO + ByteTrack)."""
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

PERSON, BALL = 0, 32  # COCO class ids


def torso_color(frame, x1, y1, x2, y2):
    """Mean RGB of the jersey area (grass pixels removed). Used for team clustering."""
    h, w = y2 - y1, x2 - x1
    if h < 8 or w < 4:
        return None
    crop = frame[int(y1 + 0.2 * h):int(y1 + 0.55 * h), int(x1 + 0.25 * w):int(x2 - 0.25 * w)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 60)
    px = crop[~grass] if (~grass).sum() > 10 else crop.reshape(-1, 3)
    b, g, r = px.mean(axis=0)
    return float(r), float(g), float(b)


def run_tracking(video_path, model_name="yolov8s.pt", conf=0.25, imgsz=1280,
                 stride=1, max_frames=None, progress_cb=None,
                 tracker="bytetrack.yaml", player_cls=PERSON, ball_cls=BALL):
    """Returns (DataFrame of detections, fps). One row per detection per processed frame."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    expected = total // stride
    if max_frames:
        expected = min(expected, max_frames)

    model = YOLO(model_name)
    stream = model.track(source=video_path, stream=True, persist=True,
                         tracker=tracker, classes=[player_cls, ball_cls],
                         conf=conf, imgsz=imgsz, vid_stride=stride, verbose=False)
    rows = []
    for i, r in enumerate(stream):
        if max_frames and i >= max_frames:
            break
        frame_no = i * stride + 1  # 1-based, same convention as SoccerTrack CSVs
        b = r.boxes
        if b is not None and len(b):
            xyxy = b.xyxy.cpu().numpy()
            cls = b.cls.cpu().numpy().astype(int)
            cf = b.conf.cpu().numpy()
            ids = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(cls), -1)
            for box, c, s, t in zip(xyxy, cls, cf, ids):
                col = torso_color(r.orig_img, *box) if c == player_cls else None
                rows.append(dict(
                    frame=frame_no, track_id=int(t),
                    cls="player" if c == player_cls else "ball", conf=float(s),
                    x1=float(box[0]), y1=float(box[1]), x2=float(box[2]), y2=float(box[3]),
                    r=col[0] if col else np.nan, g=col[1] if col else np.nan,
                    b=col[2] if col else np.nan))
        if progress_cb:
            progress_cb(min((i + 1) / max(expected, 1), 1.0))
    return pd.DataFrame(rows), fps
