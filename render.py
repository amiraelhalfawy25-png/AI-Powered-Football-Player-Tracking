"""Draw tracking results on the video."""
import os, shutil, subprocess
import cv2

COLORS = {0: (0, 0, 255), 1: (255, 0, 0), -1: (200, 200, 200)}  # BGR


def render_video(video_path, df, out_path, stride=1, max_frames=None, progress_cb=None):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = out_path + ".tmp.mp4"
    out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (W, H))
    by_frame = {f: g for f, g in df.groupby("frame")}
    last = df.frame.max()
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n > last:
            break
        if (n - 1) % stride or n not in by_frame:
            continue
        for _, d in by_frame[n].iterrows():
            x1, y1, x2, y2 = map(int, (d.x1, d.y1, d.x2, d.y2))
            if d.cls == "ball":
                cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 10, (0, 255, 255), 2)
            else:
                c = COLORS.get(int(d.team), COLORS[-1])
                cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
                cv2.putText(frame, f"#{int(d.track_id)}", (x1, max(y1 - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
        out.write(frame)
        if progress_cb:
            progress_cb(min(n / max(last, 1), 1.0))
    cap.release(); out.release()
    if shutil.which("ffmpeg"):  # browsers need H.264
        subprocess.run(["ffmpeg", "-y", "-i", tmp, "-vcodec", "libx264", "-pix_fmt", "yuv420p", out_path],
                       capture_output=True)
        os.remove(tmp)
    else:
        os.replace(tmp, out_path)
    return out_path
