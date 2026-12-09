"""Fine-tune YOLO on the converted dataset.  python finetune/train.py --data data/soccer/dataset.yaml
Then put runs/.../weights/best.pt in the GUI's 'Custom weights' box (classes: 0=player, 1=ball)."""
import argparse
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--base", default="yolov8s.pt")
ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--batch", type=int, default=4)
a = ap.parse_args()
m = YOLO(a.base)
m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project="runs", name="soccer",
        fliplr=0.5, degrees=0, mosaic=1.0)
print("Best weights:", m.trainer.best)
