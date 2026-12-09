# AI-Powered Football Player Tracking

**Intelligent Football Video Analytics Using Computer Vision**

## Project Overview
This project explores football video analytics using YOLO and computer vision. Its codebase includes object detection and tracking, team-colour clustering, ball-possession estimation, player movement analytics, visualizations, evaluation utilities, and a Gradio interface.

## Main Capabilities
- Detect players and the ball using Ultralytics YOLO.
- Track objects across video frames using supported Ultralytics trackers (ByteTrack / BoT-SORT).
- Assign teams using jersey-colour features and clustering.
- Estimate ball possession from player/ball proximity.
- Generate player statistics, trajectories, heatmaps, and match visualizations.
- Evaluate detections and tracking against SoccerTrack annotations.
- Prepare a YOLO-format dataset and fine-tune a YOLO model.

> Referee identification in the notebook is a colour-outlier heuristic, not a separately ground-truth-validated detector. Possession estimates are proximity-based and should not be interpreted as definitive event annotations.

## Repository Structure
```text
.
├── core/                 # Detection, tracking, analytics, GUI and visualization modules
├── finetune/             # Dataset preparation and YOLO fine-tuning scripts
├── data/soccer/          # Small sample (5 images) of the YOLO-format dataset, labels and dataset config
├── AI_Powered_Football_Player_Tracking.ipynb
├── final_player_tracking_results.csv
├── team_tracking_results.csv
├── metrics_summary.json
├── requirements.txt
└── .gitignore
```

## Setup
Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run
Open `AI_Powered_Football_Player_Tracking.ipynb` in Google Colab or Jupyter and follow the notebook sections in order. Provide the required match video and SoccerTrack annotation CSV when prompted by the notebook. Some notebook cells assume a Google Colab environment and access to the SoccerTrack dataset.

To prepare a YOLO-format dataset from a video and its annotation CSV:

```bash
python finetune/prepare_dataset.py --video path/to/video.mp4 --csv path/to/annotations.csv --out data/soccer --every 15 --prefix match1
```

To fine-tune YOLO:

```bash
python finetune/train.py --data data/soccer/dataset.yaml --base yolov8s.pt --epochs 40 --imgsz 1280 --batch 4
```

The training script writes model checkpoints under `runs/`. Model weights and full match videos are excluded from this repository by `.gitignore`; add them separately only if their size and licensing permit.

## Results Included
The repository includes example CSV outputs and a JSON metrics summary from the project workspace. Results should be interpreted with the dataset split and evaluation assumptions documented in the notebook/report.

## Team
- Amira Fares Mohamed Alhalfawy — Team Leader
- Esraa Ahmed Tawfik
- Amira Mohamed Emara
- Shahd Elsayed Eldeep
- Ahmed Abdullah Kuzaym
- Ibrahim Wael Ibrahim

## Program
Developed as part of the Digital Egypt Pioneers Initiative (DEPI).


## Dataset note

Only 5 sample frames are included to keep the repository small. To generate the full dataset, run `finetune/prepare_dataset.py` (see above) with your own match video and annotation CSV.
