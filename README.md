```markdown
# ⚽ AI-Powered Football Player Tracking
**Intelligent Football Video Analytics Using Computer Vision**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/Ultralytics-YOLO-111111?logo=ultralytics&logoColor=white)
![Tracking](https://img.shields.io/badge/Tracking-ByteTrack%20%7C%20BoT--SORT-2E8B57)
![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white)
![Program](https://img.shields.io/badge/Program-DEPI-0A66C2)

> [!NOTE]
> This project turns raw football match video into structured analytics—covering object detection and tracking, team-colour clustering, ball-possession estimation, player movement and spatial analytics, visualizations, evaluation against SoccerTrack annotations, model fine-tuning, and a Gradio interface.

---

## 📌 Project Overview
This project explores football video analytics using YOLO and computer vision. It processes match footage to extract player positions, speeds and distances, ball possession estimates, spatial control metrics, visual charts/reports, benchmark evaluations, and an interactive web UI.

## 🔄 How It Works
The workflow runs across three main parts:
- **Ground-Truth Analysis:** Inspects SoccerTrack annotations, draws reference boxes on frames, and calculates baseline movement metrics for comparison.
- **AI Analytics Pipeline:** Runs YOLO detection and ByteTrack/BoT-SORT tracking, clusters players into teams using jersey colours in Lab space, projects coordinates onto the pitch, computes player/team statistics and tactical metrics, exports CSV/JSON/report outputs, and provides a Gradio interface.
- **Evaluation, Benchmarking & Fine-Tuning:** Evaluates detection and tracking accuracy (Precision, Recall, F1, mAP, MOTA, ID switches), compares model/tracker setups, and prepares/fine-tunes YOLO models on match data.

## 🚀 Main Capabilities
- Detect players and the ball using Ultralytics YOLO (`core/tracking.py`).
- Track objects across video frames using supported Ultralytics trackers (ByteTrack / BoT-SORT).
- Assign teams using jersey-colour features and KMeans clustering in Lab space (`core/teams.py`).
- Estimate ball possession from player/ball proximity and detect pass/turnover runs (`core/analytics.py`).
- Generate player statistics, trajectories, heatmaps, Voronoi space control, team shape/pressure metrics, and match visualizations (`core/analytics.py`, `core/tactics.py`, `core/viz.py`, `core/viz_plotly.py`, `core/render.py`, `core/report.py`, `core/insights.py`, `core/gui.py`).
- Evaluate detections and tracking against SoccerTrack annotations and benchmark configurations (`core/evaluation.py`, `core/benchmark.py`).
- Prepare a YOLO-format dataset and fine-tune a YOLO model (`finetune/prepare_dataset.py`, `finetune/train.py`).

> [!IMPORTANT]
> Referee identification in the notebook is a colour-outlier heuristic, not a separately ground-truth-validated detector. Possession estimates are proximity-based and should not be interpreted as definitive event annotations. Wide-view panoramic frames downscaled during inference can also reduce recall on small players and the ball.

---

## 📂 Repository Structure
```text
.
├── core/                 # Detection, tracking, analytics, tactics, GUI and visualization modules
├── finetune/             # Dataset preparation and YOLO fine-tuning scripts
├── data/soccer/          # Small sample (5 images) of the YOLO-format dataset, labels and dataset config
├── AI_Powered_Football_Player_Tracking.ipynb
├── final_player_tracking_results.csv
├── team_tracking_results.csv
├── metrics_summary.json
├── requirements.txt
└── .gitignore
```

---

## 🛠️ Setup
Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## ▶️ Run
Open `AI_Powered_Football_Player_Tracking.ipynb` in Google Colab or Jupyter and follow the notebook sections in order. Provide the required match video and SoccerTrack annotation CSV when prompted by the notebook.

> [!TIP]
> Some notebook cells assume a Google Colab environment with GPU and access to the SoccerTrack dataset.

To prepare a YOLO-format dataset from a video and its annotation CSV:

```bash
python finetune/prepare_dataset.py --video path/to/video.mp4 --csv path/to/annotations.csv --out data/soccer --every 15 --prefix match1
```

To fine-tune YOLO:

```bash
python finetune/train.py --data data/soccer/dataset.yaml --base yolov8s.pt --epochs 40 --imgsz 1280 --batch 4
```

The training script writes model checkpoints under `runs/`. Model weights and full match videos are excluded from this repository by `.gitignore`; add them separately only if their size and licensing permit.

---

## 📊 Results Included
The repository includes example CSV outputs (`final_player_tracking_results.csv`, `team_tracking_results.csv`) and a JSON metrics summary (`metrics_summary.json`) from the project workspace. Results should be interpreted with the dataset split and evaluation assumptions documented in the notebook/report.

> [!WARNING]
> Only 5 sample frames are included in `data/soccer/` to keep the repository small. To generate the full dataset, run `finetune/prepare_dataset.py` with your own match video and annotation CSV.

---

## 👥 Team
- **Amira Fares Mohamed Alhalfawy** — *Team Leader*
- **Esraa Ahmed Tawfik**
- **Amira Mohamed Emara**
- **Shahd Elsayed Eldeep**
- **Ahmed Abdullah Kuzaym**
- **Ibrahim Wael Ibrahim**

---

## 🏛️ Program
Developed as part of the **Digital Egypt Pioneers Initiative (DEPI)**.
```
