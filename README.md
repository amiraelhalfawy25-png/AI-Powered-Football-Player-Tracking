```markdown
# ⚽ AI-Powered Football Player Tracking
> **Intelligent Football Video Analytics Using Computer Vision**

An end-to-end computer vision pipeline that transforms raw football match footage into structured player and match analytics—covering object detection, multi-object tracking, team classification, movement and spatial insights, benchmark evaluation, and an interactive **Gradio** web application.

---

## 📌 Project Overview & How It Works
This project takes football match video and extracts actionable analytics such as player positions, movement speeds and distances, ball possession estimates, spatial control, and match reports.

The system is organized around three main workflows:
1. **Ground-Truth Exploration:** Inspecting **SoccerTrack** annotations, rendering reference boxes on frames, and calculating baseline movement metrics for comparison.
2. **End-to-End Analytics Pipeline:** Running **Ultralytics YOLO** detection and tracking (**ByteTrack** or **BoT-SORT**), grouping players into teams via jersey-colour clustering in **Lab** colour space, projecting coordinates onto the pitch, computing player/team statistics and tactical metrics, exporting reports/CSVs/JSON, and serving results through a **Gradio** interface.
3. **Evaluation, Benchmarking & Fine-Tuning:** Measuring detection and tracking performance (**Precision, Recall, F1, mAP, MOTA, ID switches**), comparing model/tracker combinations, and preparing/fine-tuning YOLO models on match data.

---

## 🚀 Main Capabilities & Technical Modules
* **Object Detection (`core/tracking.py`):** Detects players and the ball per frame using Ultralytics YOLO (`person` / `player` and `sports ball` / `ball`).
* **Multi-Object Tracking:** Tracks detected objects across frames using **ByteTrack** or **BoT-SORT** (`model.track` with persistent track IDs).
* **Team Classification (`core/teams.py`):** Extracts torso/jersey RGB colours (masking out pitch grass in HSV), aggregates per-track median colour to reduce single-frame noise, converts to **Lab** space, and clusters teams with **KMeans** (`k=2`).
* **Pitch Calibration & Movement Analytics (`core/analytics.py`):** Maps detections using homography onto pitch coordinates (with a safety fallback to pixels if calibration is unreliable), smooths trajectories, computes speed and distance (including sprint thresholds and glitch filtering), estimates possession from player-to-ball proximity, and detects pass/turnover runs.
* **Tactical & Spatial Analytics (`core/tactics.py`):** Computes Voronoi-based space control, team shape metrics (centroid, width, depth, convex-hull area), and defensive pressure around the ball carrier.
* **Visualizations, Reports & GUI (`core/viz.py`, `core/viz_plotly.py`, `core/render.py`, `core/report.py`, `core/insights.py`, `core/gui.py`):** Produces annotated videos, static/interactive charts, automated KPI insights, PDF match reports, and an interactive Gradio replay UI.
* **Evaluation, Benchmarking & Fine-Tuning (`core/evaluation.py`, `core/benchmark.py`, `finetune/prepare_dataset.py`, `finetune/train.py`):** Evaluates predictions against SoccerTrack ground truth, benchmarks models/trackers, samples frames into YOLO format, and fine-tunes YOLO checkpoints.

> **Important Notes & Limitations:**
> * **Referee Identification:** Referee tagging in the notebook uses a colour-outlier heuristic rather than a dedicated, ground-truth-validated detector, and may also flag goalkeepers or require manual review.
> * **Possession Estimates:** Possession is estimated using proximity between the ball and nearby players, so it should be treated as an approximation rather than official event annotations.
> * **Wide-View Resolution & Ball Detection:** On ultra-wide panoramic clips downscaled during inference, small players and the ball (which occupies only a few pixels) can be missed or have lower recall; see the notebook and report for full error analysis and recommended improvements (such as tiled/sliced inference and larger multi-match training sets).

---

## 📂 Repository Structure
```text
.
├── core/                                 # Tracking, team clustering, analytics, tactics, viz, report & GUI modules
├── finetune/                             # YOLO dataset preparation (prepare_dataset.py) and training (train.py)
├── data/soccer/                          # Sample subset (5 frames + labels + dataset.yaml) for quick testing
├── AI_Powered_Football_Player_Tracking.ipynb
├── final_player_tracking_results.csv
├── team_tracking_results.csv
├── metrics_summary.json
├── requirements.txt
└── .gitignore
```

---

## 🛠️ Setup
**Python 3.10+** is recommended. Create and activate a virtual environment, then install the required packages:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## ▶️ Usage

### 1. Run the Notebook
Open `AI_Powered_Football_Player_Tracking.ipynb` in **Google Colab** (recommended if using GPU/Colab cells) or **Jupyter**, and run the sections in order while providing the match video and SoccerTrack annotation CSV when prompted.

### 2. Prepare a YOLO Dataset
Convert a match video and annotation CSV into YOLO training format (sampling every `N` frames with a chronological train/val split):

```bash
python finetune/prepare_dataset.py \
  --video path/to/video.mp4 \
  --csv path/to/annotations.csv \
  --out data/soccer \
  --every 15 \
  --prefix match1
```

### 3. Fine-Tune YOLO
Train/fine-tune a YOLO model on the generated dataset:

```bash
python finetune/train.py \
  --data data/soccer/dataset.yaml \
  --base yolov8s.pt \
  --epochs 40 \
  --imgsz 1280 \
  --batch 4
```

Training checkpoints are saved under `runs/`. Large weights and full match videos are excluded via `.gitignore` unless your repository size limits and licensing allow adding them separately.

---

## 📊 Included Outputs & Dataset Note
* **Sample Outputs:** Includes example outputs (`final_player_tracking_results.csv`, `team_tracking_results.csv`, and `metrics_summary.json`) generated during project runs. Always read them alongside the dataset split, frame range, and evaluation assumptions in the notebook and report.
* **Dataset Sample:** Only **5 sample images** are stored under `data/soccer/` to keep the repository lightweight. Run `finetune/prepare_dataset.py` with your own video and annotation CSV to build a full dataset.

---

## 👥 Team
* **Amira Fares Mohamed Alhalfawy** — *Team Leader*
* **Esraa Ahmed Tawfik**
* **Amira Mohamed Emara**
* **Shahd Elsayed Eldeep**
* **Ahmed Abdullah Kuzaym**
* **Ibrahim Wael Ibrahim**

---

## 🏛️ Program
Developed as part of the **Digital Egypt Pioneers Initiative (DEPI)**.
```
