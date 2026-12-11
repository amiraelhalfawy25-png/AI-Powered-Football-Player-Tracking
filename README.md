# ⚽ AI-Powered Football Player Tracking
> **Intelligent Football Video Analytics Using Computer Vision**

An end-to-end computer vision system for football match video analytics—turning raw match footage into player tracking, team assignment, spatial and movement insights, evaluation metrics, and an interactive Gradio interface.

---

## 📌 Project Overview
This project explores football video analytics using **Ultralytics YOLO** and computer vision pipelines. It covers object detection and tracking, jersey-colour clustering, ball-possession estimation, player movement and spatial analytics, visualizations, benchmark evaluation against **SoccerTrack** ground-truth annotations, dataset preparation, model fine-tuning, and a **Gradio** web interface.

---

## 🚀 Main Capabilities
* **Object Detection:** Detect players and the ball across frames using Ultralytics YOLO.
* **Multi-Object Tracking:** Track detections across video frames using **ByteTrack** or **BoT-SORT**.
* **Team Classification:** Group players into teams using jersey-colour features and clustering.
* **Possession Estimation:** Estimate ball possession based on proximity between the ball and detected players.
* **Analytics & Visualizations:** Generate player statistics, movement trajectories, heatmaps, and match charts.
* **Benchmarking & Evaluation:** Compare detection and tracking outputs against SoccerTrack ground-truth annotations.
* **Dataset & Fine-Tuning:** Prepare YOLO-format datasets and fine-tune YOLO weights on match data.

> **Important Notes:**
> * Referee identification in the notebook relies on a colour-outlier heuristic rather than a separately ground-truth-validated detector.
> * Possession estimates are proximity-based and should not be treated as definitive event annotations.

---

## 📂 Repository Structure
```text
.
├── core/                                 # Detection, tracking, analytics, GUI, and visualization modules
├── finetune/                             # Dataset preparation and YOLO fine-tuning scripts
├── data/soccer/                          # Small sample (5 images) of YOLO-format data, labels, and config
├── AI_Powered_Football_Player_Tracking.ipynb
├── final_player_tracking_results.csv
├── team_tracking_results.csv
├── metrics_summary.json
├── requirements.txt
└── .gitignore
