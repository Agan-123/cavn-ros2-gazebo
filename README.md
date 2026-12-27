# CAVN — Confidence-Aware Vision-Guided Navigation (ROS 2 Jazzy + Gazebo Harmonic)

Code, world generator, and analysis scripts for the paper

> A. K. Singh and A. Bhargava, *Confidence-Aware Vision-Guided Navigation for a Differential-Drive Mobile Robot:
> A Reproducible ROS 2–Gazebo Study with a Learned Hazard Estimator*, 2026.

Paper (PDF): [CAVN_Research_Paper.pdf](CAVN_Research_Paper.pdf)

Author: **Agan Kumar Singh** — B.Tech. Automation & Robotics, USAR, GGSIPU ·
[GitHub](https://github.com/Agan-123) · [Portfolio](https://agan-123.github.io)

![The corridor in Gazebo, the robot's camera view in each zone, and the path it drove](paper_outputs/fig_world.png)

## What it does
A TurtleBot3 Waffle drives down a 12 m corridor with four zones (lit/textured, dark tunnel, dark plain walls,
lit with a crossing box). At 10 Hz the controller:
1. scores the camera stream (exposure, sharpness, ORB texture, RANSAC-verified ORB tracking) → confidence `c̄`;
2. turns `c̄` and the lidar free distance into a latency-aware speed cap;
3. follows an A* path with a footprint-checked DWA local planner.

A learned hazard model (MLP, scikit-learn) trained on the logged runs can replace the hand-designed confidence.

## Requirements
Ubuntu 24.04 (native or WSL2), ROS 2 Jazzy, Gazebo Harmonic, `turtlebot3_gazebo`, `ros_gz_bridge`, `ros_gz_image`,
Python 3 with numpy, scipy, opencv (`python3-opencv`). Analysis: pandas, matplotlib, scikit-learn.

## Run
```bash
git clone https://github.com/Agan-123/cavn-ros2-gazebo && cd cavn-ros2-gazebo
bash run_experiments.sh smoke        # one trial, writes results/showcase/
GUI=true bash run_experiments.sh smoke   # same, with the Gazebo window
bash run_experiments.sh full         # smoke + 4 configurations x 10 seeds (3 parallel headless sims)
python3 analysis/analyze.py results out            # tables + figures
python3 analysis/train_ml.py results out/ml        # learned hazard model -> out/ml/model/cavn_ml.json
mkdir -p results/model && cp out/ml/model/cavn_ml.json results/model/
bash run_experiments.sh ml           # closed-loop runs with the learned confidence (B2)
```
`N=5 WORKERS=2 bash run_experiments.sh full` changes the number of seeds / parallel simulators.

## Layout
| path | content |
|---|---|
| `scripts/gen_world.py` | generates the corridor SDF, a robot copy with a ground-truth odometry plugin, and the obstacle list |
| `scripts/cavn_core.py` | image-quality indicators, ORB tracking health, speed governor, DWA, A*, clearance metric (no ROS) |
| `scripts/cavn_controller.py` | ROS 2 node: runs one trial in a given mode and writes `log.csv` + `summary.json` |
| `launch/cavn_sim.launch.py` | Gazebo server (+ optional GUI), robot spawn, ROS–Gazebo bridges |
| `run_experiments.sh` | runs all trials, isolates parallel sims with `GZ_PARTITION` / `ROS_DOMAIN_ID` |
| `analysis/analyze.py` | statistics (Wilson CI, Fisher, Mann–Whitney) and figures |
| `analysis/train_ml.py` | hazard labels from ground truth, grouped 5-fold CV, model export |
| `results/` | raw logs (log.csv, summary.json, camera frames) of all 50 runs reported in the paper, plus the trained model |
| `paper_outputs/` | tables (CSV/JSON) and every figure used in the paper |

## Modes
`fixed` (B0 baseline) · `stopcap` (A1 ablation) · `cavn` (B1) · `explore` (random speed, training data) · `cavn_ml` (B2)

## Notes
* All results are from simulation; ground truth is used only for evaluation and labels, never by the controller.
* The simulator may run slower than real time on CPU rendering; the controller runs on simulation time.

## License
MIT — see `LICENSE`.

## Headline results (10 seeds per configuration, simulation)
| Config | Success | Median time to finish | Runs with contact |
|---|---|---|---|
| B0 fixed speed | 10/10 | 48.6 s | 5/10 |
| A1 stopping-distance cap | 10/10 | 49.6 s | 4/10 |
| B1 CAVN (hand-designed confidence) | 10/10 | 63.1 s | 5/10 |
| B2 CAVN-ML (learned confidence) | 8/10 | 66.3 s | 6/10 |

All 14 first contacts under B0/A1/B1 came from outside the camera's ±31° field of view; in all 6 B2 contact runs the robot had stopped inside the crossing box's lane. See the paper for the full analysis.
