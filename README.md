# ITA0513 - Computer Vision Assignment 1

**Name:** Sedhu Madhavan  
**Register Number:** 192471037  
**Programme:** B.Tech CS & Bio

## SafeCure Pharma – Vision-Based Tablet Blister-Pack Inspection

This repository contains a complete, runnable Python/OpenCV submission for **Assignment 1 (Tasks 1–10)**. It implements simulations/measurements for the required comparisons, generates evidence tables/figures, and provides justified design decisions for a tablet blister-pack inspection front-end.

> Note on reproducibility: manual-inspection "human" grading is simulated with a documented variability model (fatigue/subtle-defect miss rates) because this is a software-only environment. All automated measurements, image generation, OpenCV outputs, and calculations are produced by the scripts in `src/`.

## Problem (Scenario)
SafeCure Pharma needs a conveyor vision system (120 mm × 90 mm FOV, 0.4 m/s, 4 strips/s, decision < 0.6 s) to:
1. Detect missing/broken tablets
2. Check tablet colour against batch specification
3. Detect foil pin-holes and print smudges
4. Trigger reject gate

Constraints used: smallest defect 0.4 mm, crack contrast 8–12 grey levels, ±1 mm position tolerance, 100 Hz fluorescent flicker, foil/PVC glare, camera 300 mm above belt, edge PC (4-core, 16 GB, no GPU), budget ₹2,00,000, 30-day retention, missed-defect limit <= 0.5%.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── docs/
│   └── REPORT.md                     # Detailed task-by-task write-up and justifications
├── src/
│   ├── common.py                     # Shared dataset generation + utilities
│   ├── generate_dataset.py           # Generates base synthetic strip dataset
│   ├── task1_inspection_approaches.py
│   ├── task2_pipeline_depths.py
│   ├── task3_color_spaces.py
│   ├── task4_connectivity.py
│   ├── task5_sensor.py
│   ├── task6_sampling.py
│   ├── task7_quantization.py
│   ├── task8_formation.py
│   ├── task9_integrated_system.py
│   └── task10_reapply.py
├── data/
│   ├── generated/                    # Base generated strip images
│   ├── task1..task3/                 # Task-specific generated images
└── results/
    ├── tables/                       # CSV evidence tables (measurements/comparisons)
    └── figures/                      # Generated figures/images/diagram text
```

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Run

Run from repository root:

```bash
python3 src/generate_dataset.py
python3 src/task1_inspection_approaches.py
python3 src/task2_pipeline_depths.py
python3 src/task3_color_spaces.py
python3 src/task4_connectivity.py
python3 src/task5_sensor.py
python3 src/task6_sampling.py
python3 src/task7_quantization.py
python3 src/task8_formation.py
python3 src/task9_integrated_system.py
python3 src/task10_reapply.py
```

Or run all:

```bash
for f in src/task*.py; do echo "== $f =="; python3 "$f"; done
```

## Key evidence outputs

### Tables (`results/tables/`)
- `task1_comparison.csv`, `task1_agreement_timing.csv`, `task1_feature_matrix.csv`
- `task2_pipeline_comparison.csv`, `task2_pipeline_stages.csv`
- `task3_color_predictions.csv`, `task3_accuracy.csv`, `task3_comparison.csv`, `task3_array_info.csv`, `task3_uint8_overflow.csv`
- `task4_synthetic_counts.csv`, `task4_real_strip_counts.csv`, `task4_distance_measures.csv`, `task4_connectivity_summary.csv`
- `task5_blur_calculations.csv`, `task5_line_rate.csv`, `task5_sensor_comparison.csv`
- `task6_resolution_comparison.csv`, `task6_frame_rate.csv`
- `task7_quantization.csv`, `task7_tradeoff.csv`
- `task8_focal_length.csv`, `task8_perspective_error.csv`, `task8_illumination_uniformity.csv`, `task8_optics_lighting_comparison.csv`
- `task9_configurations.csv`, `task9_decision_table.csv`, `task9_application_transfer.csv`
- `task10_changed_assumptions.csv`, `task10_recalculations.csv`, `task10_blur_0p8mps.csv`, `task10_strategies.csv`, `task10_final_recommendation.csv`, `task10_fewshot_assessment.csv`

### Figures (`results/figures/`)
- Task 1: `task1_enhanced_sample.png`
- Task 3: `task3_color_spaces.png`
- Task 4: `task4_connectivity_patterns.png`
- Task 5: `task5_*.png` (blur/rolling/line-scan simulations)
- Task 6: `task6_resolution_compare.png`
- Task 7: `task7_*bit*.png`, `task7_false_contours.png`
- Task 8: `task8_illumination_map.png`, `task8_formed_uneven.png`, `task8_flat_field_corrected.png`
- Task 9: `task9_block_diagram.txt`

## Final recommended front-end (Task 9)
**Configuration B (Balanced, within ₹2,00,000):** 2MP global-shutter GigE area-scan camera + diffuse dome LED strobe + fixed lens + encoder trigger + checkerboard calibration + 8-bit lossless/ROI storage + Low/Mid/High pipeline (rules + lightweight ML).  
Why: freezes motion at 0.4 m/s (0.1 ms strobe => 0.04 mm blur), avoids rolling-shutter skew/flicker, gives 5.33 px across 0.4 mm defect, and runs well within 0.6 s on a 4-core CPU.

## Task 10 adaptation (new constraints)
For 0.1 mm pin-holes, 0.8 m/s belt, daylight windows, and transmission-only cracks: **retain architecture but MODIFY/partially REDESIGN** (Strategy B+). Use 5MP global-shutter, enclosed hood, 0.05–0.1 ms strobe, reflected + pulsed back-light mode, ROI processing, and strict ROI storage policy. A (retain old 2MP) is insufficient for 0.1 mm; full line-scan telecentric dual-system is robust but cost/complexity risky under same budget.

## Detailed report
See [`docs/REPORT.md`](docs/REPORT.md) for task-by-task comparison, calculations, evidence references, and justifications.
