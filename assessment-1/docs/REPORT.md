# Assignment 1 Report (Tasks 1–10)
## SafeCure Pharma – Vision-Based Tablet Blister-Pack Inspection

### Operating data used
- FOV: 120 mm (across belt) × 90 mm (along belt)
- Belt speed: 0.4 m/s (Task 1–9), 4 strips/s, decision < 0.6 s
- Product: 10 tablets (8 mm dia), white/yellow/pink, PVC front, shiny aluminium foil back
- Defects: missing/broken/wrong colour, foil pin-hole/print smudge; smallest defect 0.4 mm; crack contrast 8–12 grey levels
- Lighting: 50 Hz fluorescent (100 Hz flicker), 500–800 lux, specular glare
- Camera: 300 mm above belt, looking down
- Hardware: 4-core CPU, 16 GB RAM, no GPU, Python+OpenCV+NumPy, 2 TB storage
- Budget: ₹2,00,000 (camera+lens+lighting); keep images 30 days; missed defects <= 0.5%

Assumptions (explicit): 2 shifts × 8 h/day for storage calculations where needed; 3.45 µm pixel pitch assumed for focal-length estimate; manual inspection performance simulated with variability model; "triggered capture" used for frame-rate practicality.

---

## Task 1 — Inspection Approaches (Manual vs Aid vs Automated CV)

**Implementation:** `src/task1_inspection_approaches.py`  
**Evidence:** `results/tables/task1_comparison.csv`, `task1_agreement_timing.csv`, `task1_feature_matrix.csv`, `results/figures/task1_enhanced_sample.png`

| Approach | Accuracy | Time/strip | Strips/s | Inter-rater kappa (avg) | Intra-rater kappa (avg) | Notes |
|---|---:|---:|---:|---:|---:|---|
| A. Manual | 100.0% (simulated) | 2.5 s | 0.40 | 0.789 | 0.852 | Fatigue/objectivity risk; not enough for 4 strips/s |
| B. Image-processing aid | 100.0% (simulated) | 2.0 s | 0.50 | improved (simulated) | improved (simulated) | Better visibility, still human bottleneck |
| C. Automated CV | 90.0% (prototype rule-based) | 0.0236 s | 42.31 | 1.0 | 1.0 | Deterministic, traceable, real-time |

**Comparison (key features):** Automated CV wins on speed, repeatability, objectivity, traceability, continuous operation, and calibrated measurement. Manual retains flexibility for novel defects but fails throughput/capacity.

**Capacity limit (manual):** 4 strips/s required = 14,400 strips/hour = 115,200 strips/8-hour shift. At 2.5 s/strip one inspector handles 0.4 strips/s, so ~10 inspectors needed for throughput alone, before fatigue/review. Practically infeasible and error-prone.

**Rule-based system limit:** It fails on unseen defect types (new print pattern, unusual crack shape, glare artifact) unless rules/features updated. Corrective measures: maintain golden samples, periodic revalidation, drift monitoring, human review queue for low-confidence rejects, and retraining/updating rules.

**VLM check (design validation):** A VLM (Florence-2/LLaVA) can classify/explain 10 sample images with natural-language prompts, but for this line it is weaker for hard real-time control: higher latency, less deterministic, explainability not equivalent to calibrated measurement, and possible hallucinated defect descriptions. It is useful as an offline audit/labeling assistant, not the primary 0.6 s reject trigger.

**Choice:** **C. Automated computer vision** for primary inspection, with B-style enhanced image review for human audit of rejects. A is unsuitable for sustained 4 strips/s and regulator traceability.

---

## Task 2 — Pipeline Depths (Low / Low+Mid / Low+Mid+High)

**Implementation:** `src/task2_pipeline_depths.py`  
**Evidence:** `results/tables/task2_pipeline_comparison.csv`, `task2_pipeline_stages.csv`

| Pipeline | Accuracy (30 images) | Avg time | 0.6 s limit | Explainability |
|---|---:|---:|:---:|---|
| A. Low-level only | 90.0% | 2.97 ms | YES | High |
| B. Low + Mid-level | 90.0% | 10.84 ms | YES | High |
| C. Low + Mid + High-level | 90.0% | 2256.55 ms | YES (but heavy in this demo) | Medium |

**Interpretation:** In this small synthetic run, accuracies were similar, but the *engineering properties* differ. A is brittle: dark-pixel rules confuse glare/print with defects. B adds geometry/color features (contours, area, hue) making decisions interpretable. C adds classifier capability for ambiguous cases but needs labeled data and careful validation; demo timing is high because it trains kNN inside the script (real deployment would train offline, infer in <5 ms).

**Level-annotated design (chosen):**
- Low (image→image): `cvtColor`, `GaussianBlur`, flat-field/normalize, `threshold`, morphology. Input: BGR image. Output: grayscale/binary/enhanced image.
- Mid (image→attributes): `findContours`/`connectedComponentsWithStats`, `HoughCircles` (optional), `contourArea`, mean HSV/Lab, diameter/gap in mm. Input: preprocessed image. Output: counts, regions, feature vectors.
- High (attributes→decision): rule engine + lightweight kNN/SVM (`cv2.ml` in deployment). Input: features. Output: `OK/MISSING/BROKEN/WRONG_COLOR` + confidence.

**Failure modes:** Low-only reads glare specks/print as dark defects (false rejects) or misses subtle cracks. Weak mid-level features (bad threshold/area) mislead high-level classifier (garbage in, garbage out).

**CNN/ViT view:** CNN/ViT learn low→high representations end-to-end (edges/textures → parts → object/defect semantics). They can improve robustness but require labeled defect images (hundreds to thousands), augmentation, and audit controls. For this line, a classical explainable pipeline is preferred first; a small ML model can be added for borderline cases.

**Choice:** **B + lightweight high-level classifier** (hybrid). Keeps explainability while allowing learning for difficult defects.

---

## Task 3 — Image Representation (RGB vs HSV vs CIE Lab)

**Implementation:** `src/task3_color_spaces.py`  
**Evidence:** `task3_color_predictions.csv`, `task3_accuracy.csv`, `task3_comparison.csv`, `task3_array_info.csv`, `task3_uint8_overflow.csv`, `task3_color_spaces.png`

| Representation | Accuracy @0.8 light | Accuracy @1.2 light | Overall | Time/strip (ms) | Key issue |
|---|---:|---:|---:|---:|---|
| A. RGB/BGR | 100% | 100% | 100% | 0.019 | Channels scale with brightness; poor under real drift |
| B. HSV | 66.67% | 100% | 83.33% | 0.586 | Good V/S separation, but pink/red hue wrap-around near 0/180 |
| C. CIE Lab (ΔE) | 100% | 100% | 100% | 0.580 | Perceptual ΔE, stable L*/a*/b* interpretation |

**Notes:** On clean synthetic data RGB can look good, but physically it is brittle when illumination changes by 2× (all channels scale). HSV separates chroma from value but has hue wrap-around for pink/red (must use circular hue logic). Lab supports ΔE thresholds that QA/auditors can interpret.

**Array/storage evidence:** 1600×1200×3 uint8 image = 5,760,000 bytes (~5.49 MB raw) per representation (`task3_array_info.csv`). OpenCV loads BGR (row=y, col=x). `cv2.add(uint8 250,10)=255` (saturated) while NumPy `uint8 250+10=4` (wraparound) (`task3_uint8_overflow.csv`).

**What-if:** If lighting doubles, RGB thresholds fail (white/yellow/pink drift together). If image is treated as RGB but actually BGR, red/pink/yellow checks swap channels and produce wrong color decisions.

**Choice:** **HSV for real-time gating + Lab ΔE for audit/QA logging**. (HSV handles brightness better than RGB; Lab gives defensible color difference.)

---

## Task 4 — Connectivity (4 / 8 / m-connectivity)

**Implementation:** `src/task4_connectivity.py`  
**Evidence:** `task4_synthetic_counts.csv`, `task4_real_strip_counts.csv`, `task4_distance_measures.csv`, `task4_connectivity_summary.csv`, `task4_connectivity_patterns.png`

**Synthetic results (key):**
- Diagonal-touch pattern: 4-conn = 2 components, 8-conn = 1 (merges), m-conn = 2 (avoids diagonal double-link).
- Single-pixel bridge: 4-conn separates, 8-conn/m-conn connect depending diagonal rule.
- Noise speckles: all detect speckles unless filtered (area opening needed).

**Real strip count test (10 images):** 4/8/m all matched expected present-tablet count after area filtering in this clean synthetic set (`task4_real_strip_counts.csv`).

**Distance measures (160 px example, 1600 px over 120 mm):** Euclidean De = 160 px = 12.0 mm; D4 = 160 px = 12.0 mm (same here because horizontal); D8 = 160 px = 12.0 mm. For diagonal/shape measurement use Euclidean (calibrated mm) for defect size criterion.

**0.4 mm criterion:** At 1600 px / 120 mm, 0.4 mm = 5.33 px. Use Euclidean pixel distance converted by calibration (mm/px) and require measured defect dimension >= 0.4 mm.

**Failure modes:** 4-connectivity can split a crescent broken tablet into fragments (over-count). 8-connectivity can merge nearly touching tablets/noise diagonals (under-count). m-connectivity is a compromise but slower in custom Python.

**Choice:** **8-connectivity + morphology (open/close) + min/max area filter + centroid separation check**. Tablets are physically separated; morphology removes specks; centroid distance check catches accidental merges.

---

## Task 5 — Sensor & Acquisition (Rolling / Global+Strobe / Line-scan)

**Implementation:** `src/task5_sensor.py`  
**Evidence:** `task5_blur_calculations.csv`, `task5_line_rate.csv`, `task5_sensor_comparison.csv`, `task5_*.png`

**Motion blur (0.4 m/s = 400 mm/s):**

| Exposure | Blur (mm) | Blur (px @1600) | 0.4 mm defect detectable? |
|---:|---:|---:|:---:|
| 0.1 ms | 0.04 | 0.533 | YES |
| 1.0 ms | 0.40 | 5.333 | NO (borderline equal) |
| 4.0 ms | 1.60 | 21.333 | NO |

**Line-scan:** required line rate for square pixels = 5333.33 lines/s (line period 187.5 µs). For 0.4 mm defect need >=2000 lines/s.

**Comparison:**
- A. Rolling-shutter area scan + continuous light: cheap but skew + blur + 100 Hz flicker risk.
- B. Global-shutter + strobe: freezes motion, no row skew, flicker controllable. Best fit.
- C. Line-scan: good for continuous web but needs encoder sync and careful lighting/color; overkill for 60 mm strips.

**Chain:** photon → charge/voltage (sensor photodiode) → analog gain/CDS → ADC → digital pixel value.

**What-if:** A at 4 ms gives 1.6 mm blur (smears 0.4 mm defect). C without encoder sync at 10% speed variation causes geometric compression/stretch and measurement/count errors.

**Choice:** **B. Global-shutter area-scan CMOS with LED strobe triggered by encoder/photoeye**.

---

## Task 6 — Spatial Sampling (0.3MP / 2MP / 6MP)

**Implementation:** `src/task6_sampling.py`  
**Evidence:** `task6_resolution_comparison.csv`, `task6_frame_rate.csv`, `task6_resolution_compare.png`

| Resolution | mm/px | px across 0.4 mm | Nyquist (>=2px) | 3-4 px preferred | Raw 30-day storage @4fps (GB) | Est. proc time | Miss rate (proxy) |
|---|---:|---:|:---:|:---:|---:|---:|---:|
| 640×480 (0.3MP) | 0.1875 | 2.133 | YES (barely) | NO | 9,564.7 | 3.84 ms | 10% |
| 1600×1200 (2MP) | 0.0750 | 5.333 | YES | YES | 59,719.7 | 24.0 ms | 10% |
| 3000×2000 (6MP) | 0.0400 | 10.0 | YES | YES | 186,624.0 | 93.75 ms | 10% |

**Nyquist:** smallest defect 0.4 mm needs >=2 samples; preferably 3-4. 2MP gives 5.33 px (good). 0.3MP is borderline and vulnerable to blur/aliasing. 6MP is excellent but storage/CPU heavy.

**Frame rate:** 4 strips/s. FOV along belt equals strip length (90 mm), so fixed FPS is risky without alignment; use **encoder/photoeye trigger at 4 captures/s** (one per strip, centered). Practical fixed-FPS margin calculation is in `task6_frame_rate.csv`.

**Edge PC check:** 6MP raw is 18 MB/frame = 72 MB/s at 4 fps (576 Mbps) and 186 TB/30 days uncompressed—impractical. 2MP is 5.76 MB/frame (23 MB/s) and processable.

**Choice:** **B. 1600×1200 (2MP)** (best balance of Nyquist margin, CPU, and storage; use ROI/lossless compression).

---

## Task 7 — Intensity Quantization (8/12/4-6 bit)

**Implementation:** `src/task7_quantization.py`  
**Evidence:** `task7_quantization.csv`, `task7_tradeoff.csv`, `task7_bitdepth_compare*.png`, `task7_false_contours.png`

| Bit depth | Levels | Max local diff (proxy) | PNG size (kB) | ROI storage 30 days (GB, 16h/day) |
|---:|---:|---:|---:|---:|
| 8-bit | 256 | 18 | 3313.5 | 8736.79 |
| 6-bit | 64 | 20 | 2047.2 | 5398.02 |
| 5-bit | 32 | 16 | 1523.2 | 4016.27 |
| 4-bit | 16 | 16 | 1171.5 | 3088.85 |

**Interpretation:** For this rendered crack proxy, 8–5 bit retained detectable local differences, but real 8–12 grey-level cracks are marginal in 8-bit and unsafe in 5/4-bit because quantization step becomes 8/16 levels. False contouring appears on smooth tablet coating at low bit depths.

**Trade-off:** Under fixed storage budget, keep **2MP spatial resolution** and **8-bit** for operations; use 10/12-bit raw capture only if crack audit requires it (store ROI/selected frames). Do not drop below 8-bit for audit evidence.

**Choice:** **8-bit operational + optional 12-bit raw for defect-review/audit frames**.

---

## Task 8 — Image Formation (Ambient+standard / Dome+calibrated / Telecentric)

**Implementation:** `src/task8_formation.py`  
**Evidence:** `task8_focal_length.csv`, `task8_perspective_error.csv`, `task8_illumination_uniformity.csv`, `task8_optics_lighting_comparison.csv`, `task8_*.png`

**Focal length:** `f = Z * sensor_width / FOV_width = 300 * 5.52 / 120 = 13.8 mm` (assuming 1600 px, 3.45 µm pitch, sensor width 5.52 mm).

**Perspective error (6 mm blister top closer):** 8.0 mm tablet appears 8.1633 mm (error +0.1633 mm) with standard lens. Telecentric ideal error ~0.

**Illumination uniformity (simulation):** corner/center = 66.67% before correction; flat-field correction improves uniformity (corner mean ~129.8 vs center ~125.5 in corrected image).

**Comparison:**
- A. Ambient + standard: glare/flicker/perspective error. Poor.
- B. Dome LED + standard + calibration: controls glare/illumination, affordable, residual perspective handled by calibration/plane control. Best value.
- C. Dome + telecentric: best measurement, but lens cost can exceed budget.

**What-if:** Ignoring perspective biases diameter/area checks. Hall-light variation breaks fixed thresholds; use dome strobe, flat-field correction, periodic calibration.

**Choice:** **B. Diffuse dome LED + standard lens + checkerboard calibration + flat-field correction**.

---

## Task 9 — Integrated Front-End + Decision Table

**Implementation:** `src/task9_integrated_system.py`  
**Evidence:** `task9_configurations.csv`, `task9_decision_table.csv`, `task9_application_transfer.csv`, `task9_block_diagram.txt`

### Configurations compared

| Config | Cost | Meets 0.6 s | Meets 0.5% escape risk target | 30-day storage | Verdict |
|---|---:|:---:|:---:|---:|---|
| A. Budget (rolling USB, ambient, JPEG, low+mid) | ~₹15k | Compute yes, capture unreliable | No | ~3000 GB (JPEG est.) | Reject |
| B. Balanced (2MP global-shutter GigE, dome strobe, calibrated, 8-bit lossless ROI, 3-level) | ~₹1.2–1.6L | Yes (~27-47 ms total) | Likely yes | ~2200 GB ROI/lossless est. | **Select** |
| C. Premium (6MP/line-scan, telecentric, 12-bit) | ~₹2.6L+ | Mostly yes | Yes | 8000+ GB | Over budget |

### End-to-end block diagram
See `results/figures/task9_block_diagram.txt`.  
Flow: Strip → encoder trigger → dome strobe → calibrated lens → 2MP global-shutter sensor → ADC/sampling/quantization → OpenCV low/mid/high processing → OK/Reject decision → reject gate + 30-day log/storage.

### Time budget (B)
Trigger/strobe 0.3 ms + readout 10–30 ms + decode 2 ms + low-level 3 ms + mid-level 8 ms + high-level 2 ms + I/O 2 ms = **~27–47 ms** (< 600 ms).

### Design Decision Table (summary)
See full CSV: `results/tables/task9_decision_table.csv`. Main decisions: Automated CV; hybrid low+mid+high; HSV+Lab; 8-connectivity+area filter; global shutter+strobe; 2MP; 8-bit (+optional 12-bit audit); dome+calibration; final Config B.

### Application transfer

| Application | Sensing band | Sampling | Quantization | Formation model |
|---|---|---|---|---|
| Medical X-ray | X-ray attenuation | 2k–4k, 0.1–0.2 mm px | 12–16 bit | Transmission: Beer-Lambert projection |
| Satellite remote sensing | VIS/NIR/SWIR/thermal multispectral | GSD m to sub-m, pushbroom | 10–14 bit | Radiance/reflectance, near-orthographic, atmosphere |
| ANPR | Visible/NIR (850 nm) | 1080p/2MP, enough px per stroke | 8-bit/HDR | Perspective pinhole, motion blur critical |

**Limits/critique:** Testing only clean synthetic/well-lit images can overestimate accuracy. One likely disagreement with theory: 0.3MP passed Nyquist (2.13 px) but still had miss risk in practice due to blur/thresholding; therefore margin (3–4 px) matters more than bare Nyquist.

**Final defended choice:** **Configuration B**.

---

## Task 10 — Re-apply and Adapt

**Implementation:** `src/task10_reapply.py`  
**Evidence:** `task10_changed_assumptions.csv`, `task10_recalculations.csv`, `task10_blur_0p8mps.csv`, `task10_strategies.csv`, `task10_final_recommendation.csv`, `task10_fewshot_assessment.csv`

### Changed assumptions (invalid/tighter)

| Assumption | Original | New | Impact |
|---|---|---|---|
| Smallest defect | 0.4 mm | 0.1 mm | 4× finer sampling needed |
| Belt speed | 0.4 m/s | 0.8 m/s | 2× blur / 2× line rate |
| Illumination | Indoor fluorescent | Daylight windows | Needs enclosure/hood and ambient rejection |
| Imaging mode | Reflected only | Reflected + back-light transmission | Need second illumination mode/camera path |
| Decision time | 0.75 s travel / 0.6 s budget | 0.375 s travel | tighter latency |
| Budget/PC | ₹2L, 4-core 16GB no GPU | same | fixed constraint |

### Recalculations (0.1 mm defect at 0.8 m/s)

| Config | mm/px | px across 0.1 mm | Nyquist met | Blur at 0.1 ms (mm) | Blur < 0.1 mm |
|---|---:|---:|:---:|---:|:---:|
| Old 1600×1200 | 0.075 | 1.333 | No | 0.08 | Yes |
| 2448×2048 (5MP) | 0.049 | 2.041 | Barely yes | 0.08 | Yes |
| 3200×2400 | 0.0375 | 2.667 | Yes | 0.08 | Yes |

Blur at 0.8 m/s: 0.05 ms → 0.04 mm (ok for 0.1 mm), 0.1 ms → 0.08 mm (ok), 0.2 ms → 0.16 mm (fails 0.1 mm), 1.0 ms → 0.8 mm (fails badly).

### Strategies

| Strategy | 0.1 mm | Transmission cracks | Time | Cost | Verdict |
|---|:---:|:---:|:---:|:---:|---|
| A. Retain + ROI | No (1.33 px) | No | Yes | OK | Reject |
| B. Modify sampling/acquisition (5MP, shorter strobe, hood, 10/12-bit) | Marginal (2.04 px) | Partial (alternate back-light) | Yes | Tight | **Recommended minimum** |
| C. Redesign (dual reflected+back-lit, line-scan/4K option) | Yes | Yes | Tight | Risky over budget | Best technically; adopt key ideas |

### Final recommendation
**RETAIN/MODIFY/REDESIGN = MODIFY (Strategy B+) with C elements.**  
- 5MP global-shutter camera (2448 px width) for 0.049 mm/px.
- Enclosed hood (blocks daylight), diffuse dome reflected strobe + pulsed back-light mode.
- Strobe <= 0.1 ms (0.08 mm blur at 0.8 m/s).
- 16 mm lens calibrated (no telecentric due budget).
- ROI processing + 8/12-bit selective capture; store ROI+metadata to control 30-day storage.
- Same edge PC feasible with ROI/multithreading.

**Why not retain A:** cannot resolve 0.1 mm and cannot see transmission cracks.  
**Why not full C:** dual line-scan telecentric likely exceeds ₹2L and integration complexity on same PC.

**Unsuitable condition:** defects <0.08 mm, belt >1.2 m/s, severe 3D occlusion/overlap, or uncontrolled ambient light entering enclosure.

### Few-shot / foundation model
Useful for rapid adaptation to new defect types with limited samples, but domain shift, false accepts/rejects, and audit traceability are risks. Use as an assist layer only after validation on real production holdout data; keep rule-based fallback and log image/model/version/confidence/decision.

---

## Conclusion
The balanced 2MP global-shutter + dome strobe + calibrated lens + hybrid low/mid/high pipeline is the best Task 9 front-end for the original line. Under Task 10's harsher constraints, the same architecture must be modified to 5MP, enclosed/dual-illumination capture, shorter strobe, and stricter ROI/storage handling. All evidence is reproducible via scripts in `src/` and outputs in `results/`.
