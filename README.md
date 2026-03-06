# Orienteering Map Terrain Classification — Test Bed

Standalone test bed for classifying terrain types and features on orienteering maps.
Extracted from the `ores` analysis platform to provide a focused, measurable environment
for improving classification accuracy.

## What It Does

Classifies every pixel of an orienteering map image into terrain categories:
- **forest** (white, runnable)
- **open** (yellow, open land)
- **light_green** (slow/walk forest)
- **dark_green** (fight/dense vegetation)
- **water** (lakes, rivers)
- **marsh** (wetland)

Two classification approaches:
1. **HSV pixel classifier** (`classify_map.py`) — rule-based using HSV color analysis
2. **U-Net segmentation** (`train_unet.py`) — deep learning using ResNet34 encoder

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run classification accuracy tests
python3 test_classification.py

# Verbose per-class metrics
python3 test_classification.py --verbose

# Test a single map
python3 test_classification.py --map trekv1 --verbose

# Output results as JSON (for automated comparison)
python3 test_classification.py --json

# Classify a map image
python3 classify_map.py data/unet_labels/map_trekv1.png

# Train U-Net (prepare labels then train)
python3 train_unet.py --prepare
python3 train_unet.py --train --epochs 50

# Predict with U-Net
python3 train_unet.py --predict data/map_composite_51700.png --out data/unet_pred_trekv1.png

# Inspect a map interactively (opens browser)
python3 inspect_map.py data/unet_labels/map_arsta.png --name arsta
```

## Test Data

Three representative orienteering maps with manually verified labels:

| Map | Description | Size | Notes |
|-----|-------------|------|-------|
| `trekv1` | Trekvällars etapp 1 | Small | Stockholm typical |
| `arsta` | Vinterserien Årsta | Medium | Stockholm suburban |
| `gotland` | Gotlands 2-dagars | Large | Unusual limestone colors |

Labels are stored as `.npy` arrays with values 0–6 matching `UNET_CLASSES`.

## Test Output

`test_classification.py` reports:
- **Overall accuracy** — fraction of correctly classified area pixels
- **Per-class precision, recall, F1** — detailed breakdown
- **Pass/fail** — configurable thresholds in the test file

Example output:
```
============================================================
TERRAIN CLASSIFICATION TEST
============================================================

trekv1: Trekvällars etapp 1 — small Stockholm map
  HSV classification: 1.2s, 1559×1102 px
  Overall accuracy: 72.3% (1,134,567/1,568,789)
  Class             Prec    Rec     F1    Support
  ---------------------------------------------
  forest           0.812  0.893  0.851    890,123
  open             0.654  0.723  0.687    234,567
  ...
  PASS — accuracy 72.3%

Results: 3 passed, 0 failed
```

## Files

| File | Lines | Description |
|------|-------|-------------|
| `classify_map.py` | 3164 | HSV pixel classifier — the core classification engine |
| `train_unet.py` | 1050 | U-Net training, label preparation, prediction |
| `inspect_map.py` | 1939 | Interactive browser-based map inspection tool |
| `test_classification.py` | ~240 | Automated accuracy test suite |

## Improving Classification

The HSV classifier in `classify_map.py` uses hand-tuned color thresholds.
Key areas for improvement:

1. **`classify_pixels()`** (~line 69) — HSV rules for each terrain type
2. **`extract_linear_features()`** (~line 412) — trail/road/contour detection
3. **Thresholds** — hue/saturation/value boundaries for each terrain class
4. **Edge cases** — maps with unusual color printing (like Gotland limestone)

Run `test_classification.py --verbose` before and after changes to measure impact.
