# Orienteering Map Terrain Classification — Test Bed

## Project Overview
Standalone test bed for classifying terrain types on orienteering map images.
Uses HSV color analysis and U-Net deep learning to classify every pixel into
terrain categories (forest, open, light_green, dark_green, water, marsh).

## Architecture

### Files
- `classify_map.py` (3164 lines) — HSV pixel classifier. Core terrain classification engine using ISOM 2017 color specifications.
- `train_unet.py` (1050 lines) — U-Net segmentation model (ResNet34 encoder). Training, label preparation, prediction.
- `inspect_map.py` (1939 lines) — Interactive browser-based map inspection tool with terrain layer toggles.
- `test_classification.py` (~240 lines) — Automated accuracy test suite. Compares classifier output to labeled ground truth.
- `data/unet_labels/` — Map images and manually verified label arrays (.npy) for 3 test maps.

### Classification Pipeline
1. Load map image (PNG)
2. Convert to HSV color space
3. Apply ISOM 2017 color rules in priority order (most distinctive first)
4. Detect and reclassify linear features (trails, roads, contours)
5. Output per-pixel terrain classification

### Terrain Classes (U-Net 7-class scheme)
| Index | Class | Description |
|-------|-------|-------------|
| 0 | forest | White/runnable forest |
| 1 | open | Open land (yellow) |
| 2 | light_green | Slow/walk forest |
| 3 | dark_green | Dense/fight vegetation |
| 4 | water | Lakes, rivers |
| 5 | marsh | Wetland |
| 6 | other | Non-area features |

### Key Constants (classify_map.py)
HSV thresholds for terrain classification are in `classify_pixels()` (~line 69).
Each terrain type has hue, saturation, and value ranges defining its color space.

### Running Tests
```bash
# Full test suite
python3 test_classification.py

# Verbose with per-class metrics
python3 test_classification.py --verbose

# Single map
python3 test_classification.py --map trekv1 --verbose

# JSON output for automated comparison
python3 test_classification.py --json
```

### Test Maps
- **trekv1** — Small Stockholm map, typical forest/open mix
- **arsta** — Medium Stockholm suburban map
- **gotland** — Large map with unusual limestone terrain colors (harder to classify)

## Improving Classification
Focus on `classify_pixels()` in `classify_map.py`. The HSV thresholds can be tuned.
Always run `test_classification.py --verbose` before and after changes to measure impact.
The `--json` flag outputs machine-readable results for automated optimization.
