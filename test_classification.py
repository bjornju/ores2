#!/usr/bin/env python3
"""
Classification accuracy test suite for orienteering map terrain classification.

Tests both the HSV pixel classifier (classify_map.py) and U-Net model predictions
against manually verified ground truth labels stored in data/unet_labels/.

Reports per-class precision, recall, F1, and overall accuracy.
Returns exit code 0 if accuracy meets thresholds, 1 otherwise.

Usage:
    python3 test_classification.py                    # run all tests
    python3 test_classification.py --map trekv1       # test one map
    python3 test_classification.py --verbose          # show per-class detail
    python3 test_classification.py --unet             # also test U-Net predictions
    python3 test_classification.py --json             # output results as JSON
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

# Import the HSV classifier
from classify_map import TERRAIN_TYPES, classify_pixels, extract_linear_features

# Import U-Net class definitions
from train_unet import (
    UNET_CLASSES, NUM_CLASSES, IGNORE_LABEL, HSV_TO_UNET,
)


# ── Test Configuration ────────────────────────────────────────────────

# Maps to test (must have both map image and labels in data/unet_labels/)
TEST_MAPS = {
    "trekv1": {
        "description": "Trekvällars etapp 1 — small Stockholm map",
        "map": "data/unet_labels/map_trekv1.png",
        "labels": "data/unet_labels/labels_trekv1.npy",
    },
    "arsta": {
        "description": "Vinterserien Årsta — medium Stockholm map",
        "map": "data/unet_labels/map_arsta.png",
        "labels": "data/unet_labels/labels_arsta.npy",
    },
    "gotland": {
        "description": "Gotlands 2-dagars — unusual limestone colors",
        "map": "data/unet_labels/map_gotland.png",
        "labels": "data/unet_labels/labels_gotland.npy",
    },
}

# Minimum per-class F1 scores to pass (can be tuned as classifier improves).
# Classes with few pixels naturally have lower scores.
# Set to 0.0 to disable threshold for a class.
MIN_F1_THRESHOLDS = {
    "forest":      0.70,
    "open":        0.40,
    "light_green": 0.20,
    "dark_green":  0.10,
    "water":       0.30,
    "marsh":       0.15,
    "other":       0.0,   # catch-all, not meaningful
}

# Minimum overall accuracy (fraction of correctly classified area pixels)
MIN_OVERALL_ACCURACY = 0.55


# ── Helpers ────────────────────────────────────────────────────────────

def hsv_classify_to_unet_labels(img_array):
    """Run HSV classifier and map its 17-class output to UNet's 7-class scheme.

    Returns a label array where each pixel is 0-6 (UNET_CLASSES) or
    IGNORE_LABEL for linear features.
    """
    result, type_names = classify_pixels(img_array)
    result, _stats = extract_linear_features(result, type_names, img_array)

    h, w = result.shape
    unet_labels = np.full((h, w), IGNORE_LABEL, dtype=np.uint8)

    for i, name in enumerate(type_names):
        if name in HSV_TO_UNET:
            mask = result == i
            unet_labels[mask] = HSV_TO_UNET[name]

    return unet_labels


def compute_metrics(pred, gt, num_classes, class_names, ignore_label=IGNORE_LABEL):
    """Compute per-class and overall classification metrics.

    Only evaluates pixels where both pred and gt are valid area classes (not ignore).

    Returns dict with per-class precision/recall/F1 and overall accuracy.
    """
    # Mask: only pixels where ground truth is a valid class (not IGNORE_LABEL)
    valid = (gt != ignore_label) & (gt < num_classes)
    # Also exclude pixels where prediction is IGNORE_LABEL
    valid &= (pred != ignore_label) & (pred < num_classes)

    pred_valid = pred[valid]
    gt_valid = gt[valid]

    total = valid.sum()
    correct = (pred_valid == gt_valid).sum()
    overall_accuracy = float(correct) / total if total > 0 else 0.0

    classes = {}
    for ci in range(num_classes):
        name = class_names[ci]
        tp = int(((pred_valid == ci) & (gt_valid == ci)).sum())
        fp = int(((pred_valid == ci) & (gt_valid != ci)).sum())
        fn = int(((pred_valid != ci) & (gt_valid == ci)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = tp + fn  # total ground truth pixels for this class

        classes[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return {
        "overall_accuracy": round(overall_accuracy, 4),
        "total_pixels": int(total),
        "correct_pixels": int(correct),
        "classes": classes,
    }


def load_unet_prediction(map_name):
    """Try to load a U-Net prediction .npy file for the given map."""
    # Check common prediction file locations
    candidates = [
        f"data/unet_pred_{map_name}.npy",
    ]
    for path in candidates:
        if os.path.exists(path):
            return np.load(path)
    return None


# ── Main Test Logic ────────────────────────────────────────────────────

def test_map_hsv(map_name, config, verbose=False):
    """Test HSV classifier accuracy on a single map.

    Returns (passed: bool, metrics: dict, messages: list[str])
    """
    messages = []
    map_path = config["map"]
    labels_path = config["labels"]

    if not os.path.exists(map_path):
        return False, {}, [f"  ERROR: Map file not found: {map_path}"]
    if not os.path.exists(labels_path):
        return False, {}, [f"  ERROR: Labels file not found: {labels_path}"]

    # Load map and ground truth
    img = Image.open(map_path).convert("RGB")
    img_array = np.array(img)
    gt_labels = np.load(labels_path)

    t0 = time.time()
    pred_labels = hsv_classify_to_unet_labels(img_array)
    elapsed = time.time() - t0

    messages.append(f"  HSV classification: {elapsed:.1f}s, "
                    f"{img_array.shape[1]}×{img_array.shape[0]} px")

    # Check shape match
    if pred_labels.shape != gt_labels.shape:
        messages.append(f"  ERROR: Shape mismatch pred={pred_labels.shape} gt={gt_labels.shape}")
        return False, {}, messages

    metrics = compute_metrics(pred_labels, gt_labels, NUM_CLASSES, UNET_CLASSES)

    # Check thresholds
    passed = True

    if metrics["overall_accuracy"] < MIN_OVERALL_ACCURACY:
        messages.append(f"  FAIL overall accuracy: {metrics['overall_accuracy']:.1%} "
                        f"< {MIN_OVERALL_ACCURACY:.1%}")
        passed = False

    for class_name, threshold in MIN_F1_THRESHOLDS.items():
        if threshold <= 0:
            continue
        cls = metrics["classes"].get(class_name, {})
        f1 = cls.get("f1", 0)
        if f1 < threshold:
            messages.append(f"  FAIL {class_name} F1: {f1:.3f} < {threshold:.3f} "
                            f"(support={cls.get('support', 0):,})")
            passed = False

    if verbose or not passed:
        messages.append(f"  Overall accuracy: {metrics['overall_accuracy']:.1%} "
                        f"({metrics['correct_pixels']:,}/{metrics['total_pixels']:,})")
        messages.append(f"  {'Class':<15s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'Support':>10s}")
        messages.append(f"  {'-'*45}")
        for ci, cname in enumerate(UNET_CLASSES):
            cls = metrics["classes"][cname]
            marker = ""
            thr = MIN_F1_THRESHOLDS.get(cname, 0)
            if thr > 0 and cls["f1"] < thr:
                marker = " ← BELOW THRESHOLD"
            messages.append(f"  {cname:<15s} {cls['precision']:>6.3f} {cls['recall']:>6.3f} "
                            f"{cls['f1']:>6.3f} {cls['support']:>10,}{marker}")

    if passed:
        messages.append(f"  PASS — accuracy {metrics['overall_accuracy']:.1%}")

    return passed, metrics, messages


def test_map_unet(map_name, config, verbose=False):
    """Test U-Net model accuracy on a single map (if prediction exists).

    Returns (passed: bool, metrics: dict, messages: list[str])
    """
    messages = []
    labels_path = config["labels"]

    if not os.path.exists(labels_path):
        return False, {}, [f"  ERROR: Labels file not found: {labels_path}"]

    pred = load_unet_prediction(map_name)
    if pred is None:
        messages.append(f"  SKIP — no U-Net prediction found for {map_name}")
        return True, {}, messages  # Not a failure, just skip

    gt_labels = np.load(labels_path)

    # pred may be class indices or softmax probabilities
    if pred.ndim == 3:
        pred_labels = pred.argmax(axis=-1).astype(np.uint8)
    else:
        pred_labels = pred.astype(np.uint8)

    if pred_labels.shape != gt_labels.shape:
        messages.append(f"  ERROR: Shape mismatch pred={pred_labels.shape} gt={gt_labels.shape}")
        return False, {}, messages

    metrics = compute_metrics(pred_labels, gt_labels, NUM_CLASSES, UNET_CLASSES)

    if verbose:
        messages.append(f"  U-Net accuracy: {metrics['overall_accuracy']:.1%} "
                        f"({metrics['correct_pixels']:,}/{metrics['total_pixels']:,})")
        messages.append(f"  {'Class':<15s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'Support':>10s}")
        messages.append(f"  {'-'*45}")
        for ci, cname in enumerate(UNET_CLASSES):
            cls = metrics["classes"][cname]
            messages.append(f"  {cname:<15s} {cls['precision']:>6.3f} {cls['recall']:>6.3f} "
                            f"{cls['f1']:>6.3f} {cls['support']:>10,}")

    messages.append(f"  U-Net accuracy: {metrics['overall_accuracy']:.1%}")
    return True, metrics, messages


# ── Entry Point ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Test orienteering map terrain classification accuracy")
    parser.add_argument("--map", choices=list(TEST_MAPS.keys()),
                        help="Test only this map (default: all)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show per-class metrics for all maps")
    parser.add_argument("--unet", action="store_true",
                        help="Also test U-Net predictions")
    parser.add_argument("--json", action="store_true",
                        help="Output results as JSON")
    args = parser.parse_args()

    maps_to_test = TEST_MAPS
    if args.map:
        maps_to_test = {args.map: TEST_MAPS[args.map]}

    all_results = {}
    total_passed = 0
    total_failed = 0
    all_messages = []

    for map_name, config in maps_to_test.items():
        desc = config["description"]
        all_messages.append(f"\n{map_name}: {desc}")

        # HSV classifier test
        passed, metrics, messages = test_map_hsv(map_name, config, verbose=args.verbose)
        all_messages.extend(messages)
        all_results[f"{map_name}_hsv"] = metrics

        if passed:
            total_passed += 1
        else:
            total_failed += 1

        # Optional U-Net test
        if args.unet:
            passed_u, metrics_u, messages_u = test_map_unet(map_name, config, verbose=args.verbose)
            all_messages.extend(messages_u)
            if metrics_u:
                all_results[f"{map_name}_unet"] = metrics_u
            if passed_u:
                total_passed += 1
            else:
                total_failed += 1

    if args.json:
        print(json.dumps(all_results, indent=2))
    else:
        print("=" * 60)
        print("TERRAIN CLASSIFICATION TEST")
        print("=" * 60)
        for msg in all_messages:
            print(msg)
        print()
        print("-" * 60)
        print(f"Results: {total_passed} passed, {total_failed} failed")
        print("-" * 60)

    sys.exit(0 if total_failed == 0 else 1)


if __name__ == "__main__":
    main()
