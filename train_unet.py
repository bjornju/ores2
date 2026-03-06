#!/usr/bin/env python3
"""Train a U-Net segmentation model for orienteering map classification.

Uses segmentation_models_pytorch with a ResNet34 encoder pretrained on
ImageNet. Trains on patches extracted from orienteering maps with labels
bootstrapped from the existing HSV-based classifier output, overlaid with
manually verified trail ground truth and pixel corrections.

Usage:
    # Generate training labels first:
    python3 train_unet.py --prepare

    # Train:
    python3 train_unet.py --train --epochs 50

    # Predict on a new map:
    python3 train_unet.py --predict data/map_composite_51700.png --out data/unet_pred_trekv1.png

    # Evaluate:
    python3 train_unet.py --evaluate
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# ── Class mapping ──────────────────────────────────────────────────────
# Map our 17 HSV-classifier terrain types to a reduced set for U-Net.
# The U-Net predicts these classes directly from RGB pixels.

UNET_CLASSES = [
    "forest",       # 0 - white_forest (dominant, runnable)
    "open",         # 1 - open + open_rough (yellow areas)
    "light_green",  # 2 - light_green + medium_green (slow/walk forest)
    "dark_green",   # 3 - dark_green (fight/dense) + forbidden (dark green zones)
    "water",        # 4 - water/lake
    "marsh",        # 5 - marsh/wetland
    "other",        # 6 - anything not area terrain (ignored during training)
]

NUM_CLASSES = len(UNET_CLASSES)

# Label value used internally during label generation to mark linear
# features (trails, roads, contour lines, black symbols) before they
# are inpainted with the nearest area terrain class.  After inpainting,
# no pixels should have this value.  Kept in the loss function as a
# safety net (ignore_index=255).
IGNORE_LABEL = 255

# Mapping from HSV classifier type index to U-Net class index.
# Linear features map to IGNORE_LABEL so they are masked during training.
HSV_TO_UNET = {
    "white_forest": 0,         # forest
    "open": 1,                 # open
    "open_rough": 1,           # open (merged)
    "light_green": 2,          # light_green
    "medium_green": 2,         # light_green (merged)
    "dark_green": 3,           # dark_green
    "water": 4,                # water
    "marsh": 5,                # marsh
    "road": IGNORE_LABEL,      # linear feature → ignore
    "trail": IGNORE_LABEL,     # linear feature → ignore
    "contour": IGNORE_LABEL,   # linear feature → ignore
    "black_symbol": IGNORE_LABEL,  # structural feature → ignore
    "forbidden": 3,            # forbidden → dark_green (area feature)
    "meridian": IGNORE_LABEL,  # structural → ignore
    "purple": IGNORE_LABEL,    # overprint → ignore
    "gray": IGNORE_LABEL,      # gray (buildings/paved) → ignore
    "unclassified": 6,         # other
}

# Display colors for U-Net prediction visualization
UNET_COLORS = [
    (255, 255, 255),  # forest - white
    (255, 220, 50),   # open - yellow
    (180, 220, 160),  # light_green
    (40, 120, 40),    # dark_green
    (0, 160, 220),    # water - blue
    (0, 200, 255),    # marsh - cyan
    (160, 160, 160),  # other - gray
]


# ── Dataset ────────────────────────────────────────────────────────────

class MapPatchDataset(Dataset):
    """Dataset of random patches from orienteering maps with labels."""

    def __init__(self, maps_dir, patch_size=256, patches_per_map=500,
                 augment=True, split="train", val_fraction=0.15):
        """
        Args:
            maps_dir: Directory containing map images and label arrays.
            patch_size: Size of square patches to extract.
            patches_per_map: Number of patches to extract per map per epoch.
            augment: Whether to apply data augmentation.
            split: "train" or "val".
            val_fraction: Fraction of patches reserved for validation.
        """
        self.patch_size = patch_size
        self.augment = augment and (split == "train")
        self.split = split

        # Find all prepared map/label pairs
        self.maps = []
        maps_dir = Path(maps_dir)
        for label_path in sorted(maps_dir.glob("labels_*.npy")):
            name = label_path.stem.replace("labels_", "")
            # Find corresponding map image
            map_path = None
            for ext in [".png", ".jpg", ".jpeg"]:
                candidate = maps_dir / f"map_{name}{ext}"
                if candidate.exists():
                    map_path = candidate
                    break
            if map_path is None:
                print(f"  Warning: no map image found for {label_path}")
                continue
            self.maps.append({
                "name": name,
                "map_path": str(map_path),
                "label_path": str(label_path),
            })

        if not self.maps:
            raise ValueError(f"No map/label pairs found in {maps_dir}")

        print(f"  Found {len(self.maps)} maps for {split}")

        # Load all maps and labels into memory (they're small enough)
        self.images = []
        self.labels = []
        for m in self.maps:
            img = np.array(Image.open(m["map_path"]).convert("RGB"))
            label = np.load(m["label_path"])
            self.images.append(img)
            self.labels.append(label)
            print(f"    {m['name']}: {img.shape[1]}x{img.shape[0]}, "
                  f"label shape {label.shape}")

        # Pre-generate patch locations for deterministic val split
        self.patches = []
        rng = np.random.RandomState(42)
        for mi, (img, label) in enumerate(zip(self.images, self.labels)):
            h, w = img.shape[:2]
            n_total = patches_per_map
            for _ in range(n_total):
                y = rng.randint(0, h - patch_size)
                x = rng.randint(0, w - patch_size)
                self.patches.append((mi, y, x))

        # Split train/val deterministically
        n_val = int(len(self.patches) * val_fraction)
        if split == "val":
            self.patches = self.patches[:n_val]
        else:
            self.patches = self.patches[n_val:]

        print(f"  {split}: {len(self.patches)} patches")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        mi, y, x = self.patches[idx]
        ps = self.patch_size
        img = self.images[mi][y:y+ps, x:x+ps]  # (H, W, 3) uint8
        label = self.labels[mi][y:y+ps, x:x+ps]  # (H, W) uint8

        # Data augmentation
        if self.augment:
            # Random horizontal flip
            if np.random.random() > 0.5:
                img = img[:, ::-1].copy()
                label = label[:, ::-1].copy()
            # Random vertical flip
            if np.random.random() > 0.5:
                img = img[::-1].copy()
                label = label[::-1].copy()
            # Random 90° rotation
            k = np.random.randint(4)
            if k > 0:
                img = np.rot90(img, k).copy()
                label = np.rot90(label, k).copy()
            # Random brightness/contrast jitter (small, maps have
            # standardized but slightly varying colors)
            if np.random.random() > 0.5:
                brightness = np.random.uniform(0.9, 1.1)
                contrast = np.random.uniform(0.9, 1.1)
                img = img.astype(np.float32)
                img = (img - 128) * contrast + 128 * brightness
                img = np.clip(img, 0, 255).astype(np.uint8)

        # Convert to tensors
        # Image: (3, H, W) float32, normalized to [0, 1]
        img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        label_tensor = torch.from_numpy(label.astype(np.int64))

        return img_tensor, label_tensor


# ── Marsh area fill ────────────────────────────────────────────────────

# Marsh on orienteering maps (ISOM 310) is rendered as horizontal blue
# stripes on white background.  The stripes are ~3px tall (1px water +
# 1px marsh edge on each side) with ~16-19px white gaps between them.
# The HSV classifier detects only the stripe pixels; the white gaps are
# labeled forest.  For training the U-Net we want the entire marsh area
# labeled as marsh so the model learns the area semantics.
#
# Strategy: for every column, look for periodic marsh+water stripes.
# Where at least N stripes appear within a vertical window, fill all
# background pixels between the first and last stripe with marsh.
# "Background" = forest or water (classes 0, 4).  All other classes
# (trail, road, black_symbol, contour, open, light_green, etc.) are
# preserved — a trail through a marsh is still a trail.

# Classes that should NOT be overwritten by marsh fill.
# Everything except forest and water is preserved.
_MARSH_OVERWRITABLE = frozenset({0, 4})  # forest=0, water=4

# Vertical dilation radius for connecting marsh stripes.
# Marsh stripes are ~18px apart; half-gap = 9px.  Use 10 to be safe.
_MARSH_DILATE_RADIUS = 10

# Minimum number of actual marsh pixels (class 5) in a connected
# component of the dilated mask for it to qualify as a marsh area.
# This prevents isolated water pixels from being promoted to marsh.
_MARSH_MIN_MARSH_PX = 6


def _fill_marsh_areas(label: np.ndarray) -> np.ndarray:
    """Fill gaps between marsh stripes so entire marsh areas are labeled.

    Marsh (ISOM 310) is rendered as horizontal blue stripes with white gaps.
    The HSV classifier labels only the stripe pixels; the white gaps are
    labeled forest.  This function detects areas with periodic marsh stripes
    and fills the gaps so the entire area is labeled marsh.

    Features like trails, roads, symbols crossing through marsh are
    preserved (not overwritten).

    Algorithm:
      1. Dilate marsh+water pixels vertically by _MARSH_DILATE_RADIUS.
         This bridges the ~18px gaps between stripes.
      2. Find connected components in the dilated mask.
      3. Keep only components that contain enough actual marsh pixels
         (not just water) — this prevents lakes from being labeled marsh.
      4. Within qualifying components, overwrite only background pixels
         (forest, water) with marsh.  All other classes are preserved.
    """
    from scipy import ndimage

    h, w = label.shape
    marsh_idx = UNET_CLASSES.index("marsh")
    water_idx = UNET_CLASSES.index("water")

    # Seed: only marsh pixels (NOT water — including water as seed
    # would cause lakes adjacent to marsh to be absorbed)
    seed = label == marsh_idx

    if seed.sum() == 0:
        return label

    # Dilate vertically to bridge gaps between stripes.
    # A 1D vertical kernel of size (2*radius+1) × 1.
    kernel_h = 2 * _MARSH_DILATE_RADIUS + 1
    struct_v = np.ones((kernel_h, 1), dtype=bool)
    dilated = ndimage.binary_dilation(seed, structure=struct_v)

    # Find connected components in the dilated mask
    labeled_regions, n_regions = ndimage.label(dilated)

    # For each component, check if it has enough actual marsh pixels
    filled = label.copy()
    n_filled = 0
    for region_id in range(1, n_regions + 1):
        region_mask = labeled_regions == region_id

        # Count actual marsh pixels (not just water) in this region
        marsh_in_region = np.sum((label == marsh_idx) & region_mask)

        if marsh_in_region < _MARSH_MIN_MARSH_PX:
            continue  # Not enough marsh — likely just a lake/pond

        # Fill overwritable pixels within this region with marsh
        fill_mask = region_mask & np.isin(label, list(_MARSH_OVERWRITABLE))
        filled[fill_mask] = marsh_idx
        n_filled += int(fill_mask.sum())

    if n_filled > 0:
        print(f"  Marsh area fill: {n_filled:,} pixels reclassified "
              f"(forest/water → marsh)")

    return filled


def _reclassify_buildings(label: np.ndarray,
                          img: np.ndarray) -> np.ndarray:
    """Reclassify building interiors to dark_green (impassable area).

    Buildings on orienteering maps have a distinctive gray fill color
    (RGB ≈ 128,128,131) with black outlines (ISOM 521/526).  The HSV
    classifier labels them as IGNORE_LABEL (they were 'road'/'gray').
    For area terrain they are impassable, so classify as dark_green.
    """
    r = img[:, :, 0].astype(np.int16)
    g = img[:, :, 1].astype(np.int16)
    b = img[:, :, 2].astype(np.int16)

    dark_green_idx = UNET_CLASSES.index("dark_green")

    result = label.copy()

    # Building gray (128,128,131 ±5) — currently IGNORE_LABEL → dark_green
    building_gray = (
        (np.abs(r - 128) <= 5) &
        (np.abs(g - 128) <= 5) &
        (np.abs(b - 131) <= 5) &
        (label == IGNORE_LABEL)
    )
    n_buildings = int(building_gray.sum())
    if n_buildings > 0:
        result[building_gray] = dark_green_idx
        print(f"  Building reclassification: {n_buildings:,} pixels "
              f"(ignore → dark_green)")

    return result


def _inpaint_ignored_pixels(label: np.ndarray) -> np.ndarray:
    """Replace IGNORE_LABEL pixels with nearest area terrain class.

    Linear features (contour lines, roads, trails, symbols) are marked as
    IGNORE_LABEL.  Instead of leaving them masked during training (which
    causes the model to default-predict 'open' for those pixels), we fill
    them with the nearest valid area terrain class.  This teaches the model
    what terrain lies *underneath* linear features.

    Uses scipy's distance_transform_edt with return_indices to efficiently
    find the nearest non-ignored pixel for every ignored pixel.
    """
    from scipy import ndimage

    ignore_mask = (label == IGNORE_LABEL)
    n_ignore = int(np.sum(ignore_mask))
    if n_ignore == 0:
        return label

    result = label.copy()

    # distance_transform_edt computes distance from each True pixel to
    # the nearest False pixel, and return_indices gives the coordinates
    # of that nearest False pixel.
    _, nearest_idx = ndimage.distance_transform_edt(
        ignore_mask, return_distances=True, return_indices=True
    )

    # nearest_idx has shape (2, H, W) — [0] = row indices, [1] = col indices
    # For each ignored pixel, look up the label of its nearest non-ignored pixel
    result[ignore_mask] = label[nearest_idx[0][ignore_mask],
                                nearest_idx[1][ignore_mask]]

    print(f"  Inpainted {n_ignore:,} ignored pixels with nearest area terrain")
    return result


# ── Label generation ───────────────────────────────────────────────────

def generate_labels(map_path, name, output_dir, trails_path=None,
                    corrections_path=None, unet_corrections_path=None,
                    roads_path=None, forbidden_path=None):
    """Generate U-Net training labels from HSV classifier output.

    The hybrid approach: U-Net only classifies area terrain (forest, open,
    light_green, dark_green, water, marsh).  Linear features (trails, roads,
    contours, black symbols) are first identified, then inpainted with the
    nearest surrounding area terrain class so the model learns what terrain
    lies underneath them.

    Manual trail/road/forbidden annotations are NOT overlaid — those features
    are handled by the HSV structural classifier instead.
    """
    from classify_map import classify_pixels, extract_linear_features

    print(f"Generating labels for {name} from {map_path}")
    img = Image.open(map_path).convert("RGB")
    img_array = np.array(img)
    h, w = img_array.shape[:2]

    # Run HSV classifier
    result, type_names = classify_pixels(img_array)
    result, stats = extract_linear_features(result, type_names, img_array)

    # Build mapping from HSV type indices to U-Net class indices
    type_idx = {n: i for i, n in enumerate(type_names)}
    hsv_to_unet_idx = np.full(len(type_names), IGNORE_LABEL, dtype=np.uint8)
    for hsv_name, unet_idx in HSV_TO_UNET.items():
        if hsv_name in type_idx:
            hsv_to_unet_idx[type_idx[hsv_name]] = unet_idx

    # Map result array to U-Net classes
    label = hsv_to_unet_idx[result]

    # ── Fill marsh areas ───────────────────────────────────────────────
    label = _fill_marsh_areas(label)

    # ── Reclassify buildings ───────────────────────────────────────────
    # Buildings have gray fill → currently IGNORE_LABEL.  Reclassify
    # as dark_green (impassable area terrain).
    label = _reclassify_buildings(label, img_array)

    # ── Inpaint linear features ───────────────────────────────────────
    # Replace IGNORE_LABEL pixels (linear features like contour lines,
    # roads, trails, black symbols) with the nearest area terrain class.
    # This teaches the model what area terrain lies *underneath* linear
    # features instead of leaving gaps that the model can't learn from.
    label = _inpaint_ignored_pixels(label)

    # Apply manual corrections (only area terrain corrections are useful)
    if corrections_path and os.path.exists(corrections_path):
        with open(corrections_path) as f:
            corrections = json.load(f)
        n_corrections = 0
        corr_list = (corrections.values() if isinstance(corrections, dict)
                     else corrections)
        for corr in corr_list:
            px, py = corr["x"], corr["y"]
            new_type = corr.get("correct_type", corr.get("to",
                        corr.get("corrected_to")))
            if new_type and new_type in HSV_TO_UNET:
                unet_idx = HSV_TO_UNET[new_type]
                if unet_idx == IGNORE_LABEL:
                    continue  # Skip corrections to linear features
                radius = corr.get("radius", 3)
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if dx*dx + dy*dy <= radius*radius:
                            yy, xx = py + dy, px + dx
                            if 0 <= yy < h and 0 <= xx < w:
                                label[yy, xx] = unet_idx
                                n_corrections += 1
        print(f"  Applied {len(list(corr_list))} corrections "
              f"({n_corrections} pixels)")

    # Apply U-Net corrections (only area terrain corrections)
    if unet_corrections_path and os.path.exists(unet_corrections_path):
        with open(unet_corrections_path) as f:
            unet_corrections = json.load(f)
        n_unet_corr = 0
        corr_list = (unet_corrections.values()
                     if isinstance(unet_corrections, dict)
                     else unet_corrections)
        for corr in corr_list:
            px, py = corr["x"], corr["y"]
            new_type = corr.get("correct_type", corr.get("to",
                        corr.get("corrected_to")))
            if new_type and new_type in HSV_TO_UNET:
                unet_idx = HSV_TO_UNET[new_type]
                if unet_idx == IGNORE_LABEL:
                    continue  # Skip corrections to linear features
                radius = corr.get("radius", 3)
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if dx*dx + dy*dy <= radius*radius:
                            yy, xx = py + dy, px + dx
                            if 0 <= yy < h and 0 <= xx < w:
                                label[yy, xx] = unet_idx
                                n_unet_corr += 1
        print(f"  Applied {len(list(corr_list))} U-Net corrections "
              f"({n_unet_corr} pixels)")

    # Print ignore pixel stats
    n_ignore = int(np.sum(label == IGNORE_LABEL))
    print(f"  Ignored pixels (linear features): {n_ignore:,} "
          f"({n_ignore/(h*w)*100:.1f}%)")

    # Save label array and a copy of the map image
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"labels_{name}.npy", label)

    # Copy/symlink map image with standardized name
    map_dest = output_dir / f"map_{name}.png"
    if not map_dest.exists():
        # Save as PNG (convert from RGBA if needed)
        img.save(str(map_dest))

    # Print class distribution
    print(f"  Label distribution:")
    total = h * w
    for ci, cname in enumerate(UNET_CLASSES):
        count = int(np.sum(label == ci))
        if count > 0:
            print(f"    {ci:2d} {cname:15s} {count:>10,} px "
                  f"({count/total*100:5.2f}%)")
    # Also show ignore count
    n_ignore = int(np.sum(label == IGNORE_LABEL))
    if n_ignore > 0:
        print(f"   255 {'IGNORE':15s} {n_ignore:>10,} px "
              f"({n_ignore/total*100:5.2f}%)")

    # Save a colored visualization of the labels
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    for ci, color in enumerate(UNET_COLORS):
        mask = label == ci
        vis[mask] = color
    # Ignored pixels shown as dark magenta
    vis[label == IGNORE_LABEL] = (100, 0, 100)
    Image.fromarray(vis).save(
        str(output_dir / f"labels_vis_{name}.png"))
    print(f"  Label visualization saved: {output_dir}/labels_vis_{name}.png")

    return label


# ── Model ──────────────────────────────────────────────────────────────

def create_model(num_classes=NUM_CLASSES, encoder="resnet34"):
    """Create U-Net model with pretrained encoder."""
    import segmentation_models_pytorch as smp
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes,
    )
    return model


# ── Class weights ──────────────────────────────────────────────────────

def compute_class_weights(labels_dir):
    """Compute inverse-frequency class weights from label arrays.

    Rare classes get higher weight to compensate for class imbalance.
    Forest (dominant) gets lower weight.  Pixels labeled IGNORE_LABEL
    (255) are excluded from counting.
    """
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for label_path in Path(labels_dir).glob("labels_*.npy"):
        label = np.load(label_path)
        for ci in range(NUM_CLASSES):
            counts[ci] += np.sum(label == ci)

    # Inverse frequency, normalized
    total = counts.sum()
    weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    for ci in range(NUM_CLASSES):
        if counts[ci] > 0:
            freq = counts[ci] / total
            # Use sqrt of inverse frequency to avoid extreme weights
            weights[ci] = 1.0 / np.sqrt(freq)
        else:
            weights[ci] = 0.0

    # Normalize so mean weight = 1.0
    weights /= weights[weights > 0].mean()

    print("Class weights:")
    for ci, cname in enumerate(UNET_CLASSES):
        print(f"  {ci:2d} {cname:15s} count={counts[ci]:>12,}  "
              f"weight={weights[ci]:.3f}")

    return torch.from_numpy(weights)


# ── Training ───────────────────────────────────────────────────────────

def train(args):
    """Train the U-Net model."""
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cpu")
    print(f"Using device: {device}")

    labels_dir = args.labels_dir
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Create datasets
    print("Loading training data...")
    train_dataset = MapPatchDataset(
        labels_dir, patch_size=args.patch_size,
        patches_per_map=args.patches_per_map,
        augment=True, split="train",
        val_fraction=args.val_fraction)
    val_dataset = MapPatchDataset(
        labels_dir, patch_size=args.patch_size,
        patches_per_map=args.patches_per_map,
        augment=False, split="val",
        val_fraction=args.val_fraction)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=0, pin_memory=True)

    # Create model
    print("Creating model...")
    model = create_model(NUM_CLASSES, args.encoder)
    model = model.to(device)

    # Compute class weights
    weights = compute_class_weights(labels_dir).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_LABEL)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    # Resume from checkpoint if available
    start_epoch = 0
    best_val_iou = 0.0
    checkpoint_path = model_dir / "latest.pth"
    if checkpoint_path.exists() and not args.fresh:
        print(f"Resuming from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device,
                          weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_val_iou = ckpt.get("best_val_iou", 0.0)
        print(f"  Resumed at epoch {start_epoch}, "
              f"best val IoU: {best_val_iou:.4f}")

    # Training loop
    print(f"\nTraining for {args.epochs} epochs "
          f"(from epoch {start_epoch})...")
    print(f"  Patches: {len(train_dataset)} train, "
          f"{len(val_dataset)} val")
    print(f"  Batch size: {args.batch_size}, "
          f"LR: {args.lr}, Encoder: {args.encoder}")
    print()

    for epoch in range(start_epoch, args.epochs):
        # ── Train ──
        model.train()
        train_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)  # (B, C, H, W)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        train_loss /= max(n_batches, 1)
        train_time = time.time() - t0

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        val_batches = 0
        # Per-class IoU tracking
        intersection = torch.zeros(NUM_CLASSES, device=device)
        union = torch.zeros(NUM_CLASSES, device=device)

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                val_batches += 1

                # Compute IoU (skip ignored pixels)
                preds = outputs.argmax(dim=1)  # (B, H, W)
                valid = (labels != IGNORE_LABEL)
                for ci in range(NUM_CLASSES):
                    pred_ci = (preds == ci) & valid
                    true_ci = (labels == ci) & valid
                    intersection[ci] += (pred_ci & true_ci).sum()
                    union[ci] += (pred_ci | true_ci).sum()

        val_loss /= max(val_batches, 1)

        # Per-class IoU
        iou = intersection / (union + 1e-8)
        mean_iou = iou[union > 0].mean().item()

        scheduler.step()

        # Print progress
        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  "
              f"mIoU={mean_iou:.4f}  "
              f"lr={lr:.6f}  "
              f"({train_time:.1f}s)")

        # Per-class IoU every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            print("  Per-class IoU:")
            for ci, cname in enumerate(UNET_CLASSES):
                if union[ci] > 0:
                    print(f"    {cname:15s} {iou[ci].item():.4f}")

        # Save checkpoint
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_iou": max(best_val_iou, mean_iou),
            "args": vars(args),
        }
        torch.save(ckpt, checkpoint_path)

        # Save best model
        if mean_iou > best_val_iou:
            best_val_iou = mean_iou
            torch.save(ckpt, model_dir / "best.pth")
            print(f"  ★ New best model: mIoU={mean_iou:.4f}")

    print(f"\nTraining complete. Best val mIoU: {best_val_iou:.4f}")
    print(f"Model saved: {model_dir}/best.pth")


# ── Prediction ─────────────────────────────────────────────────────────

def predict_map(model, img_array, device, patch_size=256, overlap=64):
    """Predict segmentation for a full map image using sliding window.

    Uses overlapping patches with soft voting to avoid seam artifacts.
    """
    h, w = img_array.shape[:2]
    stride = patch_size - overlap

    # Output accumulator (per-class logit sum + count)
    logit_sum = np.zeros((NUM_CLASSES, h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    model.eval()
    n_patches = 0

    with torch.no_grad():
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                patch = img_array[y:y+patch_size, x:x+patch_size]
                patch_tensor = torch.from_numpy(
                    patch.transpose(2, 0, 1)).float() / 255.0
                patch_tensor = patch_tensor.unsqueeze(0).to(device)

                logits = model(patch_tensor)  # (1, C, H, W)
                logits = logits.squeeze(0).cpu().numpy()  # (C, H, W)

                logit_sum[:, y:y+patch_size, x:x+patch_size] += logits
                count[y:y+patch_size, x:x+patch_size] += 1.0
                n_patches += 1

        # Handle right and bottom edges
        if (w - patch_size) % stride != 0:
            x = w - patch_size
            for y in range(0, h - patch_size + 1, stride):
                patch = img_array[y:y+patch_size, x:x+patch_size]
                patch_tensor = torch.from_numpy(
                    patch.transpose(2, 0, 1)).float() / 255.0
                patch_tensor = patch_tensor.unsqueeze(0).to(device)
                logits = model(patch_tensor).squeeze(0).cpu().numpy()
                logit_sum[:, y:y+patch_size, x:x+patch_size] += logits
                count[y:y+patch_size, x:x+patch_size] += 1.0
                n_patches += 1

        if (h - patch_size) % stride != 0:
            y = h - patch_size
            for x in range(0, w - patch_size + 1, stride):
                patch = img_array[y:y+patch_size, x:x+patch_size]
                patch_tensor = torch.from_numpy(
                    patch.transpose(2, 0, 1)).float() / 255.0
                patch_tensor = patch_tensor.unsqueeze(0).to(device)
                logits = model(patch_tensor).squeeze(0).cpu().numpy()
                logit_sum[:, y:y+patch_size, x:x+patch_size] += logits
                count[y:y+patch_size, x:x+patch_size] += 1.0
                n_patches += 1

        # Bottom-right corner
        if ((w - patch_size) % stride != 0 and
                (h - patch_size) % stride != 0):
            y, x = h - patch_size, w - patch_size
            patch = img_array[y:y+patch_size, x:x+patch_size]
            patch_tensor = torch.from_numpy(
                patch.transpose(2, 0, 1)).float() / 255.0
            patch_tensor = patch_tensor.unsqueeze(0).to(device)
            logits = model(patch_tensor).squeeze(0).cpu().numpy()
            logit_sum[:, y:y+patch_size, x:x+patch_size] += logits
            count[y:y+patch_size, x:x+patch_size] += 1.0
            n_patches += 1

    print(f"  Predicted {n_patches} patches")

    # Average logits and take argmax
    count = np.maximum(count, 1e-8)
    avg_logits = logit_sum / count[np.newaxis, :, :]
    prediction = avg_logits.argmax(axis=0).astype(np.uint8)

    return prediction


def predict(args):
    """Predict segmentation for a map image."""
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cpu")

    # Load model
    model_path = Path(args.model_dir) / "best.pth"
    if not model_path.exists():
        model_path = Path(args.model_dir) / "latest.pth"
    print(f"Loading model from {model_path}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model = create_model(NUM_CLASSES,
                         ckpt.get("args", {}).get("encoder", "resnet34"))
    model.load_state_dict(ckpt["model"])
    model = model.to(device)

    # Load map
    print(f"Loading map: {args.predict}")
    img = Image.open(args.predict).convert("RGB")
    img_array = np.array(img)
    print(f"  Size: {img_array.shape[1]}x{img_array.shape[0]}")

    # Predict
    t0 = time.time()
    prediction = predict_map(model, img_array, device,
                             patch_size=args.patch_size)
    elapsed = time.time() - t0
    print(f"  Prediction time: {elapsed:.1f}s")

    # Save prediction
    out_path = args.out or args.predict.replace(".png", "_unet_pred.png")
    # Save raw prediction as numpy
    np.save(out_path.replace(".png", ".npy"), prediction)

    # Save colored visualization
    h, w = prediction.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    for ci, color in enumerate(UNET_COLORS):
        mask = prediction == ci
        vis[mask] = color
    Image.fromarray(vis).save(out_path)
    print(f"  Prediction saved: {out_path}")

    # Print class distribution
    total = h * w
    print("  Class distribution:")
    for ci, cname in enumerate(UNET_CLASSES):
        count = int(np.sum(prediction == ci))
        if count > 0:
            print(f"    {ci:2d} {cname:15s} {count:>10,} px "
                  f"({count/total*100:5.2f}%)")


# ── Prepare ────────────────────────────────────────────────────────────

# Known map configurations for label generation
MAP_CONFIGS = {
    "arsta": {
        "map": "data/map_composite_52779.png",
        "trails": "data/trails_arsta.json",
        "roads": None,
        "forbidden": None,
        "corrections": "data/corrections_arsta.json",
        "unet_corrections": "data/unet_corrections_arsta.json",
    },
    "trekv1": {
        "map": "data/map_composite_51700.png",
        "trails": "data/trails_trekv1.json",
        "roads": "data/roads_trekv1.json",
        "forbidden": "data/forbidden_trekv1.json",
        "corrections": None,
        "unet_corrections": "data/unet_corrections_trekv1.json",
    },
    "trekv3": {
        "map": "data/map_composite_51702.png",
        "trails": None,
        "roads": None,
        "forbidden": None,
        "corrections": None,
        "unet_corrections": "data/unet_corrections_trekv3.json",
    },
    "gotland": {
        "map": "data/map_composite_161621.png",
        "trails": None,
        "roads": None,
        "forbidden": None,
        "corrections": None,
        "unet_corrections": "data/unet_corrections_gotland.json",
    },
    # New Stockholm maps for training diversity
    "sumpsommar": {
        "map": "data/map_composite_135109.png",
        "trails": None,
        "roads": "data/roads_sumpsommar.json",
        "forbidden": "data/forbidden_sumpsommar.json",
        "corrections": None,
        "unet_corrections": None,
    },
    "taby": {
        "map": "data/map_composite_139563.png",
        "trails": None,
        "roads": "data/roads_taby.json",
        "forbidden": "data/forbidden_taby.json",
        "corrections": None,
        "unet_corrections": None,
    },
    "osteraker": {
        "map": "data/map_composite_138575.png",
        "trails": None,
        "roads": None,
        "forbidden": None,
        "corrections": None,
        "unet_corrections": None,
    },
    "november": {
        "map": "data/map_composite_142352.png",
        "trails": None,
        "roads": None,
        "forbidden": None,
        "corrections": None,
        "unet_corrections": None,
    },
    "dm_medel": {
        "map": "data/map_composite_135654.png",
        "trails": None,
        "roads": "data/roads_dm_medel.json",
        "forbidden": "data/forbidden_dm_medel.json",
        "corrections": None,
        "unet_corrections": None,
    },
    "jarla": {
        "map": "data/map_composite_126953.png",
        "trails": None,
        "roads": None,
        "forbidden": None,
        "corrections": None,
        "unet_corrections": None,
    },
}


def prepare(args):
    """Generate training labels for all available maps."""
    output_dir = Path(args.labels_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    maps_to_prepare = args.maps if args.maps else list(MAP_CONFIGS.keys())

    for name in maps_to_prepare:
        if name in MAP_CONFIGS:
            cfg = MAP_CONFIGS[name]
            if not os.path.exists(cfg["map"]):
                print(f"Skipping {name}: map file not found ({cfg['map']})")
                continue
            generate_labels(
                cfg["map"], name, str(output_dir),
                trails_path=cfg.get("trails"),
                corrections_path=cfg.get("corrections"),
                unet_corrections_path=cfg.get("unet_corrections"),
                roads_path=cfg.get("roads"),
                forbidden_path=cfg.get("forbidden"))
        else:
            print(f"Unknown map: {name}")
    print("\nDone. Labels saved to:", output_dir)


# ── Main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train U-Net for orienteering map segmentation")

    parser.add_argument("--prepare", action="store_true",
                        help="Generate training labels from HSV classifier")
    parser.add_argument("--train", action="store_true",
                        help="Train the model")
    parser.add_argument("--predict", type=str, default=None,
                        help="Predict segmentation for a map image")
    parser.add_argument("--evaluate", action="store_true",
                        help="Evaluate model on validation set")

    # Prepare options
    parser.add_argument("--maps", nargs="+", default=None,
                        help="Specific maps to prepare (default: all)")

    # Data options
    parser.add_argument("--labels-dir", default="data/unet_labels",
                        help="Directory for label arrays (default: "
                        "data/unet_labels)")
    parser.add_argument("--model-dir", default="models",
                        help="Directory for model checkpoints")

    # Training options
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--patch-size", type=int, default=256,
                        help="Patch size for training")
    parser.add_argument("--patches-per-map", type=int, default=500,
                        help="Number of patches per map per epoch")
    parser.add_argument("--val-fraction", type=float, default=0.15,
                        help="Fraction of patches for validation")
    parser.add_argument("--encoder", default="resnet34",
                        help="Encoder backbone (default: resnet34)")
    parser.add_argument("--fresh", action="store_true",
                        help="Start training from scratch (ignore checkpoint)")

    # Predict options
    parser.add_argument("--out", type=str, default=None,
                        help="Output path for prediction")

    args = parser.parse_args()

    if args.prepare:
        prepare(args)
    elif args.train:
        train(args)
    elif args.predict:
        predict(args)
    elif args.evaluate:
        print("TODO: evaluation")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
