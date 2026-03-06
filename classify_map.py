#!/usr/bin/env python3
"""
Orienteering map feature extraction tool.

Analyzes an orienteering map image and classifies every pixel into terrain
categories based on ISOM 2017 color specifications. Detects both area features
(forest, open land, vegetation density) and linear features (roads, trails,
water features).

Output:
  - Color-coded classification PNG (each terrain type = distinct color)
  - JSON summary with area percentages and detected features

Usage:
    python3 classify_map.py data/map_composite_52779.png
    python3 classify_map.py data/map_composite_161621.png --name gotland
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image


# =============================================================================
# ISOM 2017 color layers — what the map printer puts down
#
# Orienteering maps are printed in specific spot colors. On a rasterized/screen
# map these blend into RGB values. We classify each pixel into the most likely
# ISOM color layer based on HSV analysis.
#
# The categories below are ordered by priority for the runner's perspective:
# what terrain am I running through?
# =============================================================================

# Classification output categories
TERRAIN_TYPES = {
    # Area features (what you run on/through)
    "white_forest":  {"color": (255, 255, 255), "desc": "Runnable forest (white)"},
    "open":          {"color": (255, 220, 50),  "desc": "Open land (yellow)"},
    "open_rough":    {"color": (255, 200, 0),   "desc": "Rough open / semi-open"},
    "light_green":   {"color": (180, 220, 160), "desc": "Slow run forest (light green)"},
    "medium_green":  {"color": (100, 180, 80),  "desc": "Walk forest (medium green)"},
    "dark_green":    {"color": (40, 120, 40),   "desc": "Fight / dense forest (dark green)"},
    "forbidden":     {"color": (80, 0, 0),      "desc": "Forbidden / off-limits (olive green)"},
    "water":         {"color": (0, 160, 220),   "desc": "Water / lake"},
    "marsh":         {"color": (0, 200, 255),   "desc": "Marsh / wetland"},

    # Linear features (what you run on/along)
    "road":          {"color": (180, 100, 40),  "desc": "Road / paved path (brown)"},
    "trail":         {"color": (255, 0, 200),   "desc": "Trail / path (black dashed)"},
    "contour":       {"color": (200, 160, 120), "desc": "Contour line (brown)"},

    # Other map features
    "black_symbol":  {"color": (30, 30, 30),    "desc": "Black symbol (rock, cliff, fence, etc.)"},
    "meridian":      {"color": (100, 100, 200),  "desc": "Magnetic north line (map furniture)"},
    "purple":        {"color": (180, 50, 180),  "desc": "Course overprint (purple/magenta)"},
    "gray":          {"color": (160, 160, 160), "desc": "Gray (rock face fill, paved area)"},

    # Fallback
    "unclassified":  {"color": (255, 0, 255),   "desc": "Could not classify"},
}


def classify_pixels(img_array):
    """Classify every pixel in the map image into a terrain type.

    Uses HSV color space analysis based on ISOM 2017 spot color specifications.
    Returns an array of terrain type indices (same height x width as input).

    The classification works in stages:
    1. Convert to HSV
    2. Apply rules in priority order (most distinctive colors first)
    """
    h, w = img_array.shape[:2]
    t0 = time.time()

    # Convert to HSV (0-360 hue, 0-100 sat/val percentages)
    r, g, b = img_array[:, :, 0].astype(float), img_array[:, :, 1].astype(float), img_array[:, :, 2].astype(float)
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc

    # Value (0-100)
    val = maxc / 2.55  # scale to 0-100

    # Saturation (0-100)
    sat = np.zeros_like(val)
    mask_nz = maxc > 0
    sat[mask_nz] = (delta[mask_nz] / maxc[mask_nz]) * 100

    # Hue (0-360)
    hue = np.zeros_like(val)
    mask_delta = delta > 0
    # Red is max
    mask_r = mask_delta & (maxc == r)
    hue[mask_r] = (60 * ((g[mask_r] - b[mask_r]) / delta[mask_r])) % 360
    # Green is max
    mask_g = mask_delta & (maxc == g) & ~mask_r
    hue[mask_g] = (60 * ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 120) % 360
    # Blue is max
    mask_b = mask_delta & (maxc == b) & ~mask_r & ~mask_g
    hue[mask_b] = (60 * ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 240) % 360

    print(f"  HSV conversion: {time.time()-t0:.2f}s")

    # Build terrain type index array
    # 0 = white_forest (default)
    type_names = list(TERRAIN_TYPES.keys())
    type_idx = {name: i for i, name in enumerate(type_names)}
    result = np.zeros((h, w), dtype=np.uint8)  # default = white_forest (idx 0)

    # --- Classification rules, applied in priority order ---
    # Later rules override earlier ones where they match.

    # 1. White forest: very low saturation, high value (the map background)
    # Already default (index 0)

    # 2. Purple overprint (course markings) — very distinctive
    #    Purple/magenta: H 280-340°, S > 30%, V > 40%
    mask_purple = (
        ((hue >= 280) | (hue <= 10)) &
        (sat > 30) &
        (val > 40) &
        (r > b * 0.7) &  # not pure blue
        (b > g)  # blue > green (distinguishes from brown)
    )
    # Refine: actual purple/magenta has R and B both high, G low
    mask_purple = mask_purple & (r > 100/2.55) & (b > 80/2.55)
    result[mask_purple] = type_idx["purple"]

    # 2b. Purple fringe (anti-aliased edges): H 280-350°, S 15-30%, V > 70%
    #     Pastel pink/purple pixels at edges of course overprint where purple
    #     blends with white background. R and B both elevated, G lower.
    mask_purple_fringe = (
        ((hue >= 280) | (hue <= 10)) &
        (sat >= 15) & (sat <= 30) &
        (val > 70) &
        (b > g) &  # still more blue than green
        (r > 100/2.55)  # R channel still elevated
    )
    result[mask_purple_fringe] = type_idx["purple"]

    # 3. Water: blue, H 170-230°, S > 40%, V > 40%
    #    Hue extended down to 170° to catch cyan-tinted water on some maps.
    #    V lowered from 50% to 40% to catch dark water pixels (deep pools,
    #    shadowed water on Gotland maps where V can be 42-50%).
    mask_water = (
        (hue >= 170) & (hue <= 230) &
        (sat > 40) &
        (val > 40)
    )
    result[mask_water] = type_idx["water"]

    # 4. Marsh: lighter blue/cyan, can overlap with water
    #    H 160-220°, S 10-65%, V > 75%
    #    S range expanded: lower bound to 10% for very pale marsh, 
    #    upper to 65% for bright cyan marsh lines on some maps.
    #    H extended to 160° for green-cyan marsh variants.
    mask_marsh = (
        (hue >= 160) & (hue <= 220) &
        (sat >= 10) & (sat <= 65) &
        (val > 75)
    )
    # Don't override solid water
    result[mask_marsh & ~mask_water] = type_idx["marsh"]

    # 4b. Dark marsh / cyan vegetation: H 160-220°, S > 20%, V 35-75%
    #     Darker cyan pixels that fall below marsh's V > 75% and water's
    #     S > 40% thresholds. Often appear on Gotland maps as dark teal
    #     marsh shading. Classify as marsh rather than leaving unclassified.
    mask_dark_marsh = (
        (hue >= 160) & (hue <= 220) &
        (sat > 20) &
        (val >= 35) & (val <= 75) &
        ~mask_water
    )
    result[mask_dark_marsh] = type_idx["marsh"]

    # 5. Dark green (fight/impassable): H 80-170°, S > 35%, V < 73%
    #    V raised to 73% (from 70%) to catch vivid green symbols on Gotland
    #    maps (e.g. RGB(45,179,86) at S 75%, V 70-72%) that sit between
    #    dark_green and light_green/bright_green rules.
    mask_dark_green = (
        (hue >= 80) & (hue <= 170) &
        (sat > 35) &
        (val < 73)
    )
    result[mask_dark_green] = type_idx["dark_green"]

    # 5b. Olive / rough open (ISOM 403): R≈G, B very low, saturated yellow-green
    #     These are yellow+green overprint pixels that appear olive-colored.
    #     H 55-90°, S > 50%, V 35-82%. Distinguished from dark green by hue
    #     and from medium green by very high saturation + low blue channel.
    # 5c. Forbidden / off-limits (ISOM 709): olive-yellow overprint.
    #     Very distinctive: H ~60° (equal R and G), S > 80%, V 50-80%,
    #     B channel very low (< 30). On urban maps (Årsta) this covers
    #     private gardens, fenced areas, etc.
    #     Must be checked before the open_rough/olive rule since they
    #     overlap in HSV space — forbidden has much higher saturation.
    mask_forbidden = (
        (hue >= 50) & (hue <= 70) &
        (sat > 80) &
        (val >= 50) & (val <= 80) &
        (b < 30)
    )
    # 5c2. Lighter forbidden variant: same olive-yellow hue but printed at
    #      lower density, giving S ~55%, V ~73%, B ~82. Mostly RGB(186,175,82).
    #      Appears on Årsta map for some private garden/fence areas.
    mask_forbidden_light = (
        (hue >= 48) & (hue <= 62) &
        (sat >= 45) & (sat <= 65) &
        (val >= 65) & (val <= 78)
    )
    mask_forbidden = mask_forbidden | mask_forbidden_light
    result[mask_forbidden] = type_idx["forbidden"]

    # 5b. Olive / rough open (ISOM 403): R≈G, B very low, saturated yellow-green
    #     These are yellow+green overprint pixels that appear olive-colored.
    #     H 55-90°, S > 50%, V 35-82%. Distinguished from dark green by hue
    #     and from medium green by very high saturation + low blue channel.
    #     V floor lowered from 60% to 35% to catch dark olive pixels
    #     (e.g. RGB(118,85,1) at H 43°, S 99%, V 46%) on forest maps.
    mask_olive = (
        (hue >= 40) & (hue <= 90) &
        (sat > 50) &
        (val >= 35) & (val <= 82) &
        (b < 80) &  # olive/yellow-green has low blue
        ~mask_forbidden
    )
    result[mask_olive] = type_idx["open_rough"]

    # 6. Medium green (walk): H 55-160°, S 20-65%, V 60-82%
    #    H lowered from 70° to 55° to catch yellow-green vegetation pixels
    #    (e.g. RGB(166,181,83) at H 63°, S 54%, V 71%) that sit between
    #    yellow open and green forest zones.
    #    S ceiling raised from 55% to 65% for H 100-160° to catch pixels like
    #    RGB(96,191,77) at H 110°, S 60%, V 75% that are clearly medium green.
    mask_med_green = (
        (hue >= 55) & (hue <= 160) &
        (sat > 20) & (sat <= 65) &
        (val >= 60) & (val <= 82)
    )
    result[mask_med_green & ~mask_dark_green & ~mask_olive & ~mask_forbidden] = type_idx["medium_green"]

    # 7. Light green (slow run): H 60-160°, S 8-55%, V > 75%
    #    S range expanded to 55% to catch bright saturated green on some maps
    #    (e.g. RGB(141,237,115) which has S ~51%, V ~93%).
    #    H ceiling extended from 150° to 160° to catch teal-green pixels
    #    (e.g. RGB(172,227,205) at H 156°, S 24%, V 89%) that sit between
    #    green vegetation and cyan marsh.
    mask_light_green = (
        (hue >= 60) & (hue <= 160) &
        (sat >= 8) & (sat <= 55) &
        (val > 75)
    )
    # Also catch very bright vivid green (S > 55%, V > 75%) — specific ISOM
    # vegetation symbols rendered at full saturation on some maps.
    mask_bright_green = (
        (hue >= 80) & (hue <= 150) &
        (sat > 55) &
        (val > 75)
    )
    result[(mask_light_green | mask_bright_green) & ~mask_dark_green & ~mask_med_green & ~mask_olive] = type_idx["light_green"]

    # 8. Open land (yellow): H 30-55°, S > 20%, V > 85%
    #    Pre-compute paved mask to exclude from open: paved areas (pale warm
    #    beige, H 18-38°, S 12-30%) overlap with open at H 30-38° but have
    #    lower saturation. Without this exclusion, paved pixels at H=30 S=28%
    #    get claimed by open first.
    mask_paved = (
        (hue >= 18) & (hue <= 38) &
        (sat >= 12) & (sat <= 30) &
        (val > 85) & (val <= 96)
    )
    mask_open = (
        (hue >= 30) & (hue <= 55) &
        (sat > 20) &
        (val > 85) &
        ~mask_paved
    )
    result[mask_open] = type_idx["open"]

    # 8b. Warm open land: H 10-30°, S 30-40%, V > 85%
    #     Trekvällars maps render open areas with a warmer (more orange/salmon)
    #     tint, e.g. RGB(218,171,139) at H 24°, S 36%, V 86%. These fall below
    #     the main open rule's H 30° floor and below road's S > 40% threshold.
    #     S floor set to 30% (not 15%) to avoid capturing pale beige concrete/
    #     paved areas on urban maps (Årsta has S ~25% paved surfaces that should
    #     remain classified as road).
    mask_warm_open = (
        (hue >= 10) & (hue <= 30) &
        (sat >= 30) & (sat <= 40) &
        (val > 85) &
        ~mask_open
    )
    result[mask_warm_open] = type_idx["open"]

    # 8c. Salmon open land: H 10-17°, S 19-30%, V > 85%
    #     Very warm/salmon-tinted open land pixels on Trekvällars maps
    #     (e.g. RGB(243,199,187) at H 13°, S 23%, V 95%). These are too red
    #     for the paved rule (H >= 18°) and too bright for contour_aa (V <= 96%).
    #     They don't overlap with Årsta paved (H ~25-35°) due to low hue.
    mask_salmon_open = (
        (hue >= 10) & (hue < 18) &
        (sat >= 19) & (sat <= 30) &
        (val > 85) &
        ~mask_open & ~mask_warm_open
    )
    result[mask_salmon_open] = type_idx["open"]

    # 9. Rough open / semi-open: H 25-60°, S > 25%, V 50-90%
    #    Extended: H to 60° for yellow-olive transition, V down to 50% for
    #    darker variants, S lowered to 25% for paler areas.
    mask_rough_open = (
        (hue >= 25) & (hue <= 60) &
        (sat > 25) &
        (val > 50) & (val <= 90) &
        ~mask_open &
        ~mask_forbidden
    )
    result[mask_rough_open] = type_idx["open_rough"]

    # 10. Road (brown, high saturation): H 15-40°, S > 40%, V 50-99%
    #     Distinguished from contours by higher saturation.
    #     V ceiling raised to 99% to catch bright Gotland roads (V 80-99%).
    #     Gotland roads overlap with open land in color — morphological
    #     disambiguation will be applied in extract_linear_features().
    mask_road = (
        (hue >= 15) & (hue <= 40) &
        (sat > 40) &
        (val >= 50) & (val <= 99) &
        ~mask_open & ~mask_warm_open & ~mask_salmon_open & ~mask_rough_open & ~mask_olive
    )
    result[mask_road] = type_idx["road"]

    # 10b. Paved area / concrete / park paths: already computed as mask_paved
    #      above (before open rule to prevent overlap). Apply it here, excluding
    #      anything already claimed by other rules.
    mask_paved_final = (
        mask_paved &
        ~mask_open & ~mask_warm_open & ~mask_salmon_open & ~mask_rough_open & ~mask_olive & ~mask_road
    )
    result[mask_paved_final] = type_idx["road"]

    # 11. Contour lines (brown, low saturation): H 10-40°, S 10-45%, V 50-85%
    #     Hue extended down to 10° for reddish contour rendering on some maps.
    # 11. Contour lines (brown): H 10-40°, S 10-45%, V 35-85%
    #     On forest maps, contour cores can be darker and more saturated
    #     (S up to 85%, V down to 40%). We split into:
    #     - Core contour: wider S range but only where road hasn't claimed them
    #     - Anti-aliased contour fringe: lower S, higher V
    mask_contour = (
        (hue >= 10) & (hue <= 40) &
        (sat >= 10) &
        (val >= 35) & (val <= 85) &
        ~mask_open & ~mask_warm_open & ~mask_salmon_open & ~mask_rough_open & ~mask_olive & ~mask_road & ~mask_paved
    )
    # Also catch very red-shifted contours (H 0-10°) that appear on some maps.
    # Distinguished from purple by g >= b (purple requires b > g).
    mask_contour_red = (
        (hue < 10) &
        (sat >= 15) &
        (val >= 35) & (val <= 85) &
        (g >= b) &  # not purple
        ~mask_purple
    )
    # Bright contour anti-aliasing: H 15-38°, S 12-35%, V 85-96%
    # These are contour-white blend pixels on maps without paved areas.
    mask_contour_aa = (
        (hue >= 15) & (hue <= 38) &
        (sat >= 12) & (sat <= 35) &
        (val > 85) & (val <= 96) &
        ~mask_open & ~mask_warm_open & ~mask_salmon_open & ~mask_rough_open & ~mask_olive & ~mask_road & ~mask_paved
    )
    result[mask_contour | mask_contour_red | mask_contour_aa] = type_idx["contour"]

    # 12. Gray (rock fill, paved areas): low sat, medium value
    mask_gray = (
        (sat < 10) &
        (val >= 35) & (val < 85)
    )
    result[mask_gray] = type_idx["gray"]

    # 13. Black symbols (rock, cliff, fence, building, trail):
    #     Very low value (dark), any hue
    mask_black = (val < 35)
    result[mask_black] = type_idx["black_symbol"]

    # 14. Trail detection within black pixels will be done in feature extraction

    # 15. Mark anything that didn't match a rule and isn't white
    #     Threshold raised from S > 12% to S > 18% to avoid marking
    #     anti-aliased contour/open fringes (S 12-18%, V 96-100%) as
    #     unclassified — these are effectively white forest background.
    mask_unclassified = (
        (result == 0) &  # still white_forest
        ((sat > 18) | (val < 85))  # but not actually white
    )
    result[mask_unclassified] = type_idx["unclassified"]

    elapsed = time.time() - t0
    print(f"  Pixel classification: {elapsed:.2f}s ({w}x{h} = {w*h:,} pixels)")

    return result, type_names


def extract_linear_features(result, type_names, img_array=None):
    """Detect linear features (roads, trails, meridians) using morphological analysis.

    Roads and trails are thin, elongated features. We use connected component
    analysis and shape metrics to distinguish them from point symbols and
    area boundaries.

    Meridian lines (magnetic north lines) are detected by finding regularly
    spaced near-vertical columns of blue pixels. These are map furniture,
    not terrain, and should be excluded from analysis.
    1. Extract black pixels (potential trails, cliffs, fences, buildings)
    2. Use morphological erosion to find the "thin" parts (1-3px wide lines)
    3. Dilate back to connect dashed segments
    4. Use connected component analysis on the thin-line mask
    5. Keep components that are long enough to be trails
    6. Mark original black pixels that overlap with detected trail components
    """
    from scipy import ndimage

    t0 = time.time()
    type_idx = {name: i for i, name in enumerate(type_names)}
    h, w = result.shape

    stats = {}

    # --- Road vs contour separation (width-based) ---
    # Both roads and contour lines are brown with high saturation (S > 40%),
    # so HSV alone can't separate them. But they differ in WIDTH:
    #   - Contour lines: 1-2px wide (thin, continuous)
    #   - Roads: 3-6px wide (thick, continuous)
    #
    # Strategy: morphological opening with a 3x3 kernel removes features
    # thinner than 3px. Pixels that survive = road (wide). Pixels that
    # don't survive = contour (narrow). This is the same approach used
    # successfully for trail detection below.
    road_mask = (result == type_idx["road"])
    original_road_mask = road_mask.copy()  # preserve for endpoint connectivity
    if road_mask.any():
        # Opening with 3x3 square: only features >= 3px wide survive
        road_kernel = np.ones((3, 3), dtype=bool)
        wide_mask = ndimage.binary_opening(road_mask, road_kernel)

        # Narrow brown pixels (didn't survive opening) → contour
        narrow_brown = road_mask & ~wide_mask
        result[narrow_brown] = type_idx["contour"]

        # Also remove tiny isolated road fragments (< 15px) that survived
        # opening but are too small to be real road segments
        remaining_road = road_mask & wide_mask
        if remaining_road.any():
            labeled, n_components = ndimage.label(remaining_road)
            component_sizes = ndimage.sum(remaining_road, labeled, range(1, n_components + 1))

            min_road_pixels = 15
            small_components = np.array([i + 1 for i, s in enumerate(component_sizes) if s < min_road_pixels])
            if len(small_components) > 0:
                small_mask = np.isin(labeled, small_components)
                result[small_mask] = type_idx["contour"]

            large_components = np.array([i + 1 for i, s in enumerate(component_sizes) if s >= min_road_pixels])
            stats["road_components"] = len(large_components)
            stats["road_pixels_kept"] = int(np.sum(component_sizes[component_sizes >= min_road_pixels]))
            stats["road_narrow_to_contour"] = int(np.sum(narrow_brown))
            stats["road_small_to_contour"] = int(np.sum(component_sizes[component_sizes < min_road_pixels]))
        else:
            stats["road_components"] = 0
            stats["road_pixels_kept"] = 0
            stats["road_narrow_to_contour"] = int(np.sum(narrow_brown))
            stats["road_small_to_contour"] = 0

    # --- Trail detection from black pixels ---
    # Black symbols include trails, fences, cliffs, boulders, buildings.
    # Trails are dashed black lines: ISOM 507 footpath (17-21px dark runs,
    # 3-4px light gaps) or major paths (68-81px runs, 7-9px gaps).
    #
    # CRITICAL DISCOVERY: Trail dashes are 3-7px wide and SURVIVE 3x3
    # morphological opening. They are in the THICK mask, not the narrow
    # mask. The old narrow-mask approach had 0% recall.
    #
    # Strategy: Graph-based dash chaining + gap terrain validation.
    # 1. Find achromatic dark connected components (8-200px area)
    # 2. Build KD-tree, chain with direction consistency (~22-24px spacing)
    # 3. Validate chains: gap pixels between dashes should be white forest
    #    (not brown contour or gray rock — key discriminator vs contour
    #    tick marks and cliff hachures)
    # 4. Check surrounding terrain ring (trails run through forest)
    # 5. Mark pixels of validated chains as trail
    black_mask = (result == type_idx["black_symbol"])
    if black_mask.any() and img_array is not None:
        from scipy.spatial import cKDTree

        t_trail = time.time()

        # --- Step 1: Find achromatic dark components of dash-like size ---
        # Trail dashes: RGB ~(35,31,32), nearly achromatic (channel spread < 15).
        # Filter out brown contour pixels (spread >= 15, red-dominant).
        r_ch = img_array[:, :, 0].astype(float)
        g_ch = img_array[:, :, 1].astype(float)
        b_ch_raw = img_array[:, :, 2].astype(float)
        maxc_raw = np.maximum(np.maximum(r_ch, g_ch), b_ch_raw)
        minc_raw = np.minimum(np.minimum(r_ch, g_ch), b_ch_raw)
        spread = maxc_raw - minc_raw

        # Achromatic dark pixels: part of black_symbol AND low channel spread
        achromatic_dark = black_mask & (spread < 20) & (maxc_raw < 90)

        # Label connected components of achromatic dark pixels
        labeled_dark, n_dark = ndimage.label(achromatic_dark)
        if n_dark == 0:
            stats["trail_pixels"] = 0
            stats["trail_chains"] = 0
        else:
            dark_slices = ndimage.find_objects(labeled_dark)
            comp_ids = np.arange(1, n_dark + 1)
            comp_sizes = ndimage.sum(achromatic_dark, labeled_dark, comp_ids).astype(int)

            # Filter to dash-sized components: 8-200px area
            # Trail dashes are typically 47-110px, but we use wider range
            # to catch partial dashes and major path dashes
            DASH_MIN_PX = 8
            DASH_MAX_PX = 200
            valid_mask = (comp_sizes >= DASH_MIN_PX) & (comp_sizes <= DASH_MAX_PX)
            valid_ids = comp_ids[valid_mask]
            valid_sizes = comp_sizes[valid_mask]

            if len(valid_ids) < 5:
                stats["trail_pixels"] = 0
                stats["trail_chains"] = 0
            else:
                # Compute centroids, PCA elongation and direction for valid components
                centroids = []
                comp_pixels = {}  # comp_index -> list of (y, x) pixel coords
                comp_elongation = []  # PCA elongation ratio per component
                comp_pca_dir = []  # PCA primary direction (radians) per component
                comp_area = []  # area in pixels per component
                comp_pca_width = []  # PCA minor axis width (2*sqrt(minor eigval))
                for idx, comp_id in enumerate(valid_ids):
                    sl = dark_slices[comp_id - 1]
                    if sl is None:
                        continue
                    comp_local = labeled_dark[sl] == comp_id
                    ys, xs = np.where(comp_local)
                    cy = sl[0].start + np.mean(ys)
                    cx = sl[1].start + np.mean(xs)
                    centroids.append((cx, cy))
                    # Store pixel coords for later marking
                    comp_pixels[len(centroids) - 1] = (
                        ys + sl[0].start, xs + sl[1].start
                    )
                    area = len(ys)
                    comp_area.append(area)
                    # PCA for elongation ratio and primary direction
                    if area > 2:
                        coords = np.column_stack([
                            xs.astype(float) - xs.mean(),
                            ys.astype(float) - ys.mean()
                        ])
                        cov = np.cov(coords.T)
                        eigvals, eigvecs = np.linalg.eigh(cov)
                        elong = np.sqrt(
                            max(eigvals) / max(min(eigvals), 0.1)
                        )
                        # Minor axis width: 2 * sqrt(minor eigenvalue)
                        pca_width = 2.0 * np.sqrt(
                            max(min(eigvals), 0.01))
                        # Primary direction: eigenvector of largest eigenvalue
                        pca_dir = np.arctan2(
                            eigvecs[1, -1], eigvecs[0, -1]
                        )
                    else:
                        elong = 1.0
                        pca_dir = 0.0
                        pca_width = 1.0
                    comp_elongation.append(elong)
                    comp_pca_dir.append(pca_dir)
                    comp_pca_width.append(pca_width)

                centroids = np.array(centroids)
                comp_elongation = np.array(comp_elongation)
                comp_pca_dir = np.array(comp_pca_dir)
                comp_area = np.array(comp_area)
                comp_pca_width = np.array(comp_pca_width)

                # Filter out components with extreme elongation (1px-wide
                # line segments like road edges, fence lines). Real trail
                # dashes are 3-7px wide with elongation ~3-14.
                MAX_ELONG_DASH = 20
                elong_ok = comp_elongation <= MAX_ELONG_DASH
                if not np.all(elong_ok):
                    keep = np.where(elong_ok)[0]
                    old_to_new = {old: new for new, old in enumerate(keep)}
                    centroids = centroids[keep]
                    comp_elongation = comp_elongation[keep]
                    comp_pca_dir = comp_pca_dir[keep]
                    comp_area = comp_area[keep]
                    comp_pca_width = comp_pca_width[keep]
                    comp_pixels = {old_to_new[k]: v for k, v in comp_pixels.items()
                                   if k in old_to_new}

                # --- Step 1b: Cliff face detection ---
                # Detect cliff face components (ISOM 201) in the MAJOR
                # range using teeth_ratio. Store their centroids and
                # PCA directions for use in footpath chain validation
                # (to reject hachure chains that run parallel to cliffs).
                CLIFF_TEETH_THRESH_FP = 1.5
                cliff_faces = []  # (cx, cy, pca_dir)
                cross_kernel_cliff = np.array(
                    [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool
                )
                cliff_major_mask = (
                    (comp_sizes >= 200) & (comp_sizes <= 2000)
                )
                cliff_major_ids = comp_ids[cliff_major_mask]
                for comp_id in cliff_major_ids:
                    sl = dark_slices[comp_id - 1]
                    if sl is None:
                        continue
                    comp_local = labeled_dark[sl] == comp_id
                    ys_c, xs_c = np.where(comp_local)
                    if len(ys_c) < 10:
                        continue
                    pts_c = np.column_stack([
                        xs_c.astype(float), ys_c.astype(float)
                    ])
                    pts_centered = pts_c - pts_c.mean(axis=0)
                    cov_c = np.cov(pts_centered.T)
                    eigvals_c, eigvecs_c = np.linalg.eigh(cov_c)
                    elong_c = np.sqrt(
                        eigvals_c[1] / max(eigvals_c[0], 0.01)
                    )
                    if elong_c < 2.5:
                        continue
                    spine_c = ndimage.binary_erosion(
                        comp_local, structure=cross_kernel_cliff,
                        iterations=2
                    )
                    spine_area_c = int(np.sum(spine_c))
                    if spine_area_c > 0:
                        teeth_c = (
                            (len(ys_c) - spine_area_c) / spine_area_c
                        )
                        if teeth_c > CLIFF_TEETH_THRESH_FP:
                            cx_cf = xs_c.mean() + sl[1].start
                            cy_cf = ys_c.mean() + sl[0].start
                            dir_cf = np.arctan2(
                                eigvecs_c[1, 1], eigvecs_c[0, 1]
                            )
                            cliff_faces.append((cx_cf, cy_cf, dir_cf))
                if cliff_faces:
                    print(f"  Cliff detection: {len(cliff_faces)} "
                          f"cliff faces found")

                # Build cliff proximity mask: True for pixels within
                # CLIFF_PROXIMITY_RADIUS of any cliff face centroid.
                # Used to block trail extension/merge into cliff areas.
                CLIFF_PROXIMITY_RADIUS = 50  # px
                cliff_near = np.zeros((h, w), dtype=bool)
                comp_near_cliff = np.zeros(len(centroids), dtype=bool)
                cliff_kd_tree = None
                if cliff_faces:
                    cliff_pts = np.array(
                        [(cx_cf, cy_cf) for cx_cf, cy_cf, _ in cliff_faces])
                    cliff_kd_tree = cKDTree(cliff_pts)
                    # Build pixel-level mask
                    for cx_cf, cy_cf, _ in cliff_faces:
                        y_lo = max(0, int(cy_cf) - CLIFF_PROXIMITY_RADIUS)
                        y_hi = min(h, int(cy_cf) + CLIFF_PROXIMITY_RADIUS + 1)
                        x_lo = max(0, int(cx_cf) - CLIFF_PROXIMITY_RADIUS)
                        x_hi = min(w, int(cx_cf) + CLIFF_PROXIMITY_RADIUS + 1)
                        yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
                        dist2 = ((xx - cx_cf)**2 + (yy - cy_cf)**2)
                        cliff_near[y_lo:y_hi, x_lo:x_hi] |= (
                            dist2 <= CLIFF_PROXIMITY_RADIUS**2)

                # Per-component cliff proximity flag
                if cliff_kd_tree is not None:
                    for ci_check in range(len(centroids)):
                        cx_c, cy_c = centroids[ci_check]
                        d_cliff, _ = cliff_kd_tree.query([cx_c, cy_c])
                        if d_cliff <= CLIFF_PROXIMITY_RADIUS:
                            comp_near_cliff[ci_check] = True

                n_candidates = len(centroids)

                # --- Step 2: Chain dashes using KD-tree + direction consistency ---
                # Trail dashes are spaced ~22-24px apart (center-to-center).
                # We look for pairs within MAX_CHAIN_GAP and chain them with
                # direction consistency.
                MAX_CHAIN_GAP = 38  # px center-to-center max distance
                MAX_EXTEND_MERGE_GAP = 42  # wider gap for extension/merge only
                MIN_CHAIN_LEN = 2   # minimum dashes in a valid chain
                MAX_ANGLE_DEV = 35   # degrees max deviation from chain direction

                tree = cKDTree(centroids)
                # Find all pairs within MAX_CHAIN_GAP (for chain building)
                pairs = tree.query_pairs(MAX_CHAIN_GAP)

                # Build adjacency list with direction info
                adjacency = {i: [] for i in range(n_candidates)}
                for i, j in pairs:
                    dx = centroids[j][0] - centroids[i][0]
                    dy = centroids[j][1] - centroids[i][1]
                    dist = np.sqrt(dx*dx + dy*dy)
                    if dist < 1:
                        continue
                    angle = np.arctan2(dy, dx)
                    adjacency[i].append((j, dist, angle))
                    adjacency[j].append((i, dist, angle + np.pi))

                # Build wider adjacency for extension/merge steps
                pairs_wide = tree.query_pairs(MAX_EXTEND_MERGE_GAP)
                adjacency_wide = {i: [] for i in range(n_candidates)}
                for i, j in pairs_wide:
                    dx = centroids[j][0] - centroids[i][0]
                    dy = centroids[j][1] - centroids[i][1]
                    dist = np.sqrt(dx*dx + dy*dy)
                    if dist < 1:
                        continue
                    angle = np.arctan2(dy, dx)
                    adjacency_wide[i].append((j, dist, angle))
                    adjacency_wide[j].append((i, dist, angle + np.pi))

                # Greedy chain building: start from each unvisited node,
                # extend in both directions following consistent angles
                used = np.zeros(n_candidates, dtype=bool)

                def extend_chain(start, direction):
                    """Extend chain from 'start' in 'direction' (radians)."""
                    current = start
                    current_dir = direction
                    extended = []
                    while True:
                        best = None
                        best_score = -1
                        for neighbor, dist, angle in adjacency[current]:
                            if used[neighbor]:
                                continue
                            # Normalize angle difference
                            adiff = abs(((angle - current_dir) + np.pi) % (2*np.pi) - np.pi)
                            if adiff > np.radians(MAX_ANGLE_DEV):
                                continue
                            # Score: prefer close, on-direction neighbors
                            score = 1.0 / (dist + 1) * (1.0 - adiff / np.pi)
                            if score > best_score:
                                best_score = score
                                best = (neighbor, dist, angle)
                        if best is None:
                            break
                        neighbor, dist, angle = best
                        used[neighbor] = True
                        extended.append(neighbor)
                        # Smooth direction update (exponential moving average)
                        alpha = 0.3
                        # Handle angle wraparound
                        adiff = ((angle - current_dir) + np.pi) % (2*np.pi) - np.pi
                        current_dir = current_dir + alpha * adiff
                        current = neighbor
                    return extended

                def build_chains_greedy(used_arr, candidate_mask=None):
                    """Build chains from unused candidates.
                    
                    candidate_mask: if provided, only start from these indices.
                    Returns list of chains (each chain is list of comp indices).
                    """
                    chains_out = []
                    order = np.argsort(centroids[:, 0])
                    for start_idx in order:
                        if used_arr[start_idx]:
                            continue
                        if candidate_mask is not None and not candidate_mask[start_idx]:
                            continue
                        used_arr[start_idx] = True

                        best_chain = [start_idx]
                        best_used = used_arr.copy()
                        for neighbor, dist, angle in adjacency[start_idx]:
                            if used_arr[neighbor]:
                                continue
                            used_backup = used_arr.copy()
                            used_arr[neighbor] = True
                            forward = [neighbor] + extend_chain(
                                neighbor, angle
                            )
                            backward = extend_chain(
                                start_idx, angle + np.pi
                            )
                            candidate = list(reversed(backward)) + [start_idx] + forward

                            if len(candidate) > len(best_chain):
                                best_chain = candidate
                                best_used = used_arr.copy()
                            used_arr[:] = used_backup
                            used_arr[start_idx] = True

                        used_arr[:] = best_used

                        if len(best_chain) >= MIN_CHAIN_LEN:
                            chains_out.append(best_chain)
                        else:
                            for ci in best_chain:
                                used_arr[ci] = False
                    return chains_out

                # --- Step 3: Build chains, validate, and recycle rejected ---
                # Chain building is greedy and order-dependent: a component
                # may get "stolen" into a bad chain (rejected by validation)
                # when it could have joined a good one. Fix: iterate —
                # build chains, validate, free rejected components, rebuild.
                #
                # For each chain, sample the terrain in the GAPS between
                # consecutive dash centroids. Trail gaps should be white forest.
                # Contour tick gaps are brown contour. Cliff hachure gaps are gray.
                # Also check surrounding terrain ring.

                # Precompute terrain type sets for fast lookup
                forest_types = {type_idx["white_forest"]}
                light_terrain = {
                    type_idx["white_forest"], type_idx["open"],
                    type_idx["open_rough"], type_idx["light_green"],
                }
                # Trail gaps can legitimately cross roads and water
                # (trails connect to roads, cross streams). These are
                # "acceptable" gap terrain — not evidence against trail.
                acceptable_gap = light_terrain | {
                    type_idx["road"], type_idx["water"],
                }
                contour_type = type_idx["contour"]
                road_type = type_idx["road"]
                gray_type = type_idx["gray"]
                forbidden_type = type_idx["forbidden"]
                black_symbol_type = type_idx["black_symbol"]

                # Railway tracks are dashed black lines inside forbidden
                # (off-limits) terrain. Their ring_forbidden is 50-67%,
                # real trails have ~0%. Threshold 0.30 is a safe separator.
                RING_FORBIDDEN_MAX = 0.30

                # Trail dashes are thin relative to house outlines.
                # Compute width threshold adaptively from the map's
                # component width distribution: P25 of all dash-sized
                # components represents typical trail dash width.
                # Set threshold at 3x P25 to reject thick outlines.
                _all_widths_p10 = float(np.percentile(comp_pca_width, 10))
                _all_widths_p25 = float(np.percentile(comp_pca_width, 25))
                _all_widths_p50 = float(np.percentile(comp_pca_width, 50))
                MAX_CHAIN_MEDIAN_WIDTH = 2.0
                print(f"  PCA width P10={_all_widths_p10:.2f} P25={_all_widths_p25:.2f} P50={_all_widths_p50:.2f} → MAX_CHAIN_MEDIAN_WIDTH={MAX_CHAIN_MEDIAN_WIDTH:.2f}")

                def validate_chains(chains_to_check):
                    """Validate chains by gap terrain, ring terrain, spacing,
                    and pair shape. Returns (accepted, rejected) lists.
                    Each rejected entry is (chain, reason) where reason is a
                    string indicating the failure mode."""
                    accepted = []
                    rejected = []
                    for chain in chains_to_check:
                        chain_centroids = centroids[chain]

                        # --- Gap terrain check ---
                        # Sample 3x3 pixels at the midpoint between
                        # consecutive dashes.  Also count black pixels
                        # in gaps (boulder field indicator).
                        gap_forest_count = 0
                        gap_contour_count = 0
                        gap_gray_count = 0
                        gap_road_count = 0
                        gap_black_count = 0
                        gap_total = 0

                        for k in range(len(chain) - 1):
                            cx0, cy0 = chain_centroids[k]
                            cx1, cy1 = chain_centroids[k + 1]
                            mx = (cx0 + cx1) / 2
                            my = (cy0 + cy1) / 2

                            for dy in range(-1, 2):
                                for dx in range(-1, 2):
                                    py = int(round(my)) + dy
                                    px = int(round(mx)) + dx
                                    if 0 <= py < h and 0 <= px < w:
                                        t = result[py, px]
                                        gap_total += 1
                                        if t in acceptable_gap:
                                            gap_forest_count += 1
                                            if t == road_type:
                                                gap_road_count += 1
                                        elif t == contour_type:
                                            gap_contour_count += 1
                                        elif t == gray_type:
                                            gap_gray_count += 1
                                        elif t == black_symbol_type:
                                            gap_black_count += 1

                        if gap_total == 0:
                            rejected.append(chain)
                            continue

                        gap_forest_frac = gap_forest_count / gap_total
                        gap_contour_frac = gap_contour_count / gap_total
                        gap_gray_frac = gap_gray_count / gap_total
                        gap_road_frac = gap_road_count / gap_total
                        gap_black_frac = gap_black_count / gap_total

                        # --- Surrounding terrain ring check ---
                        ring_forest_count = 0
                        ring_urban_count = 0
                        ring_forbidden_count = 0
                        ring_black_count = 0
                        ring_total = 0
                        RING_INNER = 5
                        RING_OUTER = 10

                        for cx, cy in chain_centroids:
                            for dy in range(-RING_OUTER, RING_OUTER + 1):
                                for dx in range(-RING_OUTER, RING_OUTER + 1):
                                    r2 = dx*dx + dy*dy
                                    if r2 < RING_INNER*RING_INNER or r2 > RING_OUTER*RING_OUTER:
                                        continue
                                    py = int(round(cy)) + dy
                                    px = int(round(cx)) + dx
                                    if 0 <= py < h and 0 <= px < w:
                                        t = result[py, px]
                                        ring_total += 1
                                        if t in light_terrain:
                                            ring_forest_count += 1
                                        elif t == gray_type or t == road_type:
                                            ring_urban_count += 1
                                        elif t == forbidden_type:
                                            ring_forbidden_count += 1
                                        elif t == black_symbol_type:
                                            ring_black_count += 1

                        ring_forest_frac = ring_forest_count / max(ring_total, 1)
                        ring_urban_frac = ring_urban_count / max(ring_total, 1)
                        ring_forbidden_frac = ring_forbidden_count / max(ring_total, 1)
                        ring_black_frac = ring_black_count / max(ring_total, 1)

                        # --- Spacing regularity check ---
                        sdists = []
                        for k in range(len(chain) - 1):
                            d = np.sqrt(
                                (chain_centroids[k+1][0] - chain_centroids[k][0])**2 +
                                (chain_centroids[k+1][1] - chain_centroids[k][1])**2
                            )
                            sdists.append(d)
                        sdists_arr = np.array(sdists)
                        spacing_cv = np.std(sdists_arr) / max(np.mean(sdists_arr), 1)

                        # --- Validation criteria ---
                        is_pair = len(chain) == 2
                        is_short = len(chain) < 5 and not is_pair
                        GAP_FOREST_MIN = 0.60 if is_pair else (0.50 if is_short else 0.35)
                        GAP_CONTOUR_MAX = 0.10 if is_pair else (0.15 if is_short else 0.25)
                        GAP_GRAY_MAX = 0.15 if is_pair else 0.25
                        RING_URBAN_MAX = 0.20 if is_pair else (0.30 if is_short else 0.40)
                        SPACING_CV_MAX = 0.35 if is_short else 0.50
                        MIN_AVG_SPACING = 18

                        avg_spacing = np.mean(sdists_arr) if len(sdists_arr) > 0 else 0

                        # Strong gap evidence overrides urban ring,
                        # but only if the gaps are genuinely forest/open
                        # (not mostly road — fences along roads have
                        # high gap_forest_frac because road is in
                        # acceptable_gap, but they're not trails).
                        gap_light_only_frac = gap_forest_frac - gap_road_frac
                        if gap_light_only_frac >= 0.60 and not is_short and not is_pair:
                            RING_URBAN_MAX = 1.0

                        # --- Extra validation for 2-dash chains ---
                        pair_shape_ok = True
                        if is_pair:
                            ci0, ci1 = chain[0], chain[1]
                            e0 = comp_elongation[ci0]
                            e1 = comp_elongation[ci1]
                            a0 = comp_area[ci0]
                            a1 = comp_area[ci1]
                            pca0 = comp_pca_dir[ci0]
                            pca1 = comp_pca_dir[ci1]

                            dx_ic = centroids[ci1][0] - centroids[ci0][0]
                            dy_ic = centroids[ci1][1] - centroids[ci0][1]
                            ic_dir = np.arctan2(dy_ic, dx_ic)

                            MIN_PAIR_ELONG = 3.0
                            MIN_PAIR_ELONG_RELAXED = 1.5
                            if max(e0, e1) < MIN_PAIR_ELONG:
                                pair_shape_ok = False
                            elif min(e0, e1) < MIN_PAIR_ELONG_RELAXED:
                                pair_shape_ok = False

                            if pair_shape_ok:
                                size_ratio = max(a0, a1) / max(min(a0, a1), 1)
                                if size_ratio > 3.0:
                                    pair_shape_ok = False

                            if pair_shape_ok:
                                for pca_d, elong_i in [(pca0, e0), (pca1, e1)]:
                                    adiff = abs(pca_d - ic_dir)
                                    adiff = min(adiff % np.pi,
                                                np.pi - adiff % np.pi)
                                    # Low-elongation components have
                                    # unreliable PCA direction — relax
                                    # threshold from 40° to 60° for
                                    # elong < 3.0
                                    max_dev = np.radians(
                                        60 if elong_i < 3.0 else 40)
                                    if adiff > max_dev:
                                        pair_shape_ok = False
                                        break

                        # --- Chain-level median elongation check ---
                        # Chains composed of low-elongation components
                        # (stones elong ~1.0, cliff hachures ~1.3-2.4)
                        # are likely false positives.
                        chain_elongs = [comp_elongation[ci] for ci in chain]
                        median_elong = float(np.median(chain_elongs))
                        MIN_CHAIN_MEDIAN_ELONG = 2.0
                        chain_elong_ok = median_elong >= MIN_CHAIN_MEDIAN_ELONG

                        # --- Chain-level median area check ---
                        # On smaller-scale maps (e.g. Trekvällars),
                        # scattered boulder/rock symbols (area 8-15px)
                        # chain together as false trails.  Real trail
                        # dashes have median area >= 20px even on
                        # small maps.
                        chain_areas = [comp_area[ci] for ci in chain]
                        median_area = float(np.median(chain_areas))
                        MIN_CHAIN_MEDIAN_AREA = 15
                        chain_area_ok = median_area >= MIN_CHAIN_MEDIAN_AREA

                        # --- Chain-level median PCA width check ---
                        # Trail dashes are thin: footpath ~0.8px,
                        # small path ~1.5px width.  House outlines
                        # are thicker (~2.3px).  Reject chains whose
                        # median PCA minor-axis width exceeds threshold.
                        chain_widths = [comp_pca_width[ci] for ci in chain]
                        median_width = float(np.median(chain_widths))
                        # Combined width+elongation: allow wide chains
                        # if they are highly elongated (real trail dashes).
                        # House outlines are both wide AND low-elongation.
                        WIDTH_ELONG_BYPASS = 3.0
                        chain_width_ok = (
                            median_width <= MAX_CHAIN_MEDIAN_WIDTH
                            or median_elong >= WIDTH_ELONG_BYPASS)

                        # Black symbol ring check: fences, walls, cliff
                        # hachures are surrounded by black_symbol pixels.
                        # Real trail dashes in forest/open have very low
                        # black_symbol fraction.
                        RING_BLACK_MAX = 0.30

                        # --- Low-elongation fraction check ---
                        # Cliff chains have many round/square components
                        # (elong < 2.0).  Real trail dashes are elongated.
                        low_elong_count = sum(
                            1 for ci in chain
                            if comp_elongation[ci] < 2.0)
                        low_elong_frac = low_elong_count / len(chain)
                        # Area-dependent threshold: real trail dashes
                        # merged with crossing features are larger (med_a
                        # ≥ 40) so tolerate more low-elong components.
                        MAX_LOW_ELONG_FRAC = (
                            0.55 if median_area >= 40 else 0.35)
                        low_elong_ok = (
                            is_pair or low_elong_frac <= MAX_LOW_ELONG_FRAC)

                        # --- Ring contour check ---
                        # Chains running along contour/cliff edges have
                        # elevated contour fraction in their ring.
                        # Combined with black, this signals cliff features.
                        ring_contour_count = 0
                        for cx, cy in chain_centroids:
                            for dy in range(-RING_OUTER, RING_OUTER + 1):
                                for dx in range(-RING_OUTER, RING_OUTER + 1):
                                    r2 = dx*dx + dy*dy
                                    if (r2 < RING_INNER*RING_INNER or
                                            r2 > RING_OUTER*RING_OUTER):
                                        continue
                                    py = int(round(cy)) + dy
                                    px = int(round(cx)) + dx
                                    if 0 <= py < h and 0 <= px < w:
                                        if result[py, px] == contour_type:
                                            ring_contour_count += 1
                        ring_contour_frac = ring_contour_count / max(
                            ring_total, 1)
                        RING_BLACK_CONTOUR_MAX = 0.40
                        ring_bc_ok = (
                            ring_black_frac + ring_contour_frac
                            <= RING_BLACK_CONTOUR_MAX)

                        # --- Gap black fraction check ---
                        # Real trail gaps should have ~0% black pixels.
                        # FP chains in boulder fields or near cliff
                        # hachures have significant black in their gaps.
                        # BUT: on dense maps, contour crossings produce
                        # black_symbol in the gap.  Use a permissive
                        # threshold to catch only extreme cases
                        # (boulder fields, dense symbol clusters).
                        GAP_BLACK_MAX = 0.35
                        gap_black_ok = gap_black_frac <= GAP_BLACK_MAX

                        # --- Dash shape consistency check ---
                        # Real trail dashes are produced by cartographic
                        # process → very consistent sizes.  FP chains
                        # mix different symbol types with varying sizes.
                        # Coefficient of variation (std/mean) of area
                        # and elongation across chain components.
                        chain_areas_arr = np.array(chain_areas)
                        chain_elongs_arr = np.array(chain_elongs)
                        area_cv = (float(np.std(chain_areas_arr))
                                   / max(float(np.mean(chain_areas_arr)),
                                         1.0))
                        elong_cv = (float(np.std(chain_elongs_arr))
                                    / max(float(np.mean(chain_elongs_arr)),
                                          1.0))
                        # Thresholds: pairs are exempt (only 2 samples,
                        # CV is unreliable). Short chains get stricter
                        # thresholds.  On Årsta, real trail dashes have
                        # area_cv ~0.3-0.6, elong_cv ~0.2-0.4.
                        # FP chains mixing boulders with cliff ticks
                        # can have area_cv > 1.0.
                        AREA_CV_MAX = 1.0
                        ELONG_CV_MAX = 0.80
                        shape_cv_ok = is_pair or (
                            area_cv <= AREA_CV_MAX and
                            elong_cv <= ELONG_CV_MAX)

                        # --- Profile periodicity + duty cycle check ---
                        # Sample grayscale profile along the chain axis
                        # and compute autocorrelation.  Real dashed
                        # trails produce periodic dark-light-dark-light
                        # patterns; FP chains produce aperiodic profiles.
                        # Only applies to chains with >= 4 dashes.
                        #
                        # Duty cycle: ratio of dark run-length to total
                        # period (dark + light).  Real trail dashes are
                        # longer than the gaps between them (duty > 0.5).
                        # Building outlines and scattered symbols have
                        # shorter dark runs relative to gaps.
                        periodicity_ok = True  # default pass
                        duty_cycle_ok = True  # default pass
                        autocorr_peak = 0.0
                        duty_cycle = -1.0  # sentinel: not computed
                        if (len(chain) >= 3 and img_array is not None
                                and not is_pair):
                            # Chain direction: PCA of centroids
                            cc = np.array(chain_centroids)
                            cc_mean = cc.mean(axis=0)
                            cc_centered = cc - cc_mean
                            if len(cc_centered) > 2:
                                cc_cov = np.cov(cc_centered.T)
                                cc_eigvals, cc_eigvecs = np.linalg.eigh(
                                    cc_cov)
                                chain_dir = cc_eigvecs[:, -1]  # (dx, dy)
                            else:
                                chain_dir = cc_centered[-1] - cc_centered[0]
                                norm = np.sqrt(
                                    chain_dir[0]**2 + chain_dir[1]**2)
                                if norm > 0:
                                    chain_dir /= norm

                            # Project centroids onto chain direction
                            projs = cc_centered @ chain_dir
                            p_min, p_max = projs.min(), projs.max()
                            chain_length = p_max - p_min
                            if chain_length > 10:
                                # Sample grayscale at 1px intervals
                                # along chain direction, 5px wide strip
                                PROFILE_HALF_W = 2
                                n_samples = int(chain_length) + 1
                                profile = np.zeros(n_samples)
                                # Perpendicular direction
                                perp = np.array(
                                    [-chain_dir[1], chain_dir[0]])
                                for si in range(n_samples):
                                    t_val = p_min + si
                                    sx = cc_mean[0] + chain_dir[0] * t_val
                                    sy = cc_mean[1] + chain_dir[1] * t_val
                                    vals = []
                                    for wi in range(-PROFILE_HALF_W,
                                                    PROFILE_HALF_W + 1):
                                        px_i = int(round(
                                            sx + perp[0] * wi))
                                        py_i = int(round(
                                            sy + perp[1] * wi))
                                        if (0 <= py_i < h and
                                                0 <= px_i < w):
                                            # Grayscale: simple average
                                            # of RGB
                                            vals.append(float(
                                                img_array[py_i, px_i,
                                                          :3].mean()))
                                    if vals:
                                        profile[si] = np.mean(vals)

                                # Normalize profile
                                prof_mean = profile.mean()
                                prof_std = profile.std()
                                if prof_std > 1.0:
                                    prof_norm = (
                                        (profile - prof_mean) / prof_std)
                                    # Autocorrelation (only >= 4 dashes)
                                    if len(chain) >= 4:
                                        n_prof = len(prof_norm)
                                        # Expected period range based on
                                        # average spacing
                                        min_period = max(
                                            int(avg_spacing * 0.5), 5)
                                        max_period = min(
                                            int(avg_spacing * 1.5),
                                            n_prof // 2)
                                        if max_period > min_period:
                                            autocorr = np.correlate(
                                                prof_norm, prof_norm,
                                                mode='full')
                                            autocorr = autocorr[
                                                n_prof - 1:]
                                            # Normalize by zero-lag
                                            if autocorr[0] > 0:
                                                autocorr = (
                                                    autocorr / autocorr[0])
                                            # Find max in expected range
                                            if max_period < len(autocorr):
                                                autocorr_peak = float(
                                                    autocorr[
                                                        min_period:
                                                        max_period
                                                        ].max())
                                            else:
                                                autocorr_peak = 0.0

                                            # Real trails should have
                                            # autocorr_peak > 0.05
                                            # (permissive — only reject
                                            # clearly aperiodic chains)
                                            MIN_AUTOCORR_PEAK = -0.05
                                            periodicity_ok = (
                                                autocorr_peak
                                                >= MIN_AUTOCORR_PEAK)

                                # --- Duty cycle from profile ---
                                # Threshold profile into dark (<128)
                                # and light (>=128), measure run lengths.
                                # Real trails: dash > gap → duty > 0.5
                                DARK_THRESH = 128.0
                                binary_dark = profile < DARK_THRESH
                                dark_runs = []
                                light_runs = []
                                cur_dark = bool(binary_dark[0])
                                cur_len = 1
                                for pi in range(1, len(profile)):
                                    if bool(binary_dark[pi]) == cur_dark:
                                        cur_len += 1
                                    else:
                                        if cur_dark:
                                            dark_runs.append(cur_len)
                                        else:
                                            light_runs.append(cur_len)
                                        cur_dark = bool(binary_dark[pi])
                                        cur_len = 1
                                if cur_dark:
                                    dark_runs.append(cur_len)
                                else:
                                    light_runs.append(cur_len)

                                if dark_runs and light_runs:
                                    # Use median of "interior" runs
                                    # (skip first/last which may be
                                    # truncated)
                                    dr = (dark_runs[1:-1]
                                          if len(dark_runs) > 2
                                          else dark_runs)
                                    lr = (light_runs[1:-1]
                                          if len(light_runs) > 2
                                          else light_runs)
                                    if dr and lr:
                                        med_d = float(np.median(dr))
                                        med_l = float(np.median(lr))
                                        if med_d + med_l > 0:
                                            duty_cycle = med_d / (
                                                med_d + med_l)

                                # Duty cycle filter: disabled.
                                # MIN_DUTY_CYCLE=0.35 caused massive
                                # regression on Årsta (68→53 detected).
                                # Many real trail chains have low duty
                                # because small dashes (20px) produce
                                # noisy 1D profiles. House FPs (the
                                # motivation) mostly have HIGH duty
                                # (0.46-0.83) so this filter doesn't
                                # help anyway.
                                # duty_cycle_ok stays True (default)

                        if os.environ.get('DEBUG_VALIDATE'):
                            cx0 = chain_centroids[0][0]
                            cy0 = chain_centroids[0][1]
                            print(
                                f"  [VAL] ({cx0:.0f},{cy0:.0f})"
                                f" n={len(chain)}"
                                f" med_e={median_elong:.1f}"
                                f" med_a={median_area:.0f}"
                                f" low_e={low_elong_frac:.2f}"
                                f" rb={ring_black_frac:.3f}"
                                f" rc={ring_contour_frac:.3f}"
                                f" rb+rc={ring_black_frac+ring_contour_frac:.3f}"
                                f" gap_f={gap_forest_frac:.2f}"
                                f" gap_b={gap_black_frac:.2f}"
                                f" ru={ring_urban_frac:.2f}"
                                f" cv={spacing_cv:.2f}"
                                f" a_cv={area_cv:.2f}"
                                f" e_cv={elong_cv:.2f}"
                                f" acorr={autocorr_peak:.2f}"
                                f" duty={duty_cycle:.2f}"
                                f" med_w={median_width:.2f}"
                            )

                        if (pair_shape_ok and
                            chain_elong_ok and
                            chain_area_ok and
                            chain_width_ok and
                            low_elong_ok and
                            ring_bc_ok and
                            gap_black_ok and
                            shape_cv_ok and
                            periodicity_ok and
                            duty_cycle_ok and
                            gap_forest_frac >= GAP_FOREST_MIN and
                            gap_contour_frac <= GAP_CONTOUR_MAX and
                            gap_gray_frac <= GAP_GRAY_MAX and
                            ring_urban_frac <= RING_URBAN_MAX and
                            ring_forbidden_frac <= RING_FORBIDDEN_MAX and
                            ring_black_frac <= RING_BLACK_MAX and
                            spacing_cv <= SPACING_CV_MAX and
                            avg_spacing >= MIN_AVG_SPACING):
                            accepted.append(chain)
                        else:
                            reason = 'pair_shape' if not pair_shape_ok else (
                                'chain_elong' if not chain_elong_ok else (
                                'chain_area' if not chain_area_ok else (
                                'chain_width' if not chain_width_ok else (
                                'low_elong_frac' if not low_elong_ok else (
                                'ring_bc' if not ring_bc_ok else (
                                'gap_black' if not gap_black_ok else (
                                'shape_cv' if not shape_cv_ok else (
                                'periodicity' if not periodicity_ok else (
                                'duty_cycle' if not duty_cycle_ok else (
                                'gap_forest' if gap_forest_frac < GAP_FOREST_MIN else (
                                'gap_contour' if gap_contour_frac > GAP_CONTOUR_MAX else (
                                'gap_gray' if gap_gray_frac > GAP_GRAY_MAX else (
                                'ring_urban' if ring_urban_frac > RING_URBAN_MAX else (
                                'ring_forbidden' if ring_forbidden_frac > RING_FORBIDDEN_MAX else (
                                'ring_black' if ring_black_frac > RING_BLACK_MAX else (
                                'spacing_cv' if spacing_cv > SPACING_CV_MAX else
                                'avg_spacing'))))))))))))))))
                            rejected.append((chain, reason))
                    return accepted, rejected

                # Iterative build-validate-recycle loop
                # Chain building is greedy and order-dependent, so a
                # component can get "stolen" into a chain that later
                # fails validation. Recycling frees those components
                # so they can form better chains on the next pass.
                MAX_RECYCLE_ITERS = 3
                validated_chains = []

                # Debug: trace specific components
                _DBG_TRACE = set()
                _dbg_env = os.environ.get('DEBUG_CHAIN_TRACE', '')
                if _dbg_env:
                    if _dbg_env.startswith('POS:'):
                        # Find ci by centroid position: POS:x1,y1;x2,y2
                        for pos_str in _dbg_env[4:].split(';'):
                            tx, ty = [float(v) for v in pos_str.split(',')]
                            dists = np.sqrt((centroids[:, 0] - tx)**2 + (centroids[:, 1] - ty)**2)
                            best_ci = int(np.argmin(dists))
                            print(f"  [DBG] POS ({tx},{ty}) -> ci={best_ci} at ({centroids[best_ci][0]:.0f},{centroids[best_ci][1]:.0f}) dist={dists[best_ci]:.1f} elong={comp_elongation[best_ci]:.1f}")
                            _DBG_TRACE.add(best_ci)
                    else:
                        for _ci_str in _dbg_env.split(','):
                            _DBG_TRACE.add(int(_ci_str.strip()))

                # First pass: build all chains
                chains = build_chains_greedy(used)
                total_chains_built = len(chains)
                if _DBG_TRACE:
                    for ch in chains:
                        if any(ci in _DBG_TRACE for ci in ch):
                            ch_info = [(ci, f"({centroids[ci][0]:.0f},{centroids[ci][1]:.0f}) e={comp_elongation[ci]:.1f}") for ci in ch]
                            print(f"  [DBG] After build pass 0: chain {ch_info}")
                for _recycle_iter in range(MAX_RECYCLE_ITERS):
                    accepted, rejected = validate_chains(chains)
                    if _DBG_TRACE:
                        for ch in accepted:
                            if any(ci in _DBG_TRACE for ci in ch):
                                ch_info = [(ci, f"({centroids[ci][0]:.0f},{centroids[ci][1]:.0f})") for ci in ch]
                                print(f"  [DBG] Iter {_recycle_iter}: ACCEPTED chain {ch_info}")
                        for ch, reason in rejected:
                            if any(ci in _DBG_TRACE for ci in ch):
                                ch_info = [(ci, f"({centroids[ci][0]:.0f},{centroids[ci][1]:.0f}) e={comp_elongation[ci]:.1f} a={comp_area[ci]}") for ci in ch]
                                print(f"  [DBG] Iter {_recycle_iter}: REJECTED chain {ch_info} reason={reason}")
                    validated_chains.extend(accepted)

                    if not rejected:
                        break  # nothing to recycle

                    # Free components from rejected chains, but for pairs
                    # rejected due to pair_shape, keep the more
                    # likely non-trail component ("culprit") permanently
                    # used so it can't steal trail dashes on rebuild.
                    # Culprit determination:
                    #   - If one has very low elong (< 2.0): that's a
                    #     stone/dot, keep it used.
                    #   - Otherwise: the component whose PCA direction
                    #     deviates MORE from the inter-centroid direction
                    #     is more likely a contour/building fragment.
                    recycled = set()
                    for chain, reason in rejected:
                        if reason == 'pair_shape' and len(chain) == 2:
                            ci0, ci1 = chain[0], chain[1]
                            e0 = comp_elongation[ci0]
                            e1 = comp_elongation[ci1]
                            if min(e0, e1) < 2.0:
                                # Low-elong component is clearly non-trail
                                culprit = ci0 if e0 < e1 else ci1
                            else:
                                # Both elongated — use PCA-IC deviation
                                # to pick the worse match
                                dx_ic = centroids[ci1][0] - centroids[ci0][0]
                                dy_ic = centroids[ci1][1] - centroids[ci0][1]
                                ic_dir = np.arctan2(dy_ic, dx_ic)
                                def _pca_ic_dev(ci):
                                    d = comp_pca_dir[ci]
                                    ad = abs(d - ic_dir)
                                    return min(ad % np.pi, np.pi - ad % np.pi)
                                dev0 = _pca_ic_dev(ci0)
                                dev1 = _pca_ic_dev(ci1)
                                culprit = ci0 if dev0 > dev1 else ci1
                            victim = ci1 if culprit == ci0 else ci0
                            used[victim] = False
                            recycled.add(victim)
                            # culprit stays used
                        else:
                            for ci in chain:
                                used[ci] = False
                                recycled.add(ci)

                    if not recycled:
                        break

                    # Rebuild chains from recycled components
                    # (validated chain components stay used)
                    for chain in validated_chains:
                        for ci in chain:
                            used[ci] = True

                    recycle_mask = np.zeros(n_candidates, dtype=bool)
                    for ci in recycled:
                        recycle_mask[ci] = True

                    chains = build_chains_greedy(used, candidate_mask=recycle_mask)
                    total_chains_built += len(chains)
                    if not chains:
                        break  # no new chains formed from recycled
                else:
                    # Loop completed without break — validate final batch
                    if chains:
                        accepted, _ = validate_chains(chains)
                        validated_chains.extend(accepted)

                # --- Step 3b: Extend and merge validated chains ---
                # After validation, try to:
                # 1. Extend chain endpoints to nearby unused dashes
                # 2. Merge chains whose endpoints are close + direction-consistent
                # This handles cases where a component was "stranded" (not in
                # any validated chain) but is clearly part of a nearby trail.

                # Mark all validated chain components as used
                used_validated = np.zeros(n_candidates, dtype=bool)
                for chain in validated_chains:
                    for ci in chain:
                        used_validated[ci] = True

                # Extension: try to add unused dashes to each chain's endpoints
                MAX_EXTEND_ANGLE = 45  # degrees — slightly more lenient than chain building
                changed = True
                while changed:
                    changed = False
                    for chain_idx, chain in enumerate(validated_chains):
                        # Try extending from both ends
                        for end_pos, direction_sign in [(0, -1), (-1, 1)]:
                            end_ci = chain[end_pos]
                            # Get chain direction at this end
                            if len(chain) >= 2:
                                if end_pos == 0:
                                    # Direction from chain[1] to chain[0] (backward)
                                    dx_d = centroids[chain[0]][0] - centroids[chain[1]][0]
                                    dy_d = centroids[chain[0]][1] - centroids[chain[1]][1]
                                else:
                                    # Direction from chain[-2] to chain[-1] (forward)
                                    dx_d = centroids[chain[-1]][0] - centroids[chain[-2]][0]
                                    dy_d = centroids[chain[-1]][1] - centroids[chain[-2]][1]
                                end_dir = np.arctan2(dy_d, dx_d)
                            else:
                                continue  # single-element chain, skip

                            # Look for unused neighbors within wider gap
                            best_neighbor = None
                            best_score = -1
                            for neighbor, dist, angle in adjacency_wide[end_ci]:
                                if used_validated[neighbor]:
                                    continue
                                # Skip components with extreme elongation
                                if comp_elongation[neighbor] > MAX_ELONG_DASH:
                                    continue
                                # Skip components near cliff faces
                                if comp_near_cliff[neighbor]:
                                    continue
                                # Check angle consistency
                                adiff = abs(((angle - end_dir) + np.pi) % (2*np.pi) - np.pi)
                                if adiff > np.radians(MAX_EXTEND_ANGLE):
                                    continue

                                score = 1.0 / (dist + 1) * (1.0 - adiff / np.pi)
                                if score > best_score:
                                    best_score = score
                                    best_neighbor = neighbor

                            if best_neighbor is not None:
                                # Add to chain
                                if end_pos == 0:
                                    validated_chains[chain_idx] = [best_neighbor] + chain
                                else:
                                    validated_chains[chain_idx] = chain + [best_neighbor]
                                chain = validated_chains[chain_idx]
                                used_validated[best_neighbor] = True
                                changed = True

                # Merge: connect validated chains at close endpoints
                MAX_MERGE_ANGLE = 45  # degrees
                merged = True
                while merged:
                    merged = False
                    n_chains = len(validated_chains)
                    for i in range(n_chains):
                        if validated_chains[i] is None:
                            continue
                        for j in range(i + 1, n_chains):
                            if validated_chains[j] is None:
                                continue
                            ci = validated_chains[i]
                            cj = validated_chains[j]
                            # Check all 4 endpoint combinations
                            endpoints = [
                                (ci[-1], ci[-2], cj[0], cj[1], 'tail-head',
                                 lambda: ci + cj),
                                (ci[-1], ci[-2], cj[-1], cj[-2], 'tail-tail',
                                 lambda: ci + list(reversed(cj))),
                                (ci[0], ci[1], cj[0], cj[1], 'head-head',
                                 lambda: list(reversed(ci)) + cj),
                                (ci[0], ci[1], cj[-1], cj[-2], 'head-tail',
                                 lambda: cj + ci),
                            ]
                            for end_a, prev_a, end_b, prev_b, label, merge_fn in endpoints:
                                dx = centroids[end_b][0] - centroids[end_a][0]
                                dy = centroids[end_b][1] - centroids[end_a][1]
                                dist = np.sqrt(dx*dx + dy*dy)
                                if dist > MAX_EXTEND_MERGE_GAP or dist < 1:
                                    continue
                                # Direction from end_a to end_b
                                merge_angle = np.arctan2(dy, dx)
                                # Direction of chain i at endpoint a
                                dx_a = centroids[end_a][0] - centroids[prev_a][0]
                                dy_a = centroids[end_a][1] - centroids[prev_a][1]
                                dir_a = np.arctan2(dy_a, dx_a)
                                # Direction of chain j at endpoint b (incoming)
                                dx_b = centroids[end_b][0] - centroids[prev_b][0]
                                dy_b = centroids[end_b][1] - centroids[prev_b][1]
                                dir_b = np.arctan2(dy_b, dx_b)
                                # Check both endpoints are consistent with merge direction
                                adiff_a = abs(((merge_angle - dir_a) + np.pi) % (2*np.pi) - np.pi)
                                adiff_b = abs(((merge_angle + np.pi - dir_b) + np.pi) % (2*np.pi) - np.pi)
                                if adiff_a > np.radians(MAX_MERGE_ANGLE):
                                    continue
                                if adiff_b > np.radians(MAX_MERGE_ANGLE):
                                    continue
                                # Block merge through cliff areas
                                mid_x = int(round(
                                    (centroids[end_a][0] +
                                     centroids[end_b][0]) / 2))
                                mid_y = int(round(
                                    (centroids[end_a][1] +
                                     centroids[end_b][1]) / 2))
                                if (0 <= mid_y < h and
                                        0 <= mid_x < w and
                                        cliff_near[mid_y, mid_x]):
                                    continue
                                # Merge!
                                validated_chains[i] = merge_fn()
                                validated_chains[j] = None
                                merged = True
                                break
                            if merged:
                                break
                        if merged:
                            break
                    # Clean up None entries
                    if merged:
                        validated_chains = [c for c in validated_chains if c is not None]

                # --- Step 3c: Cliff hachure chain rejection ---
                # Cliff tick marks (hachures) can form chains that look
                # like footpath dashes. These hachure chains run PARALLEL
                # to the cliff face. Reject chains near cliff faces whose
                # direction is aligned with the cliff.
                # Additional check: hachure TICKS are perpendicular to the
                # cliff face (and thus to the chain direction), while real
                # trail dashes are parallel to the chain direction. Use
                # median component PCA-chain direction alignment to
                # distinguish.
                # Also reject chains where most components are near cliffs
                # — these are almost certainly cliff features, not trails.
                CLIFF_HACHURE_DIST = 60  # max distance to cliff face (widened from 40)
                CLIFF_HACHURE_ANGLE = 25  # max angle diff (parallel)
                HACHURE_PCA_MIN_DEV = 30  # min median PCA-chain deviation for hachures (degrees)
                CLIFF_COMP_FRAC = 0.5  # reject if >= 50% of components are near a cliff
                if cliff_faces:
                    n_before_cliff_reject = len(validated_chains)
                    cliff_filtered = []
                    for chain in validated_chains:
                        if len(chain) < 2:
                            cliff_filtered.append(chain)
                            continue

                        # Check what fraction of chain components are
                        # near cliff faces
                        n_near = sum(
                            1 for ci in chain if comp_near_cliff[ci])
                        cliff_frac = n_near / len(chain)
                        if cliff_frac >= CLIFF_COMP_FRAC:
                            # Most components are near cliffs — reject
                            continue

                        # Chain direction: first to last centroid
                        c0 = centroids[chain[0]]
                        c1 = centroids[chain[-1]]
                        chain_dir = np.arctan2(
                            c1[1] - c0[1], c1[0] - c0[0]
                        )
                        # Chain center
                        chain_cx = sum(
                            centroids[ci][0] for ci in chain
                        ) / len(chain)
                        chain_cy = sum(
                            centroids[ci][1] for ci in chain
                        ) / len(chain)
                        # Check against ALL nearby cliff faces (no break)
                        is_hachure = False
                        for cx_cf, cy_cf, dir_cf in cliff_faces:
                            dist_to_cliff = np.sqrt(
                                (chain_cx - cx_cf) ** 2 +
                                (chain_cy - cy_cf) ** 2
                            )
                            if dist_to_cliff > CLIFF_HACHURE_DIST:
                                continue
                            # Check if chain is parallel to cliff
                            adiff = abs(
                                ((chain_dir - dir_cf) + np.pi)
                                % (2 * np.pi) - np.pi
                            )
                            adiff = min(adiff, np.pi - adiff)
                            if adiff < np.radians(CLIFF_HACHURE_ANGLE):
                                # Chain direction is parallel to cliff.
                                # But is it actually hachures or a real
                                # trail running along the cliff?
                                # Hachure ticks are PERPENDICULAR to the
                                # cliff/chain direction, while trail dashes
                                # are PARALLEL. Check median component PCA
                                # deviation from chain direction.
                                pca_devs = []
                                for ci in chain:
                                    pd = abs(
                                        ((comp_pca_dir[ci] - chain_dir)
                                         + np.pi) % (2*np.pi) - np.pi
                                    )
                                    pd = min(pd, np.pi - pd)
                                    pca_devs.append(pd)
                                median_pca_dev = np.median(pca_devs)
                                if median_pca_dev >= np.radians(
                                        HACHURE_PCA_MIN_DEV):
                                    # Components are NOT aligned with chain
                                    # direction — consistent with hachure
                                    # ticks perpendicular to the cliff
                                    is_hachure = True
                                    break
                                # else: components aligned with chain dir
                                # = real trail dashes, not hachures
                        if not is_hachure:
                            cliff_filtered.append(chain)
                    validated_chains = cliff_filtered
                    n_rejected = (n_before_cliff_reject -
                                  len(validated_chains))
                    if n_rejected > 0:
                        print(f"  Cliff hachure rejection: {n_rejected} "
                              f"chains rejected")

                # --- Step 4: Mark validated chain pixels as trail ---
                trail_pixel_count = 0
                for chain in validated_chains:
                    for ci in chain:
                        if ci in comp_pixels:
                            ys, xs = comp_pixels[ci]
                            result[ys, xs] = type_idx["trail"]
                            trail_pixel_count += len(ys)

                # Also mark pixels BETWEEN dashes (the gap pixels that are
                # on the trail line but happen to be light). This helps the
                # GPS analysis see continuous trail coverage.
                for chain in validated_chains:
                    chain_centroids = centroids[chain]
                    for k in range(len(chain) - 1):
                        cx0, cy0 = chain_centroids[k]
                        cx1, cy1 = chain_centroids[k + 1]
                        dist = np.sqrt(
                            (cx1-cx0)**2 + (cy1-cy0)**2
                        )
                        n_steps = max(int(dist), 1)
                        for step in range(1, n_steps):
                            t = step / n_steps
                            px = int(round(cx0 + t * (cx1 - cx0)))
                            py = int(round(cy0 + t * (cy1 - cy0)))
                            if 0 <= py < h and 0 <= px < w:
                                # Only mark if currently light terrain
                                # (don't overwrite contour/road/water)
                                if result[py, px] in light_terrain:
                                    result[py, px] = type_idx["trail"]
                                    trail_pixel_count += 1

                stats["trail_pixels"] = trail_pixel_count
                stats["trail_chains"] = len(validated_chains)
                stats["trail_candidates"] = n_candidates
                stats["trail_chains_before_validation"] = total_chains_built

                # --- Step 5: Major path detection (ISOM 506) ---
                # Major paths have LARGER dashes (60-100px long, 3-7px wide
                # = 200-700px area) with gaps of 3-8px. These dashes often
                # merge with crossing contour lines into components of
                # 400-1700px. They are STILL dashed — the dash-gap pattern
                # is the key discriminator vs solid building outlines/fences.
                #
                # Strategy: chain large achromatic dark components using
                # their PCA direction, with center-to-center spacing of
                # ~80-100px. Validate gaps between dashes are light terrain.
                # Reject chains surrounded by urban terrain (gray/road).
                #
                # Building outlines: continuous solid lines (no light gaps),
                # surrounded by gray terrain.
                # Fences: solid with regular fork marks, but continuous.

                MAJOR_DASH_MIN = 200    # min component area
                MAJOR_DASH_MAX = 2000   # max component area
                MAJOR_GAP = 120         # max center-to-center distance
                MAJOR_MIN_CHAIN = 2     # min dashes in a valid chain
                MAJOR_MAX_ANGLE_DEV = 40  # max angle deviation in degrees
                MAJOR_MIN_ELONG = 2.0   # min PCA elongation ratio

                # Find major dash candidates
                major_valid_mask = (
                    (comp_sizes >= MAJOR_DASH_MIN) &
                    (comp_sizes <= MAJOR_DASH_MAX)
                )
                major_ids = comp_ids[major_valid_mask]

                # --- Step 5a: Split oversized fused components ---
                # Major path dashes often merge with crossing contour
                # lines or adjacent dashes into components > 2000px.
                # Apply morphological opening (erosion + dilation) to
                # break thin bridges, then re-label to recover
                # individual dashes.
                cross_kern = np.array(
                    [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool
                )
                oversized_mask = comp_sizes > MAJOR_DASH_MAX
                oversized_ids = comp_ids[oversized_mask]
                split_comps = []  # (global_ys, global_xs, comp_area)
                for ov_id in oversized_ids:
                    sl = dark_slices[ov_id - 1]
                    if sl is None:
                        continue
                    comp_local = labeled_dark[sl] == ov_id
                    # Morphological opening to break bridges
                    opened = ndimage.binary_erosion(
                        comp_local, structure=cross_kern,
                        iterations=1)
                    opened = ndimage.binary_dilation(
                        opened, structure=cross_kern,
                        iterations=1)
                    sub_labeled, n_sub = ndimage.label(opened)
                    if n_sub <= 1:
                        continue  # opening didn't split it
                    for sub_id in range(1, n_sub + 1):
                        sub_mask = sub_labeled == sub_id
                        sub_area = int(np.sum(sub_mask))
                        if (sub_area >= MAJOR_DASH_MIN and
                                sub_area <= MAJOR_DASH_MAX):
                            sub_ys, sub_xs = np.where(sub_mask)
                            split_comps.append((
                                sub_ys + sl[0].start,
                                sub_xs + sl[1].start,
                                sub_area
                            ))

                # Compute centroids and PCA direction for each
                major_centroids = []
                major_comp_pixels = {}
                major_directions = []
                # Track rejected components for post-chain extension
                # (cx, cy, direction, pixels, teeth_ratio, elong)
                major_teeth_rejected = []

                for idx_m, comp_id in enumerate(major_ids):
                    sl = dark_slices[comp_id - 1]
                    if sl is None:
                        continue
                    comp_local = labeled_dark[sl] == comp_id
                    ys_m, xs_m = np.where(comp_local)
                    if len(ys_m) < 10:
                        continue

                    # PCA for elongation and direction
                    pts_arr = np.column_stack([
                        xs_m.astype(float), ys_m.astype(float)
                    ])
                    pts_centered = pts_arr - pts_arr.mean(axis=0)
                    cov = np.cov(pts_centered.T)
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    elong_ratio = (np.sqrt(eigvals[1] / max(eigvals[0], 0.01))
                                   if eigvals[0] > 0 else 999)
                    # PCA width = 2*sqrt of minor eigenvalue
                    # (approx. component width across its narrow axis)
                    pca_width_m = 2.0 * np.sqrt(max(eigvals[0], 0.01))

                    # --- Cliff filter (teeth_ratio) ---
                    # Cliff symbols (ISOM 201) have a thick face with
                    # perpendicular hachure tick marks. When eroded, the
                    # teeth disappear leaving only the spine. Cliffs have
                    # teeth_ratio > 2.0; trail dashes merged with contour
                    # crossings have 1.3-1.8.
                    # Building outlines (teeth ~1.4) are caught by the
                    # chain-level ring_urban validation instead.
                    CLIFF_TEETH_THRESH_MAJOR = 2.0
                    # Wall/building filter: thick components with moderate
                    # elongation are walls/fences, not trail dashes.
                    # Real trail dashes: PCA width 8-25px (up to 47 with
                    # contour fusion, but then elong > 5).
                    # Walls: PCA width 30-37px with elong 3-4.
                    MAJOR_MAX_PCA_WIDTH = 30.0  # px
                    MAJOR_WIDTH_MIN_ELONG = 5.0  # need high elong if wide
                    comp_area_m = len(ys_m)
                    cross_kernel = np.array(
                        [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool
                    )
                    spine = ndimage.binary_erosion(
                        comp_local, structure=cross_kernel, iterations=2
                    )
                    spine_area = int(np.sum(spine))
                    if spine_area == 0:
                        continue  # erosion destroyed it — not a trail dash
                    teeth_area = comp_area_m - spine_area
                    teeth_ratio = teeth_area / spine_area
                    direction = np.arctan2(eigvecs[1, 1], eigvecs[0, 1])
                    cy = sl[0].start + np.mean(ys_m)
                    cx = sl[1].start + np.mean(xs_m)

                    # Wall/building filter: wide + low-elong = wall
                    is_wall = (pca_width_m > MAJOR_MAX_PCA_WIDTH and
                               elong_ratio < MAJOR_WIDTH_MIN_ELONG)

                    # Cliff proximity filter: components near detected
                    # cliff faces with elevated teeth_ratio are likely
                    # cliff hachures, not trail dashes.
                    CLIFF_TEETH_SOFT = 1.5  # lower threshold near cliffs
                    is_cliff_nearby = False
                    if (cliff_kd_tree is not None and
                            teeth_ratio >= CLIFF_TEETH_SOFT):
                        d_cf, _ = cliff_kd_tree.query([cx, cy])
                        if d_cf <= CLIFF_PROXIMITY_RADIUS:
                            is_cliff_nearby = True

                    if (elong_ratio < MAJOR_MIN_ELONG or
                            teeth_ratio > CLIFF_TEETH_THRESH_MAJOR or
                            is_wall or is_cliff_nearby):
                        # Save for post-chain extension: low-elong
                        # (junction blobs) or high-teeth (contour-merged)
                        # can be rescued if adjacent to validated chain.
                        # Walls are also saved but blocked in Step 5b
                        # by the is_wall check.
                        if os.environ.get("DEBUG_MAJOR"):
                            reasons_r = []
                            if elong_ratio < MAJOR_MIN_ELONG:
                                reasons_r.append(f"elong={elong_ratio:.1f}")
                            if teeth_ratio > CLIFF_TEETH_THRESH_MAJOR:
                                reasons_r.append(f"teeth={teeth_ratio:.2f}")
                            if is_wall:
                                reasons_r.append(
                                    f"wall(w={pca_width_m:.1f},"
                                    f"e={elong_ratio:.1f})")
                            if is_cliff_nearby:
                                reasons_r.append(
                                    f"cliff_near(t={teeth_ratio:.2f},"
                                    f"d={d_cf:.0f})")
                            print(f"  MAJOR REJECT comp at "
                                  f"({cx:.0f},{cy:.0f}) area="
                                  f"{comp_area_m} "
                                  f"{', '.join(reasons_r)}")
                        major_teeth_rejected.append((
                            cx, cy, direction,
                            (ys_m + sl[0].start, xs_m + sl[1].start),
                            teeth_ratio, elong_ratio,
                            pca_width_m
                        ))
                        continue

                    mi = len(major_centroids)
                    major_centroids.append((cx, cy))
                    major_directions.append(direction)
                    major_comp_pixels[mi] = (
                        ys_m + sl[0].start, xs_m + sl[1].start
                    )

                # Process split components from oversized opening
                for sp_ys, sp_xs, sp_area in split_comps:
                    if sp_area < 10:
                        continue
                    pts_arr = np.column_stack([
                        sp_xs.astype(float), sp_ys.astype(float)
                    ])
                    pts_centered = pts_arr - pts_arr.mean(axis=0)
                    cov = np.cov(pts_centered.T)
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    elong_ratio = (
                        np.sqrt(eigvals[1] / max(eigvals[0], 0.01))
                        if eigvals[0] > 0 else 999)
                    pca_width_sp = 2.0 * np.sqrt(max(eigvals[0], 0.01))
                    # Teeth ratio using bounding-box local mask
                    y_min, y_max = sp_ys.min(), sp_ys.max()
                    x_min, x_max = sp_xs.min(), sp_xs.max()
                    h_sp = y_max - y_min + 1
                    w_sp = x_max - x_min + 1
                    comp_local_sp = np.zeros(
                        (h_sp, w_sp), dtype=bool)
                    comp_local_sp[sp_ys - y_min,
                                  sp_xs - x_min] = True
                    cross_kernel = np.array(
                        [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                        dtype=bool)
                    spine_sp = ndimage.binary_erosion(
                        comp_local_sp,
                        structure=cross_kernel, iterations=2)
                    spine_area_sp = int(np.sum(spine_sp))
                    if spine_area_sp == 0:
                        continue
                    teeth_ratio_sp = (
                        (sp_area - spine_area_sp) / spine_area_sp)
                    direction_sp = np.arctan2(
                        eigvecs[1, 1], eigvecs[0, 1])
                    cy_sp = float(np.mean(sp_ys))
                    cx_sp = float(np.mean(sp_xs))
                    is_wall_sp = (pca_width_sp > MAJOR_MAX_PCA_WIDTH and
                                   elong_ratio < MAJOR_WIDTH_MIN_ELONG)
                    if (elong_ratio < MAJOR_MIN_ELONG or
                            teeth_ratio_sp >
                            CLIFF_TEETH_THRESH_MAJOR or
                            is_wall_sp):
                        major_teeth_rejected.append((
                            cx_sp, cy_sp, direction_sp,
                            (sp_ys, sp_xs), teeth_ratio_sp,
                            elong_ratio, pca_width_sp
                        ))
                        continue
                    mi = len(major_centroids)
                    major_centroids.append((cx_sp, cy_sp))
                    major_directions.append(direction_sp)
                    major_comp_pixels[mi] = (sp_ys, sp_xs)

                major_path_pixels = 0
                major_chain_count = 0

                if len(major_centroids) >= MAJOR_MIN_CHAIN:
                    major_centroids_arr = np.array(major_centroids)
                    major_dirs_arr = np.array(major_directions)

                    # Build KD-tree and find pairs
                    major_tree = cKDTree(major_centroids_arr)
                    major_pairs = major_tree.query_pairs(MAJOR_GAP)

                    # Adjacency with direction + alignment check
                    major_adj = {i: [] for i in range(len(major_centroids))}
                    for i, j in major_pairs:
                        dx_m = major_centroids_arr[j][0] - major_centroids_arr[i][0]
                        dy_m = major_centroids_arr[j][1] - major_centroids_arr[i][1]
                        dist_m = np.sqrt(dx_m*dx_m + dy_m*dy_m)
                        if dist_m < 1:
                            continue
                        pair_angle = np.arctan2(dy_m, dx_m)

                        # Check alignment: the pair direction should align
                        # with both components' PCA directions
                        def angle_diff(a, b):
                            d = abs(((a - b) + np.pi) % (2*np.pi) - np.pi)
                            return min(d, np.pi - d)  # treat 180° as 0°

                        align_i = angle_diff(pair_angle, major_dirs_arr[i])
                        align_j = angle_diff(pair_angle, major_dirs_arr[j])

                        if (align_i < np.radians(MAJOR_MAX_ANGLE_DEV) and
                                align_j < np.radians(MAJOR_MAX_ANGLE_DEV)):
                            major_adj[i].append((j, dist_m, pair_angle))
                            major_adj[j].append((
                                i, dist_m, pair_angle + np.pi
                            ))

                    # Greedy chain building (same as footpath)
                    major_used = np.zeros(len(major_centroids), dtype=bool)
                    major_chains = []

                    def extend_major(start, direction_m, _):
                        current_m = start
                        cur_dir = direction_m
                        extended_m = []
                        while True:
                            best_m = None
                            best_sc = -1
                            for nb, d, a in major_adj[current_m]:
                                if major_used[nb]:
                                    continue
                                adiff_m = abs(
                                    ((a - cur_dir) + np.pi) % (2*np.pi)
                                    - np.pi
                                )
                                if adiff_m > np.radians(MAJOR_MAX_ANGLE_DEV):
                                    continue
                                sc = (1.0 / (d + 1) *
                                      (1.0 - adiff_m / np.pi))
                                if sc > best_sc:
                                    best_sc = sc
                                    best_m = (nb, d, a)
                            if best_m is None:
                                break
                            nb, d, a = best_m
                            major_used[nb] = True
                            extended_m.append(nb)
                            alpha_m = 0.3
                            adiff_m = (
                                ((a - cur_dir) + np.pi) % (2*np.pi) - np.pi
                            )
                            cur_dir = cur_dir + alpha_m * adiff_m
                            current_m = nb
                        return extended_m

                    order_m = np.argsort(major_centroids_arr[:, 0])
                    for start_m in order_m:
                        if major_used[start_m]:
                            continue
                        major_used[start_m] = True
                        best_chain_m = [start_m]
                        for nb, d, a in major_adj[start_m]:
                            if major_used[nb]:
                                continue
                            backup_m = major_used.copy()
                            major_used[nb] = True
                            fwd = [nb] + extend_major(nb, a, [start_m, nb])
                            bwd = extend_major(start_m, a + np.pi, [start_m])
                            cand_m = (list(reversed(bwd)) +
                                      [start_m] + fwd)
                            if len(cand_m) > len(best_chain_m):
                                best_chain_m = cand_m
                            else:
                                major_used[:] = backup_m
                                major_used[start_m] = True
                        if len(best_chain_m) >= MAJOR_MIN_CHAIN:
                            major_chains.append(best_chain_m)
                        else:
                            for ci_m in best_chain_m:
                                major_used[ci_m] = False

                    # Validate major chains: check gap terrain
                    validated_major = []
                    for mchain in major_chains:
                        mc_centroids = major_centroids_arr[mchain]

                        # --- Gap terrain check ---
                        gap_light = 0
                        gap_dark = 0
                        gap_gray = 0
                        gap_total_m = 0

                        for k in range(len(mchain) - 1):
                            cx0, cy0 = mc_centroids[k]
                            cx1, cy1 = mc_centroids[k + 1]
                            dist_k = np.sqrt(
                                (cx1-cx0)**2 + (cy1-cy0)**2
                            )
                            # Sample at the midpoint (the gap)
                            mx = (cx0 + cx1) / 2
                            my = (cy0 + cy1) / 2
                            for dy_s in range(-2, 3):
                                for dx_s in range(-2, 3):
                                    py_s = int(round(my)) + dy_s
                                    px_s = int(round(mx)) + dx_s
                                    if 0 <= py_s < h and 0 <= px_s < w:
                                        t_s = result[py_s, px_s]
                                        gap_total_m += 1
                                        if t_s in light_terrain:
                                            gap_light += 1
                                        elif t_s == gray_type:
                                            gap_gray += 1

                        if gap_total_m == 0:
                            continue

                        gap_light_frac = gap_light / gap_total_m
                        gap_gray_frac = gap_gray / gap_total_m

                        # --- Surrounding terrain ring check ---
                        ring_light_m = 0
                        ring_urban_m = 0
                        ring_forbidden_m = 0
                        ring_black_m = 0
                        ring_total_m = 0
                        for cx_r, cy_r in mc_centroids:
                            for dy_r in range(-12, 13):
                                for dx_r in range(-12, 13):
                                    r2 = dx_r*dx_r + dy_r*dy_r
                                    if r2 < 36 or r2 > 144:  # 6-12px ring
                                        continue
                                    py_r = int(round(cy_r)) + dy_r
                                    px_r = int(round(cx_r)) + dx_r
                                    if 0 <= py_r < h and 0 <= px_r < w:
                                        t_r = result[py_r, px_r]
                                        ring_total_m += 1
                                        if t_r in light_terrain:
                                            ring_light_m += 1
                                        elif (t_r == gray_type or
                                              t_r == road_type):
                                            ring_urban_m += 1
                                        elif t_r == forbidden_type:
                                            ring_forbidden_m += 1
                                        elif t_r == black_symbol_type:
                                            ring_black_m += 1

                        ring_urban_frac_m = (ring_urban_m /
                                             max(ring_total_m, 1))
                        ring_forbidden_frac_m = (ring_forbidden_m /
                                                  max(ring_total_m, 1))
                        ring_black_frac_m = (ring_black_m /
                                              max(ring_total_m, 1))

                        # --- Endpoint connectivity check ---
                        # Trails often start/end at roads or other
                        # trails. Check if either endpoint is near
                        # a road or existing trail pixel.
                        # Uses original_road_mask (pre narrow-brown
                        # reclassification) because road edges thin out
                        # at trail junctions and get reclassified as
                        # contour by the morphological opening step.
                        endpoint_connected = False
                        for ep_idx in [0, -1]:
                            ex, ey = mc_centroids[ep_idx]
                            for dy_e in range(-15, 16):
                                for dx_e in range(-15, 16):
                                    if dx_e*dx_e + dy_e*dy_e > 225:
                                        continue
                                    py_e = int(round(ey)) + dy_e
                                    px_e = int(round(ex)) + dx_e
                                    if 0 <= py_e < h and 0 <= px_e < w:
                                        t_e = result[py_e, px_e]
                                        if (t_e == road_type or
                                                t_e == type_idx["trail"] or
                                                original_road_mask[py_e, px_e]):
                                            endpoint_connected = True
                                            break
                                if endpoint_connected:
                                    break
                            if endpoint_connected:
                                break

                        # --- Validation ---
                        # Reject if: surrounded by urban (buildings)
                        # Reject if: gaps are gray (building interior)
                        # Accept if: gaps are light terrain (forest/open)
                        #
                        # Short chains (2 dashes) need stricter criteria
                        is_short_m = len(mchain) < 4
                        gap_min = 0.40 if is_short_m else 0.25
                        urban_max = 0.25 if is_short_m else 0.35
                        gray_max = 0.20 if is_short_m else 0.30

                        # Endpoint connectivity relaxes thresholds
                        if endpoint_connected:
                            gap_min *= 0.7
                            urban_max *= 1.3
                            gray_max *= 1.5

                        # Strong gap evidence overrides urban ring:
                        # if gaps are clearly light terrain (>60%), the
                        # dash-gap pattern is confirmed regardless of
                        # surrounding buildings. Trails can run through
                        # or along housing areas.
                        # Only for longer chains (>=4 dashes) — short
                        # chains in urban areas are often building
                        # outlines (e.g. FP at 2932,1761).
                        if gap_light_frac >= 0.60 and not is_short_m:
                            urban_max = 1.0  # effectively disable

                        # NOTE: ring_black_frac check removed for major
                        # paths. Major dashes are large black components
                        # (200-2000px) and neighboring dashes in the
                        # same chain inflate ring_black_frac to 0.35+.
                        # Cliff proximity and teeth ratio are sufficient
                        # to catch FPs.

                        # Cliff proximity: reject if most chain
                        # centroids are near cliff faces
                        near_cliff_count = 0
                        if cliff_kd_tree is not None:
                            for mi_cf in mchain:
                                mcx, mcy = major_centroids[mi_cf]
                                d_cf, _ = cliff_kd_tree.query(
                                    [mcx, mcy])
                                if d_cf <= CLIFF_PROXIMITY_RADIUS:
                                    near_cliff_count += 1
                        cliff_frac_m = (near_cliff_count /
                                        max(len(mchain), 1))

                        _dbg_major = os.environ.get("DEBUG_MAJOR")
                        if _dbg_major:
                            _mc0 = major_centroids[mchain[0]]
                            print(f"  MAJOR chain len={len(mchain)} "
                                  f"start=({_mc0[0]:.0f},{_mc0[1]:.0f}) "
                                  f"gap_light={gap_light_frac:.2f}(>={gap_min:.2f}) "
                                  f"gap_gray={gap_gray_frac:.2f}(<={gray_max:.2f}) "
                                  f"ring_urban={ring_urban_frac_m:.2f}(<={urban_max:.2f}) "
                                  f"ring_forb={ring_forbidden_frac_m:.2f} "
                                  f"cliff={cliff_frac_m:.2f}")
                        if (gap_light_frac >= gap_min and
                                gap_gray_frac <= gray_max and
                                ring_urban_frac_m <= urban_max and
                                ring_forbidden_frac_m <= RING_FORBIDDEN_MAX and
                                cliff_frac_m < 0.5):
                            validated_major.append(list(mchain))
                        elif _dbg_major:
                            reasons = []
                            if gap_light_frac < gap_min:
                                reasons.append(f"gap_light")
                            if gap_gray_frac > gray_max:
                                reasons.append(f"gap_gray")
                            if ring_urban_frac_m > urban_max:
                                reasons.append(f"ring_urban")
                            if ring_forbidden_frac_m > RING_FORBIDDEN_MAX:
                                reasons.append(f"ring_forb")
                            if cliff_frac_m >= 0.5:
                                reasons.append(f"cliff")
                            print(f"    -> REJECTED: {', '.join(reasons)}")

                    # --- Step 5b: Extend validated major chains ---
                    # Try to extend chain endpoints using teeth-rejected
                    # components. Trail dashes merged with contour lines
                    # have high teeth_ratio but can be rescued if they
                    # are near a validated chain endpoint with consistent
                    # PCA direction.
                    MAJOR_EXTEND_ANGLE = 60  # degrees, relaxed vs build
                    MAJOR_EXTEND_TEETH_MAX = 3.0  # reject cliff faces (teeth>2)
                    # Min elongation for Step 5b extension candidates.
                    # Junction blobs have elong ~1.5-2.0; square building
                    # footprints have elong ~1.0. Threshold blocks walls
                    # while allowing real junctions.
                    MAJOR_EXTEND_MIN_ELONG = 1.3
                    if (major_teeth_rejected and
                            len(validated_major) > 0):
                        tr_arr = np.array([
                            (cx, cy) for cx, cy, _, _, _, _, _ in
                            major_teeth_rejected
                        ])
                        tr_dirs = np.array([
                            d for _, _, d, _, _, _, _ in major_teeth_rejected
                        ])
                        tr_teeth = np.array([
                            t for _, _, _, _, t, _, _ in major_teeth_rejected
                        ])
                        tr_elongs = np.array([
                            e for _, _, _, _, _, e, _ in major_teeth_rejected
                        ])
                        tr_widths = np.array([
                            w for _, _, _, _, _, _, w in major_teeth_rejected
                        ])
                        tr_used = np.zeros(len(major_teeth_rejected),
                                           dtype=bool)
                        tr_tree = cKDTree(tr_arr)

                        for vchain in validated_major:
                            # Try extending from both endpoints
                            for ep_side in [0, -1]:
                                ep_mi = vchain[ep_side]
                                ep_cx, ep_cy = major_centroids[ep_mi]
                                # Chain direction at endpoint
                                if len(vchain) >= 2:
                                    if ep_side == 0:
                                        # backward: from [1] to [0]
                                        nx = major_centroids[vchain[1]]
                                        ep_dir = np.arctan2(
                                            ep_cy - nx[1],
                                            ep_cx - nx[0])
                                    else:
                                        nx = major_centroids[vchain[-2]]
                                        ep_dir = np.arctan2(
                                            ep_cy - nx[1],
                                            ep_cx - nx[0])
                                else:
                                    ep_dir = major_dirs_arr[ep_mi]

                                # Find nearby teeth-rejected comps
                                cands = tr_tree.query_ball_point(
                                    [ep_cx, ep_cy], MAJOR_GAP)
                                # Extend greedily
                                cur_x, cur_y = ep_cx, ep_cy
                                cur_dir = ep_dir
                                while cands:
                                    best_ci = None
                                    best_sc = -1
                                    for ci in cands:
                                        if tr_used[ci]:
                                            continue
                                        if tr_teeth[ci] > MAJOR_EXTEND_TEETH_MAX:
                                            continue
                                        # Block square building footprints
                                        # (elong ~1.0). Real junction blobs
                                        # are elong ~1.5-2.0.
                                        if tr_elongs[ci] < MAJOR_EXTEND_MIN_ELONG:
                                            continue
                                        # Block wide wall components
                                        if (tr_widths[ci] > MAJOR_MAX_PCA_WIDTH
                                                and tr_elongs[ci] <
                                                MAJOR_WIDTH_MIN_ELONG):
                                            continue
                                        # Block extension into cliff areas
                                        tcx, tcy = tr_arr[ci]
                                        if (cliff_kd_tree is not None):
                                            d_cf_ext, _ = cliff_kd_tree.query(
                                                [tcx, tcy])
                                            if d_cf_ext <= CLIFF_PROXIMITY_RADIUS:
                                                continue
                                        dx_t = tcx - cur_x
                                        dy_t = tcy - cur_y
                                        d_t = np.sqrt(
                                            dx_t*dx_t + dy_t*dy_t)
                                        if d_t < 1 or d_t > MAJOR_GAP:
                                            continue
                                        a_t = np.arctan2(dy_t, dx_t)
                                        # Check direction from current
                                        adiff = abs(
                                            ((a_t - cur_dir) + np.pi)
                                            % (2*np.pi) - np.pi)
                                        adiff = min(adiff,
                                                    np.pi - adiff)
                                        if adiff > np.radians(
                                                MAJOR_EXTEND_ANGLE):
                                            continue
                                        # Check PCA alignment
                                        # Skip for low-elong comps
                                        # (junctions) — PCA direction
                                        # is unreliable
                                        if tr_elongs[ci] >= MAJOR_MIN_ELONG:
                                            pca_diff = abs(
                                                ((tr_dirs[ci] -
                                                  major_dirs_arr[ep_mi])
                                                 + np.pi)
                                                % (2*np.pi) - np.pi)
                                            pca_diff = min(pca_diff,
                                                           np.pi - pca_diff)
                                            if pca_diff > np.radians(
                                                    MAJOR_EXTEND_ANGLE):
                                                continue
                                        sc = (1.0 / (d_t + 1) *
                                              (1.0 - adiff / np.pi))
                                        if sc > best_sc:
                                            best_sc = sc
                                            best_ci = ci
                                    if best_ci is None:
                                        break
                                    tr_used[best_ci] = True
                                    tcx, tcy = tr_arr[best_ci]
                                    # Add pixels as extension
                                    ext_ys, ext_xs = (
                                        major_teeth_rejected
                                        [best_ci][3])
                                    # Store as new major comp
                                    new_mi = len(major_centroids)
                                    major_centroids.append(
                                        (tcx, tcy))
                                    major_directions.append(
                                        tr_dirs[best_ci])
                                    major_comp_pixels[new_mi] = (
                                        ext_ys, ext_xs)
                                    if ep_side == 0:
                                        vchain.insert(0, new_mi)
                                    else:
                                        vchain.append(new_mi)
                                    # Update for next step
                                    dx_t = tcx - cur_x
                                    dy_t = tcy - cur_y
                                    a_t = np.arctan2(dy_t, dx_t)
                                    alpha = 0.3
                                    adiff_s = (
                                        ((a_t - cur_dir) + np.pi)
                                        % (2*np.pi) - np.pi)
                                    cur_dir = cur_dir + alpha * adiff_s
                                    cur_x, cur_y = tcx, tcy
                                    # Search from new position
                                    cands = tr_tree.query_ball_point(
                                        [cur_x, cur_y], MAJOR_GAP)

                        # Update centroids array for painting
                        major_centroids_arr = np.array(
                            major_centroids)
                        major_dirs_arr = np.array(
                            major_directions)

                    # --- Step 5d: Merge validated major chains ---
                    # Connect chains whose endpoints are close and
                    # direction-consistent. Uses wider gap than chain
                    # building to bridge chains that are parts of
                    # the same trail.
                    MAJOR_MERGE_GAP = 180  # px, wider than MAJOR_GAP
                    MAJOR_MERGE_ANGLE = 50  # degrees
                    if len(validated_major) >= 2:
                        merged = True
                        while merged:
                            merged = False
                            for i in range(len(validated_major)):
                                if merged:
                                    break
                                ch_a = validated_major[i]
                                if not ch_a:
                                    continue
                                for j in range(i + 1,
                                               len(validated_major)):
                                    if merged:
                                        break
                                    ch_b = validated_major[j]
                                    if not ch_b:
                                        continue
                                    # Check all 4 endpoint pairs
                                    best_dist = MAJOR_MERGE_GAP + 1
                                    best_pair = None
                                    for ea, eb in [
                                        (0, 0), (0, -1),
                                        (-1, 0), (-1, -1)
                                    ]:
                                        ax, ay = major_centroids[
                                            ch_a[ea]]
                                        bx, by = major_centroids[
                                            ch_b[eb]]
                                        d = np.sqrt((ax - bx)**2 +
                                                    (ay - by)**2)
                                        if d >= best_dist:
                                            continue
                                        # Direction consistency:
                                        # bearing between endpoints
                                        bearing = np.arctan2(
                                            by - ay, bx - ax)
                                        # Chain A direction at ep
                                        if len(ch_a) >= 2:
                                            if ea == 0:
                                                na = major_centroids[
                                                    ch_a[1]]
                                                da = np.arctan2(
                                                    ay - na[1],
                                                    ax - na[0])
                                            else:
                                                na = major_centroids[
                                                    ch_a[-2]]
                                                da = np.arctan2(
                                                    ay - na[1],
                                                    ax - na[0])
                                        else:
                                            da = bearing
                                        # Check bearing vs chain A dir
                                        adiff_a = abs(
                                            ((bearing - da) + np.pi)
                                            % (2*np.pi) - np.pi)
                                        adiff_a = min(adiff_a,
                                                      np.pi - adiff_a)
                                        if adiff_a > np.radians(
                                                MAJOR_MERGE_ANGLE):
                                            continue
                                        # Chain B direction at ep
                                        if len(ch_b) >= 2:
                                            if eb == 0:
                                                nb = major_centroids[
                                                    ch_b[1]]
                                                db = np.arctan2(
                                                    by - nb[1],
                                                    bx - nb[0])
                                            else:
                                                nb = major_centroids[
                                                    ch_b[-2]]
                                                db = np.arctan2(
                                                    by - nb[1],
                                                    bx - nb[0])
                                        else:
                                            db = bearing
                                        # bearing from B to A
                                        bear_rev = np.arctan2(
                                            ay - by, ax - bx)
                                        adiff_b = abs(
                                            ((bear_rev - db) + np.pi)
                                            % (2*np.pi) - np.pi)
                                        adiff_b = min(adiff_b,
                                                      np.pi - adiff_b)
                                        if adiff_b > np.radians(
                                                MAJOR_MERGE_ANGLE):
                                            continue
                                        best_dist = d
                                        best_pair = (ea, eb)
                                    if best_pair is not None:
                                        ea, eb = best_pair
                                        # Merge: orient chains so
                                        # connecting ends are adjacent
                                        if ea == 0:
                                            ch_a.reverse()
                                        if eb == -1:
                                            ch_b.reverse()
                                        # ch_a[-1] <-> ch_b[0]
                                        ch_a.extend(ch_b)
                                        validated_major[j] = []
                                        merged = True
                        # Remove empty chains
                        validated_major = [
                            c for c in validated_major if c]
                    # --- Step 5e: Paint validated major chains ---
                    for mchain in validated_major:
                        mc_centroids = np.array([
                            major_centroids[mi] for mi in mchain
                        ])
                        # Mark pixels
                        for ci_m in mchain:
                            if ci_m in major_comp_pixels:
                                ays, axs = major_comp_pixels[ci_m]
                                result[ays, axs] = type_idx["trail"]
                                major_path_pixels += len(ays)
                        # Also fill gaps between dashes
                        for k in range(len(mchain) - 1):
                            cx0, cy0 = mc_centroids[k]
                            cx1, cy1 = mc_centroids[k + 1]
                            dist_f = np.sqrt(
                                (cx1-cx0)**2 + (cy1-cy0)**2
                            )
                            n_steps_f = max(int(dist_f), 1)
                            for step_f in range(1, n_steps_f):
                                tf = step_f / n_steps_f
                                px_f = int(round(
                                    cx0 + tf * (cx1 - cx0)
                                ))
                                py_f = int(round(
                                    cy0 + tf * (cy1 - cy0)
                                ))
                                if 0 <= py_f < h and 0 <= px_f < w:
                                    if result[py_f, px_f] in light_terrain:
                                        result[py_f, px_f] = (
                                            type_idx["trail"]
                                        )
                                        major_path_pixels += 1
                        major_chain_count += 1

                trail_pixel_count += major_path_pixels
                stats["trail_pixels"] = trail_pixel_count
                stats["major_path_chains"] = major_chain_count
                stats["major_path_pixels"] = major_path_pixels

                print(f"  Trail detection: {n_candidates:,} dash candidates, "
                      f"{total_chains_built} chains found, "
                      f"{len(validated_chains)} validated, "
                      f"{trail_pixel_count:,} trail pixels "
                      f"(+{major_chain_count} major path chains, "
                      f"{major_path_pixels:,} px) "
                      f"({time.time()-t_trail:.2f}s)")
    else:
        stats["trail_pixels"] = 0
        stats["trail_chains"] = 0

    # --- Meridian line detection ---
    # Magnetic north lines are thin (~3px), near-vertical, regularly spaced
    # lines that span most of the map height. They can be blue or black
    # depending on the map. Detection strategy:
    # 1. Find blue-ish pixels (H 170-230°, S > 10%)
    # 2. Sum per column to find columns with high blue density
    # 3. Group adjacent columns — keep only NARROW groups (<=5px wide)
    #    to exclude water bodies which are also blue but wider
    # 4. Check for regular spacing to confirm meridian pattern
    # 5. Mark all pixels in confirmed meridian columns as meridian
    if img_array is not None:
        r = img_array[:, :, 0].astype(float)
        g = img_array[:, :, 1].astype(float)
        b_ch = img_array[:, :, 2].astype(float)
        maxc = np.maximum(np.maximum(r, g), b_ch)
        minc = np.minimum(np.minimum(r, g), b_ch)
        delta = maxc - minc
        m_val = maxc / 2.55
        m_sat = np.zeros_like(m_val)
        nz = maxc > 0
        m_sat[nz] = (delta[nz] / maxc[nz]) * 100
        m_hue = np.zeros_like(m_val)
        md = delta > 0
        mr = md & (maxc == r)
        m_hue[mr] = (60 * ((g[mr] - b_ch[mr]) / delta[mr])) % 360
        mg = md & (maxc == g) & ~mr
        m_hue[mg] = (60 * ((b_ch[mg] - r[mg]) / delta[mg]) + 120) % 360
        mb = md & (maxc == b_ch) & ~mr & ~mg
        m_hue[mb] = (60 * ((r[mb] - g[mb]) / delta[mb]) + 240) % 360

        # Blue-ish pixels: potential meridian line pixels
        blue_mask = (m_hue >= 170) & (m_hue <= 230) & (m_sat > 10)

        # Sum blue pixels per column
        col_blue = np.sum(blue_mask, axis=0)

        # Find columns with > 15% blue coverage
        min_coverage = h * 0.15
        candidate_cols = np.where(col_blue > min_coverage)[0]

        if len(candidate_cols) >= 3:
            # Group contiguous columns (within 3px gap)
            all_groups = []
            start = candidate_cols[0]
            for ci in range(1, len(candidate_cols)):
                if candidate_cols[ci] > candidate_cols[ci - 1] + 3:
                    all_groups.append((start, candidate_cols[ci - 1]))
                    start = candidate_cols[ci]
            all_groups.append((start, candidate_cols[-1]))

            # Filter: keep only narrow groups (<=5px wide).
            # Meridian lines are ~3px wide. Water bodies are much wider.
            narrow_groups = [(gs, ge) for gs, ge in all_groups if ge - gs <= 5]

            # Find center of each narrow group
            centers = []
            for gs, ge in narrow_groups:
                cols = np.arange(gs, ge + 1)
                weights = col_blue[gs:ge + 1].astype(float)
                if weights.sum() > 0:
                    center = float(np.average(cols, weights=weights))
                    centers.append(center)

            # Check for regular spacing: find groups that fit a regular grid.
            # Strategy: use the dominant spacing to build a grid, then keep
            # only groups whose centers fall on a grid line (within tolerance).
            # This handles maps where narrow blue features (water edges etc.)
            # create extra groups that break simple % regularity checks.
            meridian_groups = []
            if len(centers) >= 3:
                spacings = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
                if len(spacings) >= 2:
                    # Find dominant spacing: median of spacings that are
                    # plausible (> 50px — true meridians are widely spaced)
                    plausible = [s for s in spacings if s > 50]
                    if len(plausible) >= 2:
                        median_spacing = float(np.median(plausible))
                        # Check each center against a grid anchored at centers[0]
                        tolerance = median_spacing * 0.05  # 5% tolerance
                        grid_centers = []
                        grid_groups = []
                        for ci_idx, c in enumerate(centers):
                            # Distance from first center
                            d = c - centers[0]
                            # How close is d to a multiple of median_spacing?
                            nearest_n = round(d / median_spacing)
                            residual = abs(d - nearest_n * median_spacing)
                            if residual < tolerance:
                                grid_centers.append(c)
                                grid_groups.append(narrow_groups[ci_idx])
                        if len(grid_centers) >= 5:
                            # Confirmed meridian pattern
                            meridian_groups = grid_groups
                            stats["meridian_lines"] = len(grid_groups)
                            stats["meridian_spacing_px"] = round(median_spacing, 1)

            if meridian_groups:
                # Mark pixels in meridian columns as meridian.
                # Blue pixels in meridian columns → always meridian.
                # Black pixels → only if not part of a wider horizontal
                # black feature (buildings, symbols that overlap the column).
                meridian_mask = np.zeros((h, w), dtype=bool)
                black_mask_full = (result == type_idx["black_symbol"])
                margin = 3  # px beyond meridian band to check

                for gs, ge in meridian_groups:
                    c_start = max(0, gs - 1)
                    c_end = min(w, ge + 2)

                    # Blue pixels → always meridian
                    meridian_mask[:, c_start:c_end] |= blue_mask[:, c_start:c_end]

                    # Black pixels: check horizontal extent
                    # A meridian-black pixel should NOT have black extending
                    # on both sides beyond the meridian band
                    left_check = max(0, c_start - margin)
                    right_check = min(w, c_end + margin)
                    has_left_black = np.any(black_mask_full[:, left_check:c_start], axis=1) if c_start > left_check else np.zeros(h, dtype=bool)
                    has_right_black = np.any(black_mask_full[:, c_end:right_check], axis=1) if right_check > c_end else np.zeros(h, dtype=bool)
                    both_sides = has_left_black & has_right_black

                    # Black pixels in meridian band that don't extend on both sides
                    band_black = black_mask_full[:, c_start:c_end].copy()
                    # Zero out rows where black extends on both sides
                    band_black[both_sides, :] = False
                    meridian_mask[:, c_start:c_end] |= band_black

                # Override whatever was there before
                n_meridian = int(np.sum(meridian_mask))
                result[meridian_mask] = type_idx["meridian"]

                # Also reclassify water pixels adjacent to meridian columns.
                # The meridian lines can be slightly wider than the detected
                # column band (especially at the top/bottom tips), leaving
                # blue pixels that match the water rule but are really part
                # of the meridian line. Fix: any water pixel within 2px
                # horizontally of a confirmed meridian pixel → meridian.
                horiz_kernel = np.ones((1, 5), dtype=bool)  # 2px each side
                merid_dilated = ndimage.binary_dilation(meridian_mask, horiz_kernel)
                water_near_merid = merid_dilated & (result == type_idx["water"])
                if np.any(water_near_merid):
                    result[water_near_merid] = type_idx["meridian"]
                    n_extra = int(np.sum(water_near_merid))
                    n_meridian += n_extra

                stats["meridian_pixels"] = n_meridian
                print(f"  Meridian lines: {len(meridian_groups)} lines, "
                      f"spacing={stats['meridian_spacing_px']}px, "
                      f"{n_meridian:,} pixels ({n_meridian/result.size*100:.2f}%)")

    elapsed = time.time() - t0
    print(f"  Linear feature extraction: {elapsed:.2f}s")

    return result, stats


def compute_statistics(result, type_names):
    """Compute area statistics for each terrain type."""
    total = result.size
    stats = {}
    for i, name in enumerate(type_names):
        count = int(np.sum(result == i))
        pct = count / total * 100
        if count > 0:
            stats[name] = {"pixels": count, "percent": round(pct, 2)}
    return stats


def render_classified_image(result, type_names):
    """Render the classification result as a color-coded RGB image."""
    h, w = result.shape
    output = np.zeros((h, w, 3), dtype=np.uint8)

    for i, name in enumerate(type_names):
        color = TERRAIN_TYPES[name]["color"]
        mask = (result == i)
        output[mask] = color

    return output


def generate_comparison(img_array, classified_img, result, type_names, name, output_dir):
    """Generate comprehensive comparison images for visual inspection.

    Creates:
    1. Full overview: original and classified side by side (scaled to fit)
    2. Zoomed crops at locations with diverse terrain
    3. Per-terrain-type highlight images showing where each type was found
    4. A legend strip
    """
    from PIL import ImageDraw, ImageFont

    h, w = img_array.shape[:2]
    type_idx = {n: i for i, n in enumerate(type_names)}

    # --- 1. Full overview comparison ---
    # Scale both images to max 2000px wide for manageable file size
    max_overview_w = 2000
    scale = min(max_overview_w / w, 1.0)
    ow = int(w * scale)
    oh = int(h * scale)

    orig_pil = Image.fromarray(img_array).resize((ow, oh), Image.LANCZOS)
    class_pil = Image.fromarray(classified_img).resize((ow, oh), Image.LANCZOS)

    # Create legend strip
    legend_h = 30
    active_types = [(n, TERRAIN_TYPES[n]) for n in type_names
                    if n in type_idx and int(np.sum(result == type_idx[n])) > 0]

    # Calculate legend layout
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
    except (OSError, IOError):
        font = ImageFont.load_default()

    # Build legend
    legend_entries = []
    for tname, tinfo in active_types:
        count = int(np.sum(result == type_idx[tname]))
        pct = count / result.size * 100
        if pct >= 0.01:
            legend_entries.append((tname, tinfo["color"], f"{pct:.1f}%"))

    swatch_size = 14
    entry_width = 120
    entries_per_row = max(ow * 2 // entry_width, 1)
    legend_rows = (len(legend_entries) + entries_per_row - 1) // entries_per_row
    legend_h = legend_rows * 22 + 10

    # Create the comparison image
    gap = 4
    comp_w = ow * 2 + gap
    comp_h = oh + legend_h + 30  # 30px for title
    comparison = Image.new("RGB", (comp_w, comp_h), (240, 240, 240))

    # Title
    draw = ImageDraw.Draw(comparison)
    draw.text((10, 5), f"Map Classification: {name}", fill=(0, 0, 0), font=font)
    draw.text((ow + gap + 10, 5), "Classified", fill=(0, 0, 0), font=font)
    draw.text((10, 5), "Original", fill=(0, 0, 0), font=font)

    # Paste images
    comparison.paste(orig_pil, (0, 25))
    comparison.paste(class_pil, (ow + gap, 25))

    # Draw legend
    legend_y = oh + 30
    for i, (tname, color, pct_str) in enumerate(legend_entries):
        row = i // entries_per_row
        col = i % entries_per_row
        x = col * entry_width + 10
        y = legend_y + row * 22

        # Color swatch
        draw.rectangle([x, y, x + swatch_size, y + swatch_size], fill=color, outline=(0, 0, 0))
        # Label
        label = f"{tname} ({pct_str})"
        draw.text((x + swatch_size + 4, y), label, fill=(0, 0, 0), font=font)

    out_overview = os.path.join(output_dir, f"comparison_{name}.png")
    comparison.save(out_overview)
    print(f"  Overview comparison saved: {out_overview}")

    # --- 2. Zoomed crop comparisons ---
    # Find interesting crop locations based on terrain diversity
    crop_size = 300  # pixels in original image
    crops = _find_interesting_crops(result, type_names, type_idx, w, h, crop_size)

    if crops:
        # Create a crop comparison sheet
        n_crops = min(len(crops), 6)
        crop_cols = min(n_crops, 3)
        crop_rows = (n_crops + crop_cols - 1) // crop_cols

        sheet_w = crop_cols * (crop_size * 2 + gap + 10) + 10
        sheet_h = crop_rows * (crop_size + 40) + 30
        crop_sheet = Image.new("RGB", (sheet_w, sheet_h), (240, 240, 240))
        draw_crops = ImageDraw.Draw(crop_sheet)
        draw_crops.text((10, 5), f"Zoomed Crops: {name}", fill=(0, 0, 0), font=font)

        for ci, (cx, cy, label) in enumerate(crops[:n_crops]):
            row = ci // crop_cols
            col = ci % crop_cols

            # Extract crop from original and classified
            y1 = max(0, cy - crop_size // 2)
            y2 = min(h, y1 + crop_size)
            x1 = max(0, cx - crop_size // 2)
            x2 = min(w, x1 + crop_size)

            orig_crop = img_array[y1:y2, x1:x2]
            class_crop = classified_img[y1:y2, x1:x2]

            # Position on sheet
            sx = col * (crop_size * 2 + gap + 10) + 10
            sy = row * (crop_size + 40) + 30

            # Paste
            crop_sheet.paste(Image.fromarray(orig_crop), (sx, sy))
            crop_sheet.paste(Image.fromarray(class_crop), (sx + crop_size + gap, sy))

            # Label
            draw_crops.text((sx, sy + crop_size + 2), label, fill=(0, 0, 0), font=font)
            draw_crops.text(
                (sx, sy - 15),
                f"({x1},{y1})-({x2},{y2})",
                fill=(100, 100, 100), font=font
            )

        out_crops = os.path.join(output_dir, f"comparison_crops_{name}.png")
        crop_sheet.save(out_crops)
        print(f"  Zoomed crop comparison saved: {out_crops}")

    # --- 3. Per-terrain layer images ---
    # Generate one PNG per terrain type for easy visual inspection.
    # Each shows a light gray ghost of the original map with the classified
    # pixels painted in the terrain color at full saturation.  This makes it
    # trivially obvious which pixels belong to each layer.
    layer_types = [
        "open", "open_rough", "light_green", "medium_green", "dark_green",
        "water", "marsh", "road", "trail", "contour", "black_symbol",
        "purple", "gray", "unclassified",
    ]
    layers_to_show = [t for t in layer_types
                      if t in type_idx and int(np.sum(result == type_idx[t])) > 0]

    if layers_to_show:
        # Create a very light ghost of the original for spatial reference
        ghost = (img_array * 0.15 + 220).clip(0, 255).astype(np.uint8)

        layer_dir = os.path.join(output_dir, f"layers_{name}")
        os.makedirs(layer_dir, exist_ok=True)

        for tname in layers_to_show:
            mask = (result == type_idx[tname])
            count = int(np.sum(mask))
            pct = count / result.size * 100

            # Start with the ghost background
            layer_img = ghost.copy()

            # Paint classified pixels in the terrain color
            color = np.array(TERRAIN_TYPES[tname]["color"], dtype=np.uint8)
            layer_img[mask] = color

            # Resize for manageable file size
            layer_pil = Image.fromarray(layer_img).resize((ow, oh), Image.LANCZOS)

            # Add label
            labeled = Image.new("RGB", (ow, oh + 25), (240, 240, 240))
            labeled.paste(layer_pil, (0, 25))
            draw_layer = ImageDraw.Draw(labeled)
            draw_layer.text(
                (10, 5),
                f"{tname} — {pct:.2f}% ({count:,} px)",
                fill=TERRAIN_TYPES[tname]["color"], font=font
            )

            out_layer = os.path.join(layer_dir, f"{tname}.png")
            labeled.save(out_layer)

        print(f"  Per-terrain layers saved: {layer_dir}/ ({len(layers_to_show)} files)")

    # --- 3b. Combined highlight grid (overview of all terrain types) ---
    if layers_to_show:
        n_hl = len(layers_to_show)
        hl_cols = min(n_hl, 4)
        hl_rows = (n_hl + hl_cols - 1) // hl_cols

        hl_w = ow // 2  # half overview width per panel
        hl_h = oh // 2
        ghost_small = Image.fromarray(ghost).resize((hl_w, hl_h), Image.LANCZOS)

        sheet_w = hl_cols * (hl_w + 10) + 10
        sheet_h = hl_rows * (hl_h + 30) + 30
        hl_sheet = Image.new("RGB", (sheet_w, sheet_h), (240, 240, 240))
        draw_hl = ImageDraw.Draw(hl_sheet)
        draw_hl.text((10, 5), f"Terrain Highlights: {name}", fill=(0, 0, 0), font=font)

        for hi, tname in enumerate(layers_to_show):
            row = hi // hl_cols
            col = hi % hl_cols

            mask = (result == type_idx[tname])
            layer_img = ghost.copy()
            color = np.array(TERRAIN_TYPES[tname]["color"], dtype=np.uint8)
            layer_img[mask] = color

            hl_pil = Image.fromarray(layer_img).resize((hl_w, hl_h), Image.LANCZOS)

            sx = col * (hl_w + 10) + 10
            sy = row * (hl_h + 30) + 30

            hl_sheet.paste(hl_pil, (sx, sy))

            count = int(np.sum(mask))
            pct = count / result.size * 100
            draw_hl.text(
                (sx, sy - 15),
                f"{tname} ({pct:.2f}%)",
                fill=TERRAIN_TYPES[tname]["color"], font=font
            )

        out_hl = os.path.join(output_dir, f"comparison_highlights_{name}.png")
        hl_sheet.save(out_hl)
        print(f"  Terrain highlights saved: {out_hl}")


def _find_interesting_crops(result, type_names, type_idx, w, h, crop_size):
    """Find crop locations that showcase different terrain types."""
    crops = []
    step = crop_size

    # Strategy: find locations with the most terrain diversity
    best_diversity = []

    for y in range(0, h - crop_size, step):
        for x in range(0, w - crop_size, step):
            crop = result[y:y + crop_size, x:x + crop_size]
            # Count unique terrain types (excluding white_forest and unclassified)
            unique_types = set()
            for idx in np.unique(crop):
                name = type_names[idx]
                if name not in ("white_forest", "unclassified"):
                    unique_types.add(name)

            if len(unique_types) >= 2:
                # Score by diversity and presence of interesting features
                score = len(unique_types)
                # Bonus for trail, road, marsh presence
                for bonus_type in ["trail", "road", "marsh", "water"]:
                    if bonus_type in unique_types:
                        score += 2
                best_diversity.append((score, x + crop_size // 2, y + crop_size // 2, unique_types))

    # Sort by diversity score, take top N
    best_diversity.sort(reverse=True)

    # Deduplicate nearby locations
    seen = []
    for score, cx, cy, types in best_diversity:
        too_close = False
        for sx, sy in seen:
            if abs(cx - sx) < crop_size and abs(cy - sy) < crop_size:
                too_close = True
                break
        if not too_close:
            label = ", ".join(sorted(types)[:4])
            crops.append((cx, cy, f"Types: {label}"))
            seen.append((cx, cy))
            if len(crops) >= 9:
                break

    # Also try to find a crop for each key terrain type
    for target_type in ["trail", "road", "marsh", "open", "dark_green"]:
        if target_type not in type_idx:
            continue
        mask = (result == type_idx[target_type])
        count = np.sum(mask)
        if count < 100:
            continue

        # Find the densest region of this terrain type
        # Subsample to speed up
        sub = 4
        mask_sub = mask[::sub, ::sub]
        if mask_sub.sum() == 0:
            continue

        from scipy import ndimage
        kernel = np.ones((crop_size // (sub * 2), crop_size // (sub * 2)))
        density = ndimage.convolve(mask_sub.astype(float), kernel, mode='constant')
        peak = np.unravel_index(np.argmax(density), density.shape)
        cy, cx = peak[0] * sub, peak[1] * sub

        # Check not too close to existing
        too_close = False
        for sx, sy in seen:
            if abs(cx - sx) < crop_size // 2 and abs(cy - sy) < crop_size // 2:
                too_close = True
                break

        if not too_close:
            crops.append((cx, cy, f"Best {target_type}"))
            seen.append((cx, cy))

    return crops


def main():
    parser = argparse.ArgumentParser(
        description="Classify orienteering map features"
    )
    parser.add_argument("map_image", help="Path to map composite PNG")
    parser.add_argument("--name", help="Short name for output files (default: derived from filename)")
    parser.add_argument("--output-dir", default="data", help="Output directory")
    args = parser.parse_args()

    if not os.path.exists(args.map_image):
        print(f"Error: {args.map_image} not found")
        sys.exit(1)

    # Derive output name
    name = args.name
    if not name:
        base = os.path.basename(args.map_image)
        name = base.replace("map_composite_", "").replace(".png", "")

    print(f"Classifying map: {args.map_image}")

    # Load image
    img = Image.open(args.map_image).convert("RGB")
    img_array = np.array(img)
    h, w = img_array.shape[:2]
    print(f"  Image size: {w}x{h} ({w*h:,} pixels)")

    # Phase 1: Per-pixel classification
    result, type_names = classify_pixels(img_array)

    # Phase 2: Linear feature extraction
    result, feature_stats = extract_linear_features(result, type_names, img_array)

    # Phase 3: Statistics
    area_stats = compute_statistics(result, type_names)
    print("\n  Terrain classification:")
    for name_key in type_names:
        if name_key in area_stats:
            s = area_stats[name_key]
            desc = TERRAIN_TYPES[name_key]["desc"]
            print(f"    {name_key:20s} {s['percent']:6.2f}%  ({s['pixels']:>10,} px)  {desc}")

    # Phase 4: Render output
    classified_img = render_classified_image(result, type_names)

    # Save outputs
    out_png = os.path.join(args.output_dir, f"classified_{name}.png")
    out_json = os.path.join(args.output_dir, f"classified_{name}.json")

    Image.fromarray(classified_img).save(out_png)
    print(f"\n  Classified image saved: {out_png}")

    # Phase 5: Generate comparison images for visual inspection
    print("\n  Generating comparison images...")
    generate_comparison(img_array, classified_img, result, type_names,
                        name, args.output_dir)

    summary = {
        "source": args.map_image,
        "dimensions": {"width": w, "height": h},
        "area_stats": area_stats,
        "feature_stats": feature_stats,
        "terrain_types": {k: v["desc"] for k, v in TERRAIN_TYPES.items()},
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Classification summary saved: {out_json}")


if __name__ == "__main__":
    main()
