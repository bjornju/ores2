#!/usr/bin/env python3
"""
Interactive map inspection tool for orienteering terrain classification.

Serves a local web page where you can:
  - View the original map with adjustable opacity
  - Toggle individual terrain layers on/off with adjustable opacity
  - Toggle U-Net prediction overlay layers (when --unet is provided)
  - Click pixels to see coordinates, RGB, HSV, and both HSV + U-Net classification
  - Mark classification corrections for both HSV and U-Net predictions
  - Mark U-Net false positives and misclassifications
  - Pan and zoom the map

Usage:
    python3 inspect_map.py data/map_composite_52779.png --name arsta
    python3 inspect_map.py data/map_composite_52779.png --name arsta --unet data/unet_pred_arsta.npy
    python3 inspect_map.py data/map_composite_52779.png --name arsta --port 8080

Then open http://localhost:8765 in your browser.
"""

import argparse
import http.server
import io
import json
import os
import sys
import threading
import time
import webbrowser

import numpy as np
from PIL import Image
from scipy import ndimage

# Import the classifier
from classify_map import TERRAIN_TYPES, classify_pixels, extract_linear_features

# Layers that get dilated + outlined for visibility (thin linear features)
DILATE_LAYERS = {"trail": {"radius": 2, "outline": True}}

# U-Net class names and colors (must match train_unet.py)
UNET_CLASSES = [
    "forest",       # 0
    "open",         # 1
    "light_green",  # 2
    "dark_green",   # 3
    "water",        # 4
    "marsh",        # 5
    "other",        # 6
]

UNET_COLORS = [
    (255, 255, 255),  # forest - white
    (255, 220, 50),   # open - yellow
    (180, 220, 160),  # light_green
    (40, 120, 40),    # dark_green
    (0, 160, 220),    # water - blue
    (0, 200, 255),    # marsh - cyan
    (160, 160, 160),  # other - gray
]

# U-Net layers that get dilated for visibility (none in area-only mode)
UNET_DILATE_LAYERS = {}


def generate_transparent_layers(img_array, result, type_names):
    """Generate transparent PNG layers for each terrain type.

    Unlike the ghost-background layers in classify_map.py, these have
    a fully transparent background with only the classified pixels painted
    in the terrain color. This allows proper layer compositing in the browser.

    Thin linear features (trail) are dilated and given a dark outline
    so they remain visible when overlaid on the map.
    """
    type_idx = {name: i for i, name in enumerate(type_names)}
    h, w = result.shape
    layers = {}

    for name in type_names:
        idx = type_idx[name]
        mask = (result == idx)
        count = int(np.sum(mask))
        if count == 0:
            continue

        # RGBA: colored pixels on transparent background
        layer = np.zeros((h, w, 4), dtype=np.uint8)
        color = TERRAIN_TYPES[name]["color"]

        if name in DILATE_LAYERS:
            cfg = DILATE_LAYERS[name]
            radius = cfg["radius"]

            # Dilate the mask to make thin features fat
            struct = ndimage.generate_binary_structure(2, 1)  # cross/diamond
            dilated = ndimage.binary_dilation(mask, struct, iterations=radius)

            if cfg.get("outline"):
                # Outline = dilated one more step, minus the dilated core
                outline = ndimage.binary_dilation(dilated, struct, iterations=1) & ~dilated
                # Dark outline (black, semi-transparent)
                layer[outline, 0] = 0
                layer[outline, 1] = 0
                layer[outline, 2] = 0
                layer[outline, 3] = 180

            # Core (dilated trail) in terrain color
            layer[dilated, 0] = color[0]
            layer[dilated, 1] = color[1]
            layer[dilated, 2] = color[2]
            layer[dilated, 3] = 255
        else:
            layer[mask, 0] = color[0]
            layer[mask, 1] = color[1]
            layer[mask, 2] = color[2]
            layer[mask, 3] = 255  # fully opaque where classified

        layers[name] = {
            "image": layer,
            "pixels": count,
            "percent": round(count / result.size * 100, 2),
        }

    return layers


def generate_unet_layers(unet_pred):
    """Generate transparent PNG layers for each U-Net class.

    Similar to generate_transparent_layers but uses U-Net prediction
    array and UNET_COLORS for display.
    """
    h, w = unet_pred.shape
    layers = {}

    for ci, name in enumerate(UNET_CLASSES):
        mask = (unet_pred == ci)
        count = int(np.sum(mask))
        if count == 0:
            continue

        layer = np.zeros((h, w, 4), dtype=np.uint8)
        color = UNET_COLORS[ci]

        if name in UNET_DILATE_LAYERS:
            cfg = UNET_DILATE_LAYERS[name]
            radius = cfg["radius"]
            struct = ndimage.generate_binary_structure(2, 1)
            dilated = ndimage.binary_dilation(mask, struct, iterations=radius)

            if cfg.get("outline"):
                outline = (ndimage.binary_dilation(dilated, struct,
                           iterations=1) & ~dilated)
                layer[outline, 0] = 0
                layer[outline, 1] = 0
                layer[outline, 2] = 0
                layer[outline, 3] = 180

            layer[dilated, 0] = color[0]
            layer[dilated, 1] = color[1]
            layer[dilated, 2] = color[2]
            layer[dilated, 3] = 255
        else:
            layer[mask, 0] = color[0]
            layer[mask, 1] = color[1]
            layer[mask, 2] = color[2]
            layer[mask, 3] = 255

        layers[name] = {
            "image": layer,
            "pixels": count,
            "percent": round(count / (h * w) * 100, 2),
            "color": list(color),
        }

    return layers


def build_pixel_data(img_array, result, type_names):
    """Pre-compute per-pixel data for hover/click inspection.

    Returns HSV arrays for client-side lookup.
    """
    r = img_array[:, :, 0].astype(float)
    g = img_array[:, :, 1].astype(float)
    b = img_array[:, :, 2].astype(float)
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc

    val = maxc / 2.55
    sat = np.zeros_like(val)
    mask_nz = maxc > 0
    sat[mask_nz] = (delta[mask_nz] / maxc[mask_nz]) * 100

    hue = np.zeros_like(val)
    mask_delta = delta > 0
    mask_r = mask_delta & (maxc == r)
    hue[mask_r] = (60 * ((g[mask_r] - b[mask_r]) / delta[mask_r])) % 360
    mask_g = mask_delta & (maxc == g) & ~mask_r
    hue[mask_g] = (60 * ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 120) % 360
    mask_b = mask_delta & (maxc == b) & ~mask_r & ~mask_g
    hue[mask_b] = (60 * ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 240) % 360

    return hue, sat, val


class InspectHandler(http.server.BaseHTTPRequestHandler):
    """HTTP handler for the inspection tool."""

    # Shared state set by main()
    img_array = None
    result = None
    type_names = None
    layers = None
    hue = None
    sat = None
    val = None
    corrections_file = None
    corrections = {}
    trails_file = None
    trails = []
    roads_file = None
    roads = []
    forbidden_file = None
    forbidden_areas = []
    map_name = ""
    # U-Net state
    unet_pred = None        # numpy array of U-Net predictions (h, w) uint8
    unet_layers = None      # dict of U-Net layers (name -> {image, pixels, ...})
    unet_corrections_file = None
    unet_corrections = {}   # U-Net-specific corrections

    def log_message(self, format, *args):
        """Suppress default request logging."""
        pass

    def do_GET(self):
        # Strip query string for routing
        path = self.path.split("?")[0]
        if path == "/":
            self._serve_html()
        elif path == "/api/info":
            self._serve_info()
        elif path.startswith("/api/pixel/"):
            self._serve_pixel_info()
        elif path == "/api/original.png":
            self._serve_original()
        elif path.startswith("/api/layer/"):
            self._serve_layer()
        elif path.startswith("/api/unet_layer/"):
            self._serve_unet_layer()
        elif path == "/api/corrections":
            self._serve_corrections()
        elif path == "/api/unet_corrections":
            self._serve_unet_corrections()
        elif path == "/api/trails":
            self._serve_trails()
        elif path == "/api/roads":
            self._serve_roads()
        elif path == "/api/forbidden_areas":
            self._serve_forbidden_areas()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/correct":
            self._handle_correction()
        elif self.path == "/api/delete_correction":
            self._handle_delete_correction()
        elif self.path == "/api/unet_correct":
            self._handle_unet_correction()
        elif self.path == "/api/delete_unet_correction":
            self._handle_delete_unet_correction()
        elif self.path == "/api/trail":
            self._handle_save_trail()
        elif self.path == "/api/road":
            self._handle_save_road()
        elif self.path == "/api/forbidden_area":
            self._handle_save_forbidden_area()
        else:
            self.send_error(404)

    def _send_json(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def _send_png(self, img_array, is_rgba=False):
        img = Image.fromarray(img_array)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=False)
        body = buf.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", len(body))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def _serve_html(self):
        html = INSPECTOR_HTML
        body = html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", len(body))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def _serve_info(self):
        h, w = self.result.shape
        layer_info = {}
        for name, info in self.layers.items():
            layer_info[name] = {
                "pixels": info["pixels"],
                "percent": info["percent"],
                "color": list(TERRAIN_TYPES[name]["color"]),
                "desc": TERRAIN_TYPES[name]["desc"],
            }
        # U-Net layer info
        unet_layer_info = {}
        has_unet = self.unet_pred is not None and self.unet_layers is not None
        if has_unet:
            for name, info in self.unet_layers.items():
                unet_layer_info[name] = {
                    "pixels": info["pixels"],
                    "percent": info["percent"],
                    "color": info["color"],
                }
        self._send_json({
            "name": self.map_name,
            "width": w,
            "height": h,
            "layers": layer_info,
            "type_names": self.type_names,
            "corrections_count": len(self.corrections),
            "has_unet": has_unet,
            "unet_layers": unet_layer_info,
            "unet_classes": UNET_CLASSES,
            "unet_corrections_count": len(self.unet_corrections),
        })

    def _serve_pixel_info(self):
        parts = self.path.split("/")
        try:
            x, y = int(parts[3]), int(parts[4])
        except (IndexError, ValueError):
            self.send_error(400)
            return

        h, w = self.result.shape
        if x < 0 or x >= w or y < 0 or y >= h:
            self.send_error(400)
            return

        rgb = self.img_array[y, x].tolist()
        classification = self.type_names[self.result[y, x]]
        hsv = [
            round(float(self.hue[y, x]), 1),
            round(float(self.sat[y, x]), 1),
            round(float(self.val[y, x]), 1),
        ]

        key = f"{x},{y}"
        correction = self.corrections.get(key)

        data = {
            "x": x, "y": y,
            "rgb": rgb,
            "hsv": hsv,
            "classification": classification,
            "correction": correction,
        }

        # Add U-Net classification if available
        if self.unet_pred is not None:
            unet_class_idx = int(self.unet_pred[y, x])
            data["unet_class"] = UNET_CLASSES[unet_class_idx]
            data["unet_correction"] = self.unet_corrections.get(key)

        self._send_json(data)

    def _serve_original(self):
        self._send_png(self.img_array)

    def _serve_layer(self):
        raw = self.path.split("/api/layer/")[1]
        name = raw.split("?")[0].replace(".png", "")
        if name not in self.layers:
            self.send_error(404)
            return
        self._send_png(self.layers[name]["image"], is_rgba=True)

    def _serve_unet_layer(self):
        raw = self.path.split("/api/unet_layer/")[1]
        name = raw.split("?")[0].replace(".png", "")
        if self.unet_layers is None or name not in self.unet_layers:
            self.send_error(404)
            return
        self._send_png(self.unet_layers[name]["image"], is_rgba=True)

    def _serve_corrections(self):
        self._send_json(self.corrections)

    def _serve_unet_corrections(self):
        self._send_json(self.unet_corrections)

    def _handle_correction(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        x, y = body["x"], body["y"]
        correct_type = body["type"]
        key = f"{x},{y}"
        self.corrections[key] = {
            "x": x, "y": y,
            "correct_type": correct_type,
            "current_type": self.type_names[self.result[y, x]],
            "rgb": self.img_array[y, x].tolist(),
            "hsv": [
                round(float(self.hue[y, x]), 1),
                round(float(self.sat[y, x]), 1),
                round(float(self.val[y, x]), 1),
            ],
        }
        self._save_corrections()
        self._send_json({"ok": True, "total": len(self.corrections)})

    def _handle_delete_correction(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        key = f"{body['x']},{body['y']}"
        if key in self.corrections:
            del self.corrections[key]
            self._save_corrections()
        self._send_json({"ok": True, "total": len(self.corrections)})

    def _handle_unet_correction(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        x, y = body["x"], body["y"]
        correct_type = body["type"]
        key = f"{x},{y}"
        unet_class_idx = int(self.unet_pred[y, x]) if self.unet_pred is not None else -1
        self.unet_corrections[key] = {
            "x": x, "y": y,
            "correct_type": correct_type,
            "current_unet_type": UNET_CLASSES[unet_class_idx] if unet_class_idx >= 0 else "unknown",
            "rgb": self.img_array[y, x].tolist(),
            "hsv": [
                round(float(self.hue[y, x]), 1),
                round(float(self.sat[y, x]), 1),
                round(float(self.val[y, x]), 1),
            ],
        }
        self._save_unet_corrections()
        self._send_json({"ok": True, "total": len(self.unet_corrections)})

    def _handle_delete_unet_correction(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        key = f"{body['x']},{body['y']}"
        if key in self.unet_corrections:
            del self.unet_corrections[key]
            self._save_unet_corrections()
        self._send_json({"ok": True, "total": len(self.unet_corrections)})

    def _save_corrections(self):
        with open(self.corrections_file, "w") as f:
            json.dump(self.corrections, f, indent=2)

    def _save_unet_corrections(self):
        if self.unet_corrections_file:
            with open(self.unet_corrections_file, "w") as f:
                json.dump(self.unet_corrections, f, indent=2)

    def _serve_trails(self):
        self._send_json(self.trails)

    def _handle_save_trail(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        trail = {"points": body["points"]}
        self.trails.append(trail)
        self._save_trails()
        self._send_json({"ok": True, "total": len(self.trails)})

    def _save_trails(self):
        with open(self.trails_file, "w") as f:
            json.dump(self.trails, f, indent=2)

    def _serve_roads(self):
        self._send_json(self.roads)

    def _handle_save_road(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        road = {"points": body["points"]}
        self.roads.append(road)
        self._save_roads()
        self._send_json({"ok": True, "total": len(self.roads)})

    def _save_roads(self):
        with open(self.roads_file, "w") as f:
            json.dump(self.roads, f, indent=2)

    def _serve_forbidden_areas(self):
        self._send_json(self.forbidden_areas)

    def _handle_save_forbidden_area(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        area = {"points": body["points"]}
        self.forbidden_areas.append(area)
        self._save_forbidden_areas()
        self._send_json({"ok": True, "total": len(self.forbidden_areas)})

    def _save_forbidden_areas(self):
        with open(self.forbidden_file, "w") as f:
            json.dump(self.forbidden_areas, f, indent=2)


# =============================================================================
# HTML/JS/CSS for the interactive inspector — single-page app
# =============================================================================

INSPECTOR_HTML = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Map Inspector</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: 'SF Mono', 'Menlo', 'Monaco', monospace; font-size: 12px;
       background: #1a1a2e; color: #e0e0e0; overflow: hidden; }

#app { display: flex; height: 100vh; }

/* Sidebar */
#sidebar { width: 300px; background: #16213e; padding: 12px;
           overflow-y: auto; flex-shrink: 0; border-right: 1px solid #333; }
#sidebar h2 { font-size: 14px; color: #a0c4ff; margin-bottom: 8px; }
.section { margin-bottom: 16px; }
.section h3 { font-size: 11px; color: #888; text-transform: uppercase;
              letter-spacing: 1px; margin-bottom: 6px; }

/* Layer controls */
.layer-row { display: flex; align-items: center; padding: 3px 0;
             cursor: pointer; border-radius: 3px; }
.layer-row:hover { background: #1a2744; }
.layer-row.off .layer-name { color: #555; text-decoration: line-through; }
.layer-swatch { width: 14px; height: 14px; border-radius: 2px;
                border: 1px solid #444; margin-right: 6px; flex-shrink: 0; }
.layer-name { flex: 1; font-size: 11px; }
.layer-pct { font-size: 10px; color: #666; margin-left: 4px; width: 40px; text-align: right; }
.layer-opacity { width: 50px; margin-left: 4px; }

/* Map opacity */
#map-opacity-row { display: flex; align-items: center; margin-bottom: 8px; }
#map-opacity-row label { flex: 1; }
#map-opacity-slider { width: 120px; }

/* Pixel info panel */
#pixel-info { background: #0f3460; border-radius: 4px; padding: 8px;
              font-size: 11px; line-height: 1.6; min-height: 80px; }
#pixel-info .label { color: #888; }
#pixel-info .value { color: #e0e0e0; }
#pixel-info .hsv { color: #a0c4ff; }
#pixel-info .unet-class { color: #ff80e0; font-weight: bold; }
#pixel-info .agree { color: #0f9b58; }
#pixel-info .disagree { color: #e94560; }

/* Correction panel */
#correction-panel { margin-top: 8px; }
#correction-panel select { background: #1a2744; color: #e0e0e0; border: 1px solid #444;
                            padding: 3px 6px; font-size: 11px; border-radius: 3px; width: 100%; }
#correction-panel button { background: #e94560; color: white; border: none;
                            padding: 4px 12px; border-radius: 3px; cursor: pointer;
                            font-size: 11px; margin-top: 4px; }
#correction-panel button:hover { background: #ff6b6b; }
#correction-panel button.save-btn { background: #0f9b58; }
#correction-panel button.save-btn:hover { background: #12b868; }
.correction-target-label { color: #888; font-size: 10px; margin-top: 6px; }

/* Mode selector tabs */
.mode-tabs { display: flex; gap: 2px; margin-bottom: 8px; }
.mode-tab { flex: 1; text-align: center; padding: 5px 8px; font-size: 11px;
            cursor: pointer; border-radius: 4px; border: 1px solid #333;
            background: #1a2744; color: #888; transition: all 0.15s; }
.mode-tab.active { background: #0f3460; color: #a0c4ff; border-color: #a0c4ff; }
.mode-tab:hover:not(.active) { background: #1e3050; color: #bbb; }

/* Canvas area */
#canvas-container { flex: 1; position: relative; overflow: hidden;
                    background: #222; cursor: crosshair; }
canvas { position: absolute; top: 0; left: 0; image-rendering: pixelated; }
#canvas-layers, #canvas-unet-layers, #canvas-ui { pointer-events: none; }

/* Status bar */
#status { position: absolute; bottom: 0; left: 0; right: 0; height: 24px;
          background: #16213e; border-top: 1px solid #333; display: flex;
          align-items: center; padding: 0 8px; font-size: 10px; color: #888; }
#status span { margin-right: 16px; }

/* Loading */
#loading { position: fixed; top: 0; left: 0; right: 0; bottom: 0;
           background: #1a1a2e; display: flex; align-items: center;
           justify-content: center; z-index: 100; }
#loading .spinner { font-size: 16px; color: #a0c4ff; }

/* Corrections list */
#corrections-count { font-size: 10px; color: #e94560; cursor: pointer; }
#unet-corrections-count { font-size: 10px; color: #ff80e0; cursor: pointer; margin-top: 2px; }

/* Trail mode indicator */
#trail-mode-indicator { display: none; background: #e94560; color: white; padding: 4px 8px;
                        border-radius: 3px; font-size: 11px; font-weight: bold; margin-bottom: 8px; }
#trail-mode-indicator.active { display: block; }
#trail-info { font-size: 10px; color: #a0c4ff; margin-top: 4px; }
#trails-count { font-size: 10px; color: #0f9b58; }

/* Annotation mode indicators */
#mark-mode-indicator { display: none; padding: 4px 8px;
                       border-radius: 3px; font-size: 11px; font-weight: bold; margin-bottom: 8px; color: white; }
#mark-mode-indicator.active { display: block; }
#mark-info { font-size: 10px; color: #a0c4ff; margin-top: 4px; }
#roads-count { font-size: 10px; color: #ff9800; }
#forbidden-count { font-size: 10px; color: #e94560; }

/* U-Net badge */
.unet-badge { background: #8b00c8; color: white; font-size: 9px; padding: 1px 5px;
              border-radius: 3px; margin-left: 6px; vertical-align: middle; }
</style>
</head>
<body>
<div id="loading"><div class="spinner">Loading map...</div></div>
<div id="app">
  <div id="sidebar">
    <h2 id="map-title">Map Inspector</h2>

    <div class="section">
      <h3>Original Map</h3>
      <div id="map-opacity-row">
        <label>Opacity</label>
        <input type="range" id="map-opacity-slider" min="0" max="100" value="25">
        <span id="map-opacity-val" style="width:30px;text-align:right">25%</span>
      </div>
    </div>

    <!-- Layer mode tabs: HSV vs U-Net -->
    <div class="section" id="layer-mode-section" style="display:none;">
      <h3>Layer Source</h3>
      <div class="mode-tabs">
        <div class="mode-tab" data-mode="hsv" id="tab-hsv">HSV Classifier</div>
        <div class="mode-tab active" data-mode="unet" id="tab-unet">U-Net <span class="unet-badge">ML</span></div>
      </div>
    </div>

    <div class="section">
      <h3 id="layers-title">Classification Layers</h3>
      <div style="margin-bottom:6px;display:flex;gap:8px;">
        <a href="#" id="btn-all-on" style="color:#a0c4ff;font-size:10px;">All on</a>
        <a href="#" id="btn-all-off" style="color:#a0c4ff;font-size:10px;">All off</a>
        <a href="#" id="btn-terrain-only" style="color:#a0c4ff;font-size:10px;">Terrain only</a>
      </div>
      <div id="layers-list"></div>
    </div>

    <div class="section">
      <h3>Pixel Info <span style="color:#555">(click map)</span></h3>
      <div id="pixel-info">
        <span class="label">Click on the map to inspect a pixel</span>
      </div>
      <div id="correction-panel" style="display:none;">
        <label class="correction-target-label" id="correction-target-label">Correct U-Net classification to:</label>
        <select id="correct-type"></select>
        <div style="display:flex;gap:4px;margin-top:4px;">
          <button class="save-btn" id="btn-correct">Save correction</button>
          <button id="btn-delete-correction" style="display:none;">Delete</button>
        </div>
      </div>
    </div>

    <div class="section">
      <h3>Corrections</h3>
      <div id="corrections-count">0 corrections saved</div>
      <div id="unet-corrections-count" style="display:none;">0 U-Net corrections saved</div>
    </div>

    <div class="section">
      <h3>Annotation Tools</h3>
      <div id="trail-mode-indicator">TRAIL MODE ON</div>
      <div id="trail-info">Press T to start marking a trail.<br>Click points along the trail.<br>Enter to save, Esc to cancel.</div>
      <div id="trails-count">0 trails saved</div>
      <div id="mark-mode-indicator">ROAD MODE ON</div>
      <div id="mark-info"></div>
      <div id="roads-count">0 roads saved</div>
      <div id="forbidden-count">0 forbidden areas saved</div>
      <div id="markings-indicator" style="color:#a00; font-weight:bold; margin-top:4px;">MARKINGS HIDDEN</div>
      <div style="color:#555; font-size:11px;">Press M to toggle markings</div>
    </div>

    <div class="section" style="margin-top:12px; padding-top:8px; border-top:1px solid #333;">
      <div style="color:#555; font-size:10px;">
        Shortcuts: F=fit, 0=hide map, 1=show map<br>
        T=trail, R=road, P=forbidden polygon<br>
        M=markings, H=HSV, U=U-Net
      </div>
    </div>
  </div>

  <div id="canvas-container">
    <canvas id="canvas-base"></canvas>
    <canvas id="canvas-layers"></canvas>
    <canvas id="canvas-unet-layers"></canvas>
    <canvas id="canvas-ui"></canvas>
    <div id="status">
      <span id="status-pos">-</span>
      <span id="status-zoom">1.0x</span>
      <span id="status-class">-</span>
      <span id="status-mode">U-Net</span>
    </div>
  </div>
</div>

<script>
// State
let mapInfo = null;
let origImage = null;
let layerImages = {};
let layerState = {};  // name -> {visible, opacity}
let unetLayerImages = {};
let unetLayerState = {};
let mapOpacity = 0.25;
let zoom = 1.0;
let panX = 0, panY = 0;
let isDragging = false;
let dragStartX, dragStartY, panStartX, panStartY;
let selectedPixel = null;
let corrections = {};
let unetCorrections = {};

// Layer mode: "hsv" or "unet"
let layerMode = "hsv";
let hasUnet = false;

// Trail marking mode
let trailMode = false;
let trailPoints = [];  // current trail being marked
let savedTrails = [];  // all saved trails
let showManualMarkings = false;  // toggle with M key

// Road marking mode (polyline, like trails)
let roadMode = false;
let roadPoints = [];
let savedRoads = [];

// Forbidden area marking mode (polygon)
let forbiddenMode = false;
let forbiddenPoints = [];
let savedForbiddenAreas = [];

const container = document.getElementById('canvas-container');
const canvasBase = document.getElementById('canvas-base');
const canvasLayers = document.getElementById('canvas-layers');
const canvasUnetLayers = document.getElementById('canvas-unet-layers');
const canvasUI = document.getElementById('canvas-ui');
const ctxBase = canvasBase.getContext('2d');
const ctxLayers = canvasLayers.getContext('2d');
const ctxUnet = canvasUnetLayers.getContext('2d');
const ctxUI = canvasUI.getContext('2d');

// Terrain groups for "terrain only" toggle
const terrainLayers = new Set([
    'white_forest', 'open', 'open_rough', 'light_green', 'medium_green',
    'dark_green', 'water', 'marsh', 'road', 'trail'
]);
const unetTerrainLayers = new Set([
    'forest', 'open', 'light_green', 'dark_green',
    'water', 'marsh', 'road', 'trail'
]);

async function init() {
    // Fetch map info
    const cacheBust = Date.now();
    mapInfo = await (await fetch('/api/info')).json();
    document.getElementById('map-title').textContent = `Map: ${mapInfo.name}`;
    hasUnet = mapInfo.has_unet;

    // Load original map
    origImage = await loadImage(`/api/original.png?t=${cacheBust}`);

    // Load all HSV layers in parallel
    const layerNames = Object.keys(mapInfo.layers);
    const defaultOff = new Set(['white_forest', 'contour', 'black_symbol', 'gray', 'purple', 'meridian']);
    const promises = layerNames.map(async name => {
        const img = await loadImage(`/api/layer/${name}.png?t=${cacheBust}`);
        layerImages[name] = img;
        layerState[name] = { visible: !defaultOff.has(name), opacity: 0.7 };
    });
    await Promise.all(promises);

    // Load U-Net layers if available
    if (hasUnet) {
        const unetNames = Object.keys(mapInfo.unet_layers);
        const unetPromises = unetNames.map(async name => {
            const img = await loadImage(`/api/unet_layer/${name}.png?t=${cacheBust}`);
            unetLayerImages[name] = img;
            unetLayerState[name] = { visible: false, opacity: 0.7 };
        });
        await Promise.all(unetPromises);

        // Default to U-Net mode when available
        layerMode = "unet";

        // Show mode tabs
        document.getElementById('layer-mode-section').style.display = '';
        document.getElementById('unet-corrections-count').style.display = '';

        // Load U-Net corrections
        unetCorrections = await (await fetch('/api/unet_corrections')).json();
        updateUnetCorrectionsCount();
    }

    // Load corrections
    corrections = await (await fetch('/api/corrections')).json();
    updateCorrectionsCount();

    // Load saved trails
    await loadTrails();
    await loadRoads();
    await loadForbiddenAreas();

    // Build UI
    buildLayerControls(layerNames);
    buildCorrectionSelect();

    // Set canvas sizes
    resizeCanvases();

    // Initial render
    fitToView();
    render();

    // Hide loading
    document.getElementById('loading').style.display = 'none';

    // Event listeners
    setupEvents();
}

function loadImage(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = url;
    });
}

function buildLayerControls(names) {
    const list = document.getElementById('layers-list');
    list.innerHTML = '';

    const activeNames = layerMode === 'unet' ? Object.keys(mapInfo.unet_layers) : names;
    const activeState = layerMode === 'unet' ? unetLayerState : layerState;
    const activeInfo = layerMode === 'unet' ? mapInfo.unet_layers : mapInfo.layers;

    for (const name of activeNames) {
        const info = activeInfo[name];
        if (!info) continue;
        const row = document.createElement('div');
        row.className = 'layer-row';
        row.dataset.layer = name;

        const swatch = document.createElement('div');
        swatch.className = 'layer-swatch';
        swatch.style.background = `rgb(${info.color.join(',')})`;

        const label = document.createElement('span');
        label.className = 'layer-name';
        label.textContent = name;

        const pct = document.createElement('span');
        pct.className = 'layer-pct';
        pct.textContent = info.percent + '%';

        const slider = document.createElement('input');
        slider.type = 'range';
        slider.className = 'layer-opacity';
        slider.min = 0;
        slider.max = 100;
        slider.value = Math.round((activeState[name]?.opacity || 0.7) * 100);
        slider.addEventListener('input', (e) => {
            e.stopPropagation();
            activeState[name].opacity = parseInt(e.target.value) / 100;
            render();
        });
        slider.addEventListener('click', (e) => e.stopPropagation());

        row.appendChild(swatch);
        row.appendChild(label);
        row.appendChild(pct);
        row.appendChild(slider);

        if (!activeState[name]?.visible) {
            row.classList.add('off');
        }

        row.addEventListener('click', () => {
            activeState[name].visible = !activeState[name].visible;
            row.classList.toggle('off', !activeState[name].visible);
            render();
        });

        list.appendChild(row);
    }

    // Update title
    document.getElementById('layers-title').textContent =
        layerMode === 'unet' ? 'U-Net Layers' : 'Classification Layers';

    // Preset buttons
    document.getElementById('btn-all-on').onclick = (e) => {
        e.preventDefault();
        for (const n of activeNames) { activeState[n].visible = true; }
        updateRowClasses(activeState);
        render();
    };
    document.getElementById('btn-all-off').onclick = (e) => {
        e.preventDefault();
        for (const n of activeNames) { activeState[n].visible = false; }
        updateRowClasses(activeState);
        render();
    };
    document.getElementById('btn-terrain-only').onclick = (e) => {
        e.preventDefault();
        const terrSet = layerMode === 'unet' ? unetTerrainLayers : terrainLayers;
        for (const n of activeNames) { activeState[n].visible = terrSet.has(n); }
        updateRowClasses(activeState);
        render();
    };
}

function updateRowClasses(activeState) {
    document.querySelectorAll('.layer-row').forEach(row => {
        const name = row.dataset.layer;
        if (activeState[name] !== undefined) {
            row.classList.toggle('off', !activeState[name].visible);
        }
    });
}

function buildCorrectionSelect() {
    const sel = document.getElementById('correct-type');
    sel.innerHTML = '';

    if (layerMode === 'unet' && hasUnet) {
        for (const name of mapInfo.unet_classes) {
            const opt = document.createElement('option');
            opt.value = name;
            opt.textContent = name;
            sel.appendChild(opt);
        }
    } else {
        for (const name of mapInfo.type_names) {
            const opt = document.createElement('option');
            opt.value = name;
            opt.textContent = `${name} -- ${TERRAIN_TYPES_DESC[name] || name}`;
            sel.appendChild(opt);
        }
    }
}

const TERRAIN_TYPES_DESC = {
    white_forest: 'Runnable forest',
    open: 'Open land',
    open_rough: 'Rough open',
    light_green: 'Slow run',
    medium_green: 'Walk',
    dark_green: 'Fight/impassable',
    water: 'Water',
    marsh: 'Marsh',
    road: 'Road/paved',
    trail: 'Trail/path',
    contour: 'Contour line',
    black_symbol: 'Black symbol',
    purple: 'Course overprint',
    gray: 'Gray',
    forbidden: 'Forbidden/off-limits',
    meridian: 'Meridian line',
    unclassified: 'Unclassified',
};

function switchLayerMode(mode) {
    if (mode === layerMode) return;
    layerMode = mode;

    // Update tab styling
    document.getElementById('tab-hsv').classList.toggle('active', mode === 'hsv');
    document.getElementById('tab-unet').classList.toggle('active', mode === 'unet');

    // Rebuild layer controls and correction dropdown
    buildLayerControls(Object.keys(mapInfo.layers));
    buildCorrectionSelect();

    // Update correction target label
    document.getElementById('correction-target-label').textContent =
        mode === 'unet' ? 'Correct U-Net classification to:' : 'Correct HSV classification to:';

    // Update status
    document.getElementById('status-mode').textContent = mode === 'unet' ? 'U-Net' : 'HSV';

    render();
}

function resizeCanvases() {
    const rect = container.getBoundingClientRect();
    const w = rect.width;
    const h = rect.height - 24;  // status bar
    for (const c of [canvasBase, canvasLayers, canvasUnetLayers, canvasUI]) {
        c.width = w;
        c.height = h;
    }
}

function fitToView() {
    const cw = canvasBase.width;
    const ch = canvasBase.height;
    const mw = mapInfo.width;
    const mh = mapInfo.height;
    zoom = Math.min(cw / mw, ch / mh) * 0.95;
    panX = (cw - mw * zoom) / 2;
    panY = (ch - mh * zoom) / 2;
}

function render() {
    const cw = canvasBase.width;
    const ch = canvasBase.height;

    // Clear
    ctxBase.clearRect(0, 0, cw, ch);
    ctxLayers.clearRect(0, 0, cw, ch);
    ctxUnet.clearRect(0, 0, cw, ch);
    ctxUI.clearRect(0, 0, cw, ch);

    // Disable smoothing for pixelated rendering at high zoom
    ctxBase.imageSmoothingEnabled = zoom < 4;
    ctxLayers.imageSmoothingEnabled = zoom < 4;
    ctxUnet.imageSmoothingEnabled = zoom < 4;

    // Draw original map
    ctxBase.globalAlpha = mapOpacity;
    ctxBase.drawImage(origImage, panX, panY, mapInfo.width * zoom, mapInfo.height * zoom);
    ctxBase.globalAlpha = 1;

    // Draw HSV layers (only when in HSV mode)
    if (layerMode === 'hsv') {
        for (const name of Object.keys(layerImages)) {
            const state = layerState[name];
            if (!state.visible || state.opacity <= 0) continue;
            ctxLayers.globalAlpha = state.opacity;
            ctxLayers.drawImage(layerImages[name], panX, panY,
                               mapInfo.width * zoom, mapInfo.height * zoom);
        }
        ctxLayers.globalAlpha = 1;
    }

    // Draw U-Net layers (only when in U-Net mode)
    if (layerMode === 'unet' && hasUnet) {
        for (const name of Object.keys(unetLayerImages)) {
            const state = unetLayerState[name];
            if (!state.visible || state.opacity <= 0) continue;
            ctxUnet.globalAlpha = state.opacity;
            ctxUnet.drawImage(unetLayerImages[name], panX, panY,
                              mapInfo.width * zoom, mapInfo.height * zoom);
        }
        ctxUnet.globalAlpha = 1;
    }

    // Draw corrections markers
    if (showManualMarkings) {
      // HSV corrections (red dots)
      for (const key in corrections) {
          const c = corrections[key];
          const sx = c.x * zoom + panX;
          const sy = c.y * zoom + panY;
          ctxUI.fillStyle = '#e94560';
          ctxUI.fillRect(sx - 2, sy - 2, 5, 5);
      }
      // U-Net corrections (magenta dots)
      if (hasUnet) {
        for (const key in unetCorrections) {
            const c = unetCorrections[key];
            const sx = c.x * zoom + panX;
            const sy = c.y * zoom + panY;
            ctxUI.fillStyle = '#ff80e0';
            ctxUI.fillRect(sx - 2, sy - 2, 5, 5);
        }
      }
    }

    // Draw selected pixel highlight
    if (selectedPixel) {
        const sx = selectedPixel.x * zoom + panX;
        const sy = selectedPixel.y * zoom + panY;
        const ps = Math.max(zoom, 2);
        ctxUI.strokeStyle = '#00ff00';
        ctxUI.lineWidth = 2;
        ctxUI.strokeRect(sx - ps/2, sy - ps/2, ps, ps);
    }

    // Draw saved trails (green)
    if (showManualMarkings) {
      for (const trail of savedTrails) {
          if (trail.points.length < 2) continue;
          ctxUI.strokeStyle = '#00ff88';
          ctxUI.lineWidth = 2;
          ctxUI.beginPath();
          const p0 = trail.points[0];
          ctxUI.moveTo(p0.x * zoom + panX, p0.y * zoom + panY);
          for (let i = 1; i < trail.points.length; i++) {
              const p = trail.points[i];
              ctxUI.lineTo(p.x * zoom + panX, p.y * zoom + panY);
          }
          ctxUI.stroke();
          for (const p of trail.points) {
              ctxUI.fillStyle = '#00ff88';
              ctxUI.beginPath();
              ctxUI.arc(p.x * zoom + panX, p.y * zoom + panY, 3, 0, Math.PI * 2);
              ctxUI.fill();
          }
      }

      // Draw saved roads (orange)
      for (const road of savedRoads) {
          if (road.points.length < 2) continue;
          ctxUI.strokeStyle = '#ff9800';
          ctxUI.lineWidth = 2;
          ctxUI.beginPath();
          const p0 = road.points[0];
          ctxUI.moveTo(p0.x * zoom + panX, p0.y * zoom + panY);
          for (let i = 1; i < road.points.length; i++) {
              const p = road.points[i];
              ctxUI.lineTo(p.x * zoom + panX, p.y * zoom + panY);
          }
          ctxUI.stroke();
          for (const p of road.points) {
              ctxUI.fillStyle = '#ff9800';
              ctxUI.beginPath();
              ctxUI.arc(p.x * zoom + panX, p.y * zoom + panY, 3, 0, Math.PI * 2);
              ctxUI.fill();
          }
      }

      // Draw saved forbidden areas (red, filled polygon)
      for (const area of savedForbiddenAreas) {
          if (area.points.length < 3) continue;
          ctxUI.fillStyle = 'rgba(233, 69, 96, 0.3)';
          ctxUI.strokeStyle = '#e94560';
          ctxUI.lineWidth = 2;
          ctxUI.beginPath();
          const p0 = area.points[0];
          ctxUI.moveTo(p0.x * zoom + panX, p0.y * zoom + panY);
          for (let i = 1; i < area.points.length; i++) {
              const p = area.points[i];
              ctxUI.lineTo(p.x * zoom + panX, p.y * zoom + panY);
          }
          ctxUI.closePath();
          ctxUI.fill();
          ctxUI.stroke();
          for (const p of area.points) {
              ctxUI.fillStyle = '#e94560';
              ctxUI.beginPath();
              ctxUI.arc(p.x * zoom + panX, p.y * zoom + panY, 3, 0, Math.PI * 2);
              ctxUI.fill();
          }
      }
    }

    // Draw in-progress trail (yellow)
    if (trailPoints.length > 0) {
        if (trailPoints.length >= 2) {
            ctxUI.strokeStyle = '#ffdd00';
            ctxUI.lineWidth = 2;
            ctxUI.beginPath();
            const p0 = trailPoints[0];
            ctxUI.moveTo(p0.x * zoom + panX, p0.y * zoom + panY);
            for (let i = 1; i < trailPoints.length; i++) {
                const p = trailPoints[i];
                ctxUI.lineTo(p.x * zoom + panX, p.y * zoom + panY);
            }
            ctxUI.stroke();
        }
        // Draw points (larger for in-progress)
        for (const p of trailPoints) {
            ctxUI.fillStyle = '#ffdd00';
            ctxUI.beginPath();
            ctxUI.arc(p.x * zoom + panX, p.y * zoom + panY, 4, 0, Math.PI * 2);
            ctxUI.fill();
            ctxUI.strokeStyle = '#000';
            ctxUI.lineWidth = 1;
            ctxUI.stroke();
        }
    }

    // Draw in-progress road (orange)
    if (roadPoints.length > 0) {
        if (roadPoints.length >= 2) {
            ctxUI.strokeStyle = '#ffcc00';
            ctxUI.lineWidth = 3;
            ctxUI.beginPath();
            const p0 = roadPoints[0];
            ctxUI.moveTo(p0.x * zoom + panX, p0.y * zoom + panY);
            for (let i = 1; i < roadPoints.length; i++) {
                const p = roadPoints[i];
                ctxUI.lineTo(p.x * zoom + panX, p.y * zoom + panY);
            }
            ctxUI.stroke();
        }
        for (const p of roadPoints) {
            ctxUI.fillStyle = '#ffcc00';
            ctxUI.beginPath();
            ctxUI.arc(p.x * zoom + panX, p.y * zoom + panY, 4, 0, Math.PI * 2);
            ctxUI.fill();
            ctxUI.strokeStyle = '#000';
            ctxUI.lineWidth = 1;
            ctxUI.stroke();
        }
    }

    // Draw in-progress forbidden polygon (red)
    if (forbiddenPoints.length > 0) {
        if (forbiddenPoints.length >= 2) {
            ctxUI.strokeStyle = '#ff4444';
            ctxUI.lineWidth = 2;
            ctxUI.beginPath();
            const p0 = forbiddenPoints[0];
            ctxUI.moveTo(p0.x * zoom + panX, p0.y * zoom + panY);
            for (let i = 1; i < forbiddenPoints.length; i++) {
                const p = forbiddenPoints[i];
                ctxUI.lineTo(p.x * zoom + panX, p.y * zoom + panY);
            }
            // Show closing line back to start
            if (forbiddenPoints.length >= 3) {
                ctxUI.lineTo(p0.x * zoom + panX, p0.y * zoom + panY);
                ctxUI.fillStyle = 'rgba(255, 68, 68, 0.2)';
                ctxUI.fill();
            }
            ctxUI.stroke();
        }
        for (const p of forbiddenPoints) {
            ctxUI.fillStyle = '#ff4444';
            ctxUI.beginPath();
            ctxUI.arc(p.x * zoom + panX, p.y * zoom + panY, 4, 0, Math.PI * 2);
            ctxUI.fill();
            ctxUI.strokeStyle = '#000';
            ctxUI.lineWidth = 1;
            ctxUI.stroke();
        }
    }

    // Update status bar
    document.getElementById('status-zoom').textContent = zoom.toFixed(1) + 'x';
}

function setupEvents() {
    // Mouse wheel zoom
    container.addEventListener('wheel', (e) => {
        e.preventDefault();
        const rect = container.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        const oldZoom = zoom;
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        zoom = Math.max(0.1, Math.min(50, zoom * factor));

        // Zoom towards cursor
        panX = mx - (mx - panX) * (zoom / oldZoom);
        panY = my - (my - panY) * (zoom / oldZoom);

        render();
    }, { passive: false });

    // Pan and click -- track drag distance to distinguish click from pan
    let dragDist = 0;
    container.addEventListener('mousedown', (e) => {
        if (e.button === 0) {
            isDragging = true;
            dragDist = 0;
            dragStartX = e.clientX;
            dragStartY = e.clientY;
            panStartX = panX;
            panStartY = panY;
            container.style.cursor = 'grabbing';
        }
    });
    window.addEventListener('mousemove', (e) => {
        if (isDragging) {
            const dx = e.clientX - dragStartX;
            const dy = e.clientY - dragStartY;
            dragDist = Math.sqrt(dx*dx + dy*dy);
            panX = panStartX + dx;
            panY = panStartY + dy;
            render();
        }
        // Update status position
        const rect = container.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const px = Math.floor((mx - panX) / zoom);
        const py = Math.floor((my - panY) / zoom);
        if (px >= 0 && px < mapInfo.width && py >= 0 && py < mapInfo.height) {
            document.getElementById('status-pos').textContent = `${px}, ${py}`;
        }
    });
    window.addEventListener('mouseup', async (e) => {
        const wasDragging = isDragging;
        const dist = dragDist;
        isDragging = false;
        container.style.cursor = 'crosshair';

        // Click = mousedown+mouseup with < 4px movement
        if (wasDragging && dist < 4) {
            const rect = container.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const px = Math.floor((mx - panX) / zoom);
            const py = Math.floor((my - panY) / zoom);

            if (px >= 0 && px < mapInfo.width && py >= 0 && py < mapInfo.height) {
                if (trailMode) {
                    // In trail mode: add point to current trail
                    trailPoints.push({ x: px, y: py });
                    updateTrailInfo();
                    render();
                } else if (roadMode) {
                    // In road mode: add point to current road
                    roadPoints.push({ x: px, y: py });
                    updateMarkInfo();
                    render();
                } else if (forbiddenMode) {
                    // In forbidden mode: add vertex to current polygon
                    forbiddenPoints.push({ x: px, y: py });
                    updateMarkInfo();
                    render();
                } else {
                    // Normal mode: inspect pixel
                    const info = await (await fetch(`/api/pixel/${px}/${py}`)).json();
                    selectedPixel = { x: px, y: py };
                    showPixelInfo(info);
                    render();
                }
            }
        }
    });

    // Map opacity
    const mapSlider = document.getElementById('map-opacity-slider');
    const mapVal = document.getElementById('map-opacity-val');
    mapSlider.addEventListener('input', () => {
        mapOpacity = parseInt(mapSlider.value) / 100;
        mapVal.textContent = mapSlider.value + '%';
        render();
    });

    // Correction buttons
    document.getElementById('btn-correct').addEventListener('click', saveCorrection);
    document.getElementById('btn-delete-correction').addEventListener('click', deleteCorrection);

    // Mode tabs
    document.getElementById('tab-hsv').addEventListener('click', () => switchLayerMode('hsv'));
    document.getElementById('tab-unet').addEventListener('click', () => switchLayerMode('unet'));

    // Resize
    window.addEventListener('resize', () => {
        resizeCanvases();
        render();
    });

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
        // Ignore shortcuts if typing in an input
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;

        if (e.key === 'f') { fitToView(); render(); }
        if (e.key === '0') { mapOpacity = 0; mapSlider.value = 0; mapVal.textContent = '0%'; render(); }
        if (e.key === '1') { mapOpacity = 1; mapSlider.value = 100; mapVal.textContent = '100%'; render(); }

        // Toggle manual markings: M
        if (e.key === 'm' || e.key === 'M') {
            showManualMarkings = !showManualMarkings;
            document.getElementById('markings-indicator').textContent =
                showManualMarkings ? 'MARKINGS VISIBLE' : 'MARKINGS HIDDEN';
            document.getElementById('markings-indicator').style.color =
                showManualMarkings ? '#0a0' : '#a00';
            render();
        }
        // Trail mode: T to toggle
        if (e.key === 't' || e.key === 'T') {
            toggleTrailMode();
        }
        // Road mode: R to toggle
        if (e.key === 'r' || e.key === 'R') {
            toggleRoadMode();
        }
        // Forbidden mode: P to toggle
        if (e.key === 'p' || e.key === 'P') {
            toggleForbiddenMode();
        }
        // Enter: save current trail/road/forbidden
        if (e.key === 'Enter') {
            if (trailMode && trailPoints.length >= 2) {
                saveTrail();
            } else if (roadMode && roadPoints.length >= 2) {
                saveRoad();
            } else if (forbiddenMode && forbiddenPoints.length >= 3) {
                saveForbiddenArea();
            }
        }
        // Escape: cancel current points or exit mode
        if (e.key === 'Escape') {
            if (trailMode) {
                if (trailPoints.length > 0) {
                    trailPoints = [];
                    updateTrailInfo();
                    render();
                } else {
                    toggleTrailMode();
                }
            } else if (roadMode) {
                if (roadPoints.length > 0) {
                    roadPoints = [];
                    updateMarkInfo();
                    render();
                } else {
                    toggleRoadMode();
                }
            } else if (forbiddenMode) {
                if (forbiddenPoints.length > 0) {
                    forbiddenPoints = [];
                    updateMarkInfo();
                    render();
                } else {
                    toggleForbiddenMode();
                }
            }
        }
        // Backspace: remove last point
        if (e.key === 'Backspace') {
            if (trailMode && trailPoints.length > 0) {
                e.preventDefault();
                trailPoints.pop();
                updateTrailInfo();
                render();
            } else if (roadMode && roadPoints.length > 0) {
                e.preventDefault();
                roadPoints.pop();
                updateMarkInfo();
                render();
            } else if (forbiddenMode && forbiddenPoints.length > 0) {
                e.preventDefault();
                forbiddenPoints.pop();
                updateMarkInfo();
                render();
            }
        }
        // H/U: switch layer mode
        if ((e.key === 'h' || e.key === 'H') && hasUnet) {
            switchLayerMode('hsv');
        }
        if ((e.key === 'u' || e.key === 'U') && hasUnet) {
            switchLayerMode('unet');
        }
    });
}

function showPixelInfo(info) {
    const panel = document.getElementById('pixel-info');
    const corrKey = `${info.x},${info.y}`;
    const hasCorrection = corrKey in corrections;
    const hasUnetCorr = corrKey in unetCorrections;

    let html = `
        <div><span class="label">Pos:</span> <span class="value">${info.x}, ${info.y}</span></div>
        <div><span class="label">RGB:</span> <span class="value">${info.rgb.join(', ')}</span></div>
        <div><span class="label">HSV:</span> <span class="hsv">${info.hsv[0]}deg ${info.hsv[1]}% ${info.hsv[2]}%</span></div>
        <div><span class="label">HSV class:</span> <span class="value">${info.classification}</span></div>`;

    if (hasCorrection) {
        html += `<div style="color:#e94560">HSV corrected: ${corrections[corrKey].correct_type}</div>`;
    }

    if (info.unet_class) {
        const agree = info.unet_class === info.classification ||
                      // Handle name mapping (e.g., white_forest <-> forest)
                      (info.classification === 'white_forest' && info.unet_class === 'forest');
        html += `<div><span class="label">U-Net class:</span> <span class="unet-class ${agree ? 'agree' : 'disagree'}">${info.unet_class}</span>`;
        if (!agree) {
            html += ` <span class="disagree">(differs)</span>`;
        }
        html += `</div>`;
        if (hasUnetCorr) {
            html += `<div style="color:#ff80e0">U-Net corrected: ${unetCorrections[corrKey].correct_type}</div>`;
        }
    }

    panel.innerHTML = html;

    // Show correction panel
    const cpanel = document.getElementById('correction-panel');
    cpanel.style.display = 'block';

    // Set the dropdown to the current class of whatever mode we're in
    const sel = document.getElementById('correct-type');
    if (layerMode === 'unet' && info.unet_class) {
        sel.value = info.unet_class;
        document.getElementById('btn-delete-correction').style.display = hasUnetCorr ? 'inline-block' : 'none';
    } else {
        sel.value = info.classification;
        document.getElementById('btn-delete-correction').style.display = hasCorrection ? 'inline-block' : 'none';
    }

    document.getElementById('status-class').textContent =
        layerMode === 'unet' ? `U-Net: ${info.unet_class || '-'}` : `HSV: ${info.classification}`;
}

async function saveCorrection() {
    if (!selectedPixel) return;
    const correctType = document.getElementById('correct-type').value;

    if (layerMode === 'unet' && hasUnet) {
        // Save U-Net correction
        const resp = await fetch('/api/unet_correct', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ x: selectedPixel.x, y: selectedPixel.y, type: correctType }),
        });
        const data = await resp.json();
        unetCorrections[`${selectedPixel.x},${selectedPixel.y}`] = {
            x: selectedPixel.x, y: selectedPixel.y, correct_type: correctType
        };
        updateUnetCorrectionsCount();
    } else {
        // Save HSV correction
        const resp = await fetch('/api/correct', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ x: selectedPixel.x, y: selectedPixel.y, type: correctType }),
        });
        const data = await resp.json();
        corrections[`${selectedPixel.x},${selectedPixel.y}`] = {
            x: selectedPixel.x, y: selectedPixel.y, correct_type: correctType
        };
        updateCorrectionsCount();
    }

    // Re-show info
    const info = await (await fetch(`/api/pixel/${selectedPixel.x}/${selectedPixel.y}`)).json();
    showPixelInfo(info);
    render();
}

async function deleteCorrection() {
    if (!selectedPixel) return;

    if (layerMode === 'unet' && hasUnet) {
        await fetch('/api/delete_unet_correction', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ x: selectedPixel.x, y: selectedPixel.y }),
        });
        delete unetCorrections[`${selectedPixel.x},${selectedPixel.y}`];
        updateUnetCorrectionsCount();
    } else {
        await fetch('/api/delete_correction', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ x: selectedPixel.x, y: selectedPixel.y }),
        });
        delete corrections[`${selectedPixel.x},${selectedPixel.y}`];
        updateCorrectionsCount();
    }

    const info = await (await fetch(`/api/pixel/${selectedPixel.x}/${selectedPixel.y}`)).json();
    showPixelInfo(info);
    render();
}

function updateCorrectionsCount() {
    const n = Object.keys(corrections).length;
    document.getElementById('corrections-count').textContent = `${n} HSV correction${n !== 1 ? 's' : ''} saved`;
}

function updateUnetCorrectionsCount() {
    const n = Object.keys(unetCorrections).length;
    document.getElementById('unet-corrections-count').textContent = `${n} U-Net correction${n !== 1 ? 's' : ''} saved`;
}

function toggleTrailMode() {
    // Mutual exclusion: exit other modes first
    if (roadMode) { roadMode = false; roadPoints = []; document.getElementById('mark-mode-indicator').classList.remove('active'); updateMarkInfo(); }
    if (forbiddenMode) { forbiddenMode = false; forbiddenPoints = []; document.getElementById('mark-mode-indicator').classList.remove('active'); updateMarkInfo(); }

    trailMode = !trailMode;
    const indicator = document.getElementById('trail-mode-indicator');
    indicator.classList.toggle('active', trailMode);
    container.style.cursor = trailMode ? 'crosshair' : 'crosshair';
    if (!trailMode) {
        trailPoints = [];
    }
    updateTrailInfo();
    render();
}

function updateTrailInfo() {
    const info = document.getElementById('trail-info');
    if (trailMode) {
        if (trailPoints.length === 0) {
            info.innerHTML = 'Click points along a trail.<br>Enter to save, Esc to cancel, Backspace to undo.';
        } else {
            info.innerHTML = `${trailPoints.length} point${trailPoints.length !== 1 ? 's' : ''} marked.<br>Enter to save, Esc to clear, Backspace to undo.`;
        }
    } else {
        info.innerHTML = 'Press T to start marking a trail.<br>Click points along the trail.<br>Enter to save, Esc to cancel.';
    }
}

function updateTrailsCount() {
    const n = savedTrails.length;
    document.getElementById('trails-count').textContent = `${n} trail${n !== 1 ? 's' : ''} saved`;
}

async function saveTrail() {
    if (trailPoints.length < 2) return;
    const trail = { points: trailPoints.map(p => ({x: p.x, y: p.y})) };
    const resp = await fetch('/api/trail', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(trail),
    });
    const data = await resp.json();
    savedTrails.push(trail);
    trailPoints = [];
    updateTrailInfo();
    updateTrailsCount();
    render();
}

async function loadTrails() {
    try {
        const resp = await fetch('/api/trails');
        savedTrails = await resp.json();
        updateTrailsCount();
    } catch (e) {
        savedTrails = [];
    }
}

// --- Road mode functions ---

function toggleRoadMode() {
    // Mutual exclusion: exit other modes first
    if (trailMode) { trailMode = false; trailPoints = []; document.getElementById('trail-mode-indicator').classList.remove('active'); updateTrailInfo(); }
    if (forbiddenMode) { forbiddenMode = false; forbiddenPoints = []; document.getElementById('mark-mode-indicator').classList.remove('active'); document.getElementById('mark-mode-indicator').textContent = 'ROAD MODE ON'; }

    roadMode = !roadMode;
    const indicator = document.getElementById('mark-mode-indicator');
    indicator.textContent = 'ROAD MODE ON';
    indicator.classList.toggle('active', roadMode);
    if (!roadMode) {
        roadPoints = [];
    }
    updateMarkInfo();
    render();
}

function updateRoadsCount() {
    const n = savedRoads.length;
    document.getElementById('roads-count').textContent = `${n} road${n !== 1 ? 's' : ''} saved`;
}

async function saveRoad() {
    if (roadPoints.length < 2) return;
    const road = { points: roadPoints.map(p => ({x: p.x, y: p.y})) };
    const resp = await fetch('/api/road', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(road),
    });
    const data = await resp.json();
    savedRoads.push(road);
    roadPoints = [];
    updateMarkInfo();
    updateRoadsCount();
    render();
}

async function loadRoads() {
    try {
        const resp = await fetch('/api/roads');
        savedRoads = await resp.json();
        updateRoadsCount();
    } catch (e) {
        savedRoads = [];
    }
}

// --- Forbidden area mode functions ---

function toggleForbiddenMode() {
    // Mutual exclusion: exit other modes first
    if (trailMode) { trailMode = false; trailPoints = []; document.getElementById('trail-mode-indicator').classList.remove('active'); updateTrailInfo(); }
    if (roadMode) { roadMode = false; roadPoints = []; document.getElementById('mark-mode-indicator').classList.remove('active'); }

    forbiddenMode = !forbiddenMode;
    const indicator = document.getElementById('mark-mode-indicator');
    indicator.textContent = 'FORBIDDEN MODE ON';
    indicator.classList.toggle('active', forbiddenMode);
    if (!forbiddenMode) {
        forbiddenPoints = [];
    }
    updateMarkInfo();
    render();
}

function updateForbiddenCount() {
    const n = savedForbiddenAreas.length;
    document.getElementById('forbidden-count').textContent = `${n} forbidden area${n !== 1 ? 's' : ''} saved`;
}

async function saveForbiddenArea() {
    if (forbiddenPoints.length < 3) return;
    const area = { points: forbiddenPoints.map(p => ({x: p.x, y: p.y})) };
    const resp = await fetch('/api/forbidden_area', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(area),
    });
    const data = await resp.json();
    savedForbiddenAreas.push(area);
    forbiddenPoints = [];
    updateMarkInfo();
    updateForbiddenCount();
    render();
}

async function loadForbiddenAreas() {
    try {
        const resp = await fetch('/api/forbidden_areas');
        savedForbiddenAreas = await resp.json();
        updateForbiddenCount();
    } catch (e) {
        savedForbiddenAreas = [];
    }
}

// --- Shared mark info update ---

function updateMarkInfo() {
    const info = document.getElementById('mark-info');
    if (roadMode) {
        if (roadPoints.length === 0) {
            info.innerHTML = 'Click points along a road.<br>Enter to save, Esc to cancel, Backspace to undo.';
        } else {
            info.innerHTML = `${roadPoints.length} point${roadPoints.length !== 1 ? 's' : ''} marked.<br>Enter to save, Esc to clear, Backspace to undo.`;
        }
    } else if (forbiddenMode) {
        if (forbiddenPoints.length === 0) {
            info.innerHTML = 'Click vertices of forbidden area polygon.<br>Enter to save (min 3), Esc to cancel, Backspace to undo.';
        } else {
            info.innerHTML = `${forbiddenPoints.length} vertex${forbiddenPoints.length !== 1 ? 'es' : ''} marked.<br>Enter to save, Esc to clear, Backspace to undo.`;
        }
    } else {
        info.innerHTML = '';
    }
}

init();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Interactive map inspection tool")
    parser.add_argument("map_image", help="Path to map composite PNG")
    parser.add_argument("--name", help="Short name (default: derived from filename)")
    parser.add_argument("--port", type=int, default=8765, help="Server port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Don't open browser automatically")
    parser.add_argument("--unet", help="Path to U-Net prediction .npy file")
    args = parser.parse_args()

    if not os.path.exists(args.map_image):
        print(f"Error: {args.map_image} not found")
        sys.exit(1)

    name = args.name
    if not name:
        base = os.path.basename(args.map_image)
        name = base.replace("map_composite_", "").replace(".png", "")

    print(f"Loading map: {args.map_image}")
    img = Image.open(args.map_image).convert("RGB")
    img_array = np.array(img)
    h, w = img_array.shape[:2]
    print(f"  Size: {w}x{h} ({w*h:,} pixels)")

    # Classify
    print("Running classification...")
    result, type_names = classify_pixels(img_array)
    result, feature_stats = extract_linear_features(result, type_names, img_array)

    # Generate transparent layers
    print("Generating transparent layers...")
    t0 = time.time()
    layers = generate_transparent_layers(img_array, result, type_names)
    print(f"  {len(layers)} layers in {time.time()-t0:.2f}s")

    # Pre-compute HSV for pixel inspection
    print("Pre-computing HSV data...")
    hue, sat, val = build_pixel_data(img_array, result, type_names)

    # Corrections file
    corrections_file = os.path.join("data", f"corrections_{name}.json")
    corrections = {}
    if os.path.exists(corrections_file):
        with open(corrections_file) as f:
            corrections = json.load(f)
        print(f"  Loaded {len(corrections)} existing corrections")

    # Trails file
    trails_file = os.path.join("data", f"trails_{name}.json")
    trails = []
    if os.path.exists(trails_file):
        with open(trails_file) as f:
            trails = json.load(f)
        print(f"  Loaded {len(trails)} existing trails")

    # Roads file
    roads_file = os.path.join("data", f"roads_{name}.json")
    roads = []
    if os.path.exists(roads_file):
        with open(roads_file) as f:
            roads = json.load(f)
        print(f"  Loaded {len(roads)} existing roads")

    # Forbidden areas file
    forbidden_file = os.path.join("data", f"forbidden_{name}.json")
    forbidden_areas = []
    if os.path.exists(forbidden_file):
        with open(forbidden_file) as f:
            forbidden_areas = json.load(f)
        print(f"  Loaded {len(forbidden_areas)} existing forbidden areas")

    # Load U-Net predictions if provided
    unet_pred = None
    unet_layers = None
    unet_corrections_file = None
    unet_corrections = {}

    if args.unet:
        if not os.path.exists(args.unet):
            print(f"Error: U-Net prediction file not found: {args.unet}")
            sys.exit(1)
        print(f"Loading U-Net predictions: {args.unet}")
        unet_pred = np.load(args.unet)
        print(f"  U-Net prediction shape: {unet_pred.shape}")
        if unet_pred.shape != (h, w):
            print(f"  WARNING: U-Net prediction shape {unet_pred.shape} "
                  f"does not match map size ({h}, {w})")

        print("Generating U-Net transparent layers...")
        t0 = time.time()
        unet_layers = generate_unet_layers(unet_pred)
        print(f"  {len(unet_layers)} U-Net layers in {time.time()-t0:.2f}s")

        # U-Net corrections file
        unet_corrections_file = os.path.join(
            "data", f"unet_corrections_{name}.json")
        if os.path.exists(unet_corrections_file):
            with open(unet_corrections_file) as f:
                unet_corrections = json.load(f)
            print(f"  Loaded {len(unet_corrections)} existing U-Net corrections")

    # Set up handler
    InspectHandler.img_array = img_array
    InspectHandler.result = result
    InspectHandler.type_names = type_names
    InspectHandler.layers = layers
    InspectHandler.hue = hue
    InspectHandler.sat = sat
    InspectHandler.val = val
    InspectHandler.corrections_file = corrections_file
    InspectHandler.corrections = corrections
    InspectHandler.trails_file = trails_file
    InspectHandler.trails = trails
    InspectHandler.roads_file = roads_file
    InspectHandler.roads = roads
    InspectHandler.forbidden_file = forbidden_file
    InspectHandler.forbidden_areas = forbidden_areas
    InspectHandler.map_name = name
    InspectHandler.unet_pred = unet_pred
    InspectHandler.unet_layers = unet_layers
    InspectHandler.unet_corrections_file = unet_corrections_file
    InspectHandler.unet_corrections = unet_corrections

    # Start server
    class ReusableHTTPServer(http.server.HTTPServer):
        allow_reuse_address = True
    server = ReusableHTTPServer(("127.0.0.1", args.port), InspectHandler)
    url = f"http://localhost:{args.port}"
    print(f"\nServer running at {url}")
    print("  Click pixels to inspect, set corrections")
    print("  Keyboard: F = fit to view, 0 = hide map, 1 = show map, T = trail mode")
    print("  R = road mode, P = forbidden area mode, M = toggle markings")
    if unet_pred is not None:
        print("  U = toggle U-Net layers, H = toggle HSV layers")
    print("  Press Ctrl+C to stop\n")

    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()
