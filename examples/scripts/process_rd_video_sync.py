#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Process an E3 SRS trace + ground-truth labels into an annotated video and snapshots.

Reads a .trace file (E3 replay format), syncs each processing window to a video
frame, overlays the camera-derived ground-truth labels, and produces:

  * An annotated side-by-side mp4 (video | RD heatmap with GT markers).
  * N snapshot npz files for the companion notebook (rd_video_sync.ipynb),
    picked at the windows that actually hold labeled targets, preferring
    those with a tracked RD peak, while still spanning the whole run, so a
    snapshot rarely lands on an empty stretch.

Ranges are presented in the config's ``range_mode``, monostatic equivalent
``(R_TX + R_RX) / 2`` by default. The labels are published as bistatic path
length and are halved on the way in; the convention is recorded in each
snapshot as ``range_mode``.

Only the stretch of the run the video actually covers is emitted: windows whose
nearest video frame is not contemporaneous are dropped, since the frame lookup
would otherwise freeze on the first or last frame
(``--keep-unsynced-windows`` opts out). Tracks are labeled ``Person A`` /
``Person B`` / ``Car`` rather than by raw tracker id, and those names are
stored per snapshot in ``gt_name`` / ``yolo_name``.

The RD chain is the SRS-LS despread of the live ISAC dApp followed by its
correction chain, a window-median timing-advance ramp from ``SrsUe.toa_us`` and
the antenna-pooled (common-mode) band-xcorr inter-slot phase correction, after
which the per-antenna RD maps are combined into one by their power sum, as in
the live visualizer's combined view. The UE is selected as the live dApp does
(``srs.select_start_sym`` with the despread comb offset and cyclic shift).
Corrections and range-Doppler both call :mod:`aerial_isac.sensing.torch_ops` (same
primitives as the dApp); only ``.trace`` I/O still comes from
``aerial_isac.pipeline.e3_trace``. Window size, stride, the slow-time and range
tapers, and ``range_max_m`` all come from the config JSON.

Video sync is by timestamp. The dataset's ``targets.jsonl`` and
``video_sync_pov*.json`` both give times in seconds from the trace's first
record, with the camera clock offset already applied, so each window takes the
frame nearest to its own time on that clock.

The script does NOT re-implement any GT compensation or peak tracking. All
range-offset correction, velocity estimation, and Kalman filtering are already
baked into the labels passed via --gt-labels. Those must carry the bistatic
``range_m`` / ``velocity_mps`` of one UE-to-O-RU link, which the dataset
publishes for run 001, its one-UE run.

On the ``--trace`` path every window is also run through the CFAR detection
stage, :func:`aerial_isac.pipeline.detection.detect_observations`, on the clutter-suppressed
map over the whole delay period rather than the cropped view. The observations
inside the view are drawn on the video and stored in each snapshot.
``--no-detect`` skips all of that.

Example
-------
  RUN=<DATASET>/data/aerial-isac-srs-iq-001

  python examples/scripts/process_rd_video_sync.py \\
    --trace        $RUN/srs_iq.trace \\
    --gt-labels    $RUN/targets.jsonl \\
    --video-sync   $RUN/video_sync_pov1.json \\
    --video        $RUN/video_pov1.mp4 \\
    --image-labels $RUN/image_labels_pov1.json \\
    --config       examples/ota/dapp-001-trace-replay.json \\
    --out-dir    rd_snapshots \\
    --video-out  annotated.mp4 \\
    --n-snapshots 25
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np

from aerial_isac.pipeline.e3_trace import TraceReader

# ── SDK imports ───────────────────────────────────────────────────────────────
from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.corrections import Corrections
from aerial_isac.sensing.geometry import normalize_range_mode, range_mode_scale
from aerial_isac.sensing.srs_pilot import GRID_SC, build_srs_sequence

# Gutters keeping the composited panels of the annotated video apart: between
# the video and the RD heatmap, and between that row and the strip. They take
# the page colour so they read as margins around the panels.
PANEL_GAP_PX = 14
ROW_GAP_PX = 10
# Left margin, matching the RD panel's right gutter so the row is inset evenly.
EDGE_MARGIN_PX = 10

# Page palette for the axis gutters, strip and margins. The heatmap, the photo
# and the overlay markers are unaffected; only the surrounding page flips.
_THEMES = {
    'light': {'bg': (255, 255, 255), 'ink': (0, 0, 0),
              'mpl_bg': 'white', 'mpl_ink': 'black', 'mpl_key': '0.4'},
    'dark':  {'bg': (18, 18, 18), 'ink': (235, 235, 235),
              'mpl_bg': '#121212', 'mpl_ink': '#ebebeb', 'mpl_key': '0.75'},
}
THEME = _THEMES['light']
GAP_BGR = THEME['bg']
_RD_AXIS_BG = THEME['bg']
_RD_AXIS_BGR = THEME['ink']


def set_theme(name: str) -> None:
    """Select the page palette; rebinds the module-level colour constants."""
    global THEME, GAP_BGR, _RD_AXIS_BG, _RD_AXIS_BGR
    THEME = _THEMES[name]
    GAP_BGR = THEME['bg']
    _RD_AXIS_BG = THEME['bg']
    _RD_AXIS_BGR = THEME['ink']

# Text and its paddings scale together: the assets are viewed near 900 px wide,
# so the ink has to survive that downscale.
TEXT_SCALE = 1.5
_TICK_FONT = 0.36 * TEXT_SCALE
_AXIS_FONT = 0.42 * TEXT_SCALE
_LABEL_FONT = 0.45 * TEXT_SCALE
_STRIP_FONT = 8.0 * TEXT_SCALE
_STRIP_TITLE_FONT = 9.0 * TEXT_SCALE


def _sc(px: float) -> int:
    """Pixel offset scaled with the text."""
    return int(round(px * TEXT_SCALE))

# A window counts as synced when its matched video frame is within this many
# frame periods; a genuine match is at most half a period away, and beyond the
# ends of the video the lookup error grows without bound.
VIDEO_SYNC_TOL_FRAMES = 1.5


class WindowRecord(NamedTuple):
    """One RD window, carried from the compute pass to the outputs.

    ``index`` is the window's position in the full run, kept so a trimmed or
    reordered set of snapshots still names itself after the original windows.
    """
    index: int
    time_s: float
    rd_svd2: np.ndarray                 # float16 [D, R]
    rd_raw: np.ndarray | None           # float16 [D, R], absent on old exports
    gt_objects: list
    frame_number: int | None
    observations: np.ndarray | None = None
    """CFAR observations inside the plotted view, ``[n, 3]`` rows of (range in
    the run's ``range_mode``, velocity [m/s], linear SNR), strongest first;
    ``None`` where detection was not run."""

# Okabe–Ito qualitative palette: hues chosen to stay mutually distinct under
# deuteranopia, protanopia and tritanopia, and to keep separate luminances so
# they survive greyscale too. Never pair red with green here.
_VERMILLION, _BLUE, _BLUISH_GREEN = '#d55e00', '#0072b2', '#009e73'
_ORANGE, _SKY_BLUE, _YELLOW, _PURPLE = '#e69f00', '#56b4e9', '#f0e442', '#cc79a7'

# Colors for the second and later tracks of one class, so ``Person B`` is a
# different hue from ``Person A`` rather than a dimmer copy of it, since a lightness
# twin is exactly what color-blind viewers cannot separate.
_EXTRA_TRACK_HEX = (_BLUISH_GREEN, _YELLOW, _SKY_BLUE, _PURPLE, _ORANGE)


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """``'#d55e00'`` → ``(0, 94, 213)`` for OpenCV."""
    h = hex_color.lstrip('#')
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


# Per-class overlay styling. hex: matplotlib color; bgr: OpenCV BGR;
# glyph: hollow marker shape, a redundant non-color channel for the class.
_CLASS_STYLE = {
    'person': {'hex': _VERMILLION,   'glyph': 'circle',  'name': 'person'},
    'car':    {'hex': _BLUE,         'glyph': 'square',  'name': 'car'},
    'ue':     {'hex': _BLUISH_GREEN, 'glyph': 'diamond', 'name': 'ue'},
}
_CLASS_STYLE_DEFAULT = {'hex': _PURPLE, 'glyph': 'triangle', 'name': 'obj'}
_RIM_BGR = (24, 24, 24)     # dark rim drawn under every overlay marker
_OBS_BGR = (255, 255, 255)  # CFAR observations: white, so no track's hue is reused
for _st in (*_CLASS_STYLE.values(), _CLASS_STYLE_DEFAULT):
    _st['bgr'] = _hex_to_bgr(_st['hex'])


def _class_style(class_name) -> dict:
    """Return ``{hex, bgr, glyph, name}`` for a class name string."""
    key = str(class_name or '').lower().strip()
    return _CLASS_STYLE.get(key, _CLASS_STYLE_DEFAULT)


def _class_title(class_name) -> str:
    """``person`` → ``Person``."""
    name = _class_style(class_name)['name']
    return name[:1].upper() + name[1:]


def _track_id(value) -> int:
    """Track id as int; a missing or null id becomes -1."""
    return int(value) if value is not None else -1


def build_track_names(gt_list: list[dict],
                      label_objects: dict[int, list[dict]] | None = None
                      ) -> dict[tuple[str, int], str]:
    """Map ``(class, track_id)`` to a readable name like ``Person A``.

    The raw ``track_id`` is a YOLO tracker counter that means nothing to a
    reader: run 1 has ``person 7`` and ``person 11`` with no 1..6 in sight.
    Tracks are lettered per class in order of first appearance instead, and a
    class with a single track keeps its bare name (``Car``).
    """
    seen: dict[str, list[int]] = {}

    def _note(class_name, track_id) -> None:
        if track_id is None:
            return
        seen.setdefault(_class_style(class_name)['name'], []).append(int(track_id))

    for entry in gt_list:
        for obj in (entry.get('objects') or []):
            _note(obj.get('class_name'), obj.get('track_id'))
    for frame_number in sorted(label_objects or {}):
        for obj in label_objects[frame_number]:
            _note(obj.get('class_name'), obj.get('track_id'))

    names: dict[tuple[str, int], str] = {}
    for cls, ids in seen.items():
        ordered = list(dict.fromkeys(ids))       # first appearance, deduped
        title = cls[:1].upper() + cls[1:]
        for i, tid in enumerate(ordered):
            if len(ordered) == 1:
                names[(cls, tid)] = title
            elif i < 26:
                names[(cls, tid)] = f'{title} {chr(ord("A") + i)}'
            else:
                names[(cls, tid)] = f'{title} {tid}'
    return names


def track_name(track_names: dict[tuple[str, int], str] | None,
               class_name, track_id) -> str:
    """Readable name for one track, falling back to ``Person 7`` then ``Person``."""
    cls = _class_style(class_name)['name']
    if track_id is not None:
        name = (track_names or {}).get((cls, int(track_id)))
        if name:
            return name
    title = _class_title(class_name)
    if track_id is None or int(track_id) < 0:
        return title
    return f'{title} {int(track_id)}'


def track_style(track_names: dict[tuple[str, int], str] | None,
                class_name, track_id) -> dict:
    """Return ``{hex, bgr, glyph, name}`` for one track.

    The class fixes the glyph and the first track's color; later tracks of the
    same class take their own hue from ``_EXTRA_TRACK_HEX``. The rank comes from
    the readable name (``Person B`` → 1), so every overlay that already resolves
    a name lands on the same color without extra bookkeeping.
    """
    st = dict(_class_style(class_name))
    tail = track_name(track_names, class_name, track_id).rsplit(' ', 1)[-1]
    rank = ord(tail) - ord('A') if len(tail) == 1 and tail.isalpha() else 0
    if rank > 0:
        st['hex'] = _EXTRA_TRACK_HEX[(rank - 1) % len(_EXTRA_TRACK_HEX)]
        st['bgr'] = _hex_to_bgr(st['hex'])
    return st


def _draw_class_glyph(img: np.ndarray, xy: tuple[int, int], glyph: str,
                      bgr: tuple[int, int, int], size: int = 10,
                      thickness: int = 2, rim: bool = True) -> None:
    """Draw a hollow marker at ``xy`` (OpenCV pixel coords) with a dark rim.

    The rim carries the contrast, so the marker stays visible over both the
    photo and the viridis heatmap and the color is free to carry identity
    alone. Shape encodes the class, a channel that survives color blindness.
    Pass ``rim=False`` for small swatches already sitting on a dark box.
    """
    x, y = int(xy[0]), int(xy[1])
    passes = [(_RIM_BGR, thickness + 2)] if rim else []
    for color, tk in passes + [(bgr, thickness)]:
        if glyph == 'circle':
            cv2.circle(img, (x, y), size, color, tk, lineType=cv2.LINE_AA)
        elif glyph == 'square':
            cv2.rectangle(img, (x - size, y - size), (x + size, y + size),
                          color, tk, lineType=cv2.LINE_AA)
        else:
            marker = {'diamond': cv2.MARKER_DIAMOND,
                      'cross': cv2.MARKER_TILTED_CROSS,
                      }.get(glyph, cv2.MARKER_TRIANGLE_UP)
            cv2.drawMarker(img, (x, y), color, marker, markerSize=size * 2,
                           thickness=tk, line_type=cv2.LINE_AA)


def _put_label_outlined(img: np.ndarray, text: str, org: tuple[int, int],
                        bgr: tuple[int, int, int], scale: float = _LABEL_FONT,
                        thickness: int = 1) -> None:
    """Draw text in ``bgr`` over a darkened chip, legible on any background.

    A stroked outline was tried first and read badly: at this font size a
    ``thickness + 2`` black stroke leaves only a one-pixel colored core inside
    a fat dark edge, so every glyph looked like a color label with a black
    label behind it. Darkening the box behind the text instead keeps the glyphs
    at full color over both the photo and the heatmap.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x, y = int(org[0]), int(org[1])
    pad = _sc(3)
    x0, y0 = max(x - pad, 0), max(y - th - pad, 0)
    x1 = min(x + tw + pad, img.shape[1])
    y1 = min(y + base + pad, img.shape[0])
    if x1 > x0 and y1 > y0:
        roi = img[y0:y1, x0:x1]
        roi //= 4
    cv2.putText(img, text, (x, y), font, scale, bgr, thickness, cv2.LINE_AA)


# Viridis LUT [256, 3] uint8 BGR, built once from matplotlib, then matplotlib
# is no longer needed in the hot path.
def _build_viridis_lut() -> np.ndarray:
    import matplotlib.pyplot as _plt
    lut_rgb = (_plt.get_cmap('viridis')(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    return lut_rgb[:, ::-1]   # RGB → BGR

_VIRIDIS_LUT: np.ndarray = _build_viridis_lut()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trace', default=None,
                   help='E3 SRS replay trace (.trace); not needed when '
                        '--rd-windows is used. RD maps get the dApp correction '
                        'chain (window-median TA + common-mode inter-slot '
                        'phase) and are antenna-combined per --ant-combine.')
    p.add_argument('--rd-windows', default=None,
                   help='Pre-computed corrected RD maps (npz with rd_maps, '
                        'window_time_s in seconds from the trace\'s first '
                        'record, range_axis_m, velocity_axis_mps). When '
                        'provided, skips trace-based IQ recomputation entirely. '
                        'Its bistatic range axis is rescaled and cropped to the '
                        'config range_mode / range_max_m.')
    p.add_argument('--gt-labels', required=True,
                   help='Ground-truth samples, one JSON row per target and '
                        'label time (the dataset targets.jsonl)')
    p.add_argument('--video-sync', required=True,
                   help='Video frame times on the trace clock (the dataset '
                        'video_sync_pov1.json)')
    p.add_argument('--video', required=True,
                   help='Blurred video file (.mp4 / .MOV)')
    p.add_argument('--image-labels', default=None,
                   help='Optional per-frame camera labels in pixel coordinates '
                        '(the dataset image_labels_pov1.json). When provided, '
                        'per-class markers are drawn on the video panel at each '
                        'object image_xy.')
    p.add_argument('--config', default=None,
                   help='JSON with an application.isac_rd block (the dApp '
                        'app_config.json layout) overriding the DSP defaults; '
                        'examples/ota/dapp-001-trace-replay.json is the one for an OTA capture. '
                        'Defaults to the published OTA run values if omitted')
    p.add_argument('--out-dir', default='rd_snapshots',
                   help='Output directory for snapshot npz files (default: rd_snapshots)')
    p.add_argument('--video-out', default=None,
                   help='Path for the annotated output video (optional)')
    p.add_argument('--n-snapshots', type=int, default=20,
                   help='Number of snapshots to save (default: 20). Windows '
                        'are picked where GT targets (and tracked RD peaks) '
                        'are present, spread across the run.')
    p.add_argument('--video-fps', type=float, default=None,
                   help='Frames per second for the annotated output video. '
                        'One frame is rendered per RD window; the default '
                        'plays them back at the RD frame rate, so the video '
                        'runs in real time. Lower it for a slow-motion pass.')
    p.add_argument('--theme', choices=tuple(_THEMES), default='light',
                   help='Page palette of the annotated video: axis gutters, '
                        'tracking strip and margins (default: light).')
    p.add_argument('--keep-unsynced-windows', action='store_true',
                   help='Keep windows recorded outside the video. By default '
                        'they are dropped, since the frame lookup would freeze '
                        'on the first or last frame there.')
    p.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto',
                   help='Compute device for RD pipeline (default: auto)')
    p.add_argument('--ant-combine',
                   choices=('power_sum', 'antenna0'),
                   default=None,
                   help='Antenna combine for the --trace path (default: '
                        '"power_sum", sqrt(sum_a |RD_a|^2), the live '
                        'visualizer\'s combined view; "antenna0" is its first '
                        'per-antenna panel).')
    p.add_argument('--select-start-sym', type=int, default=None,
                   help='SRS start symbol of the UE to process, as the live '
                        'dApp\'s srs.select_start_sym (default: from config, '
                        '-1, which locks onto the first UE on the despread '
                        'comb and cyclic shift and follows it by RNTI).')
    p.add_argument('--range-window',
                   choices=('none', 'hann', 'hamming', 'blackman',
                            'kaiser6', 'kaiser12'),
                   default=None,
                   help='Frequency-domain (range) taper on the SRS comb tones '
                        'for the --trace path (default: from config, "hann", '
                        'matching the live dApp).')
    # SRS pilot overrides (read from app_config if provided)
    p.add_argument('--detect', action=argparse.BooleanOptionalAction, default=True,
                   help="run CFAR detection on every window (--trace path "
                        "only); --no-detect skips it")
    p.add_argument(
        "--cfar-method",
        choices=("ca", "os"),
        default=None,
        help="threshold each cell against its training window's mean (ca) or "
        "against its training cell of rank --os-rank (os), which strong "
        "interference in the window does not raise "
        "(default: aerial_isac.pipeline.detection.CfarConfig)",
    )
    p.add_argument(
        "--os-rank",
        type=float,
        default=None,
        help="rank of the training cell the os method thresholds against, as a "
        "fraction of the training cells in (0, 1] "
        "(default: aerial_isac.pipeline.detection.CfarConfig)",
    )
    p.add_argument('--pfa', type=float, default=None,
                   help='CFAR per-cell probability of false alarm '
                        '(default: aerial_isac.pipeline.detection.CfarConfig)')
    p.add_argument('--grouping', choices=('local_maximum', 'connected_components'),
                   default=None,
                   help='how the CFAR detections of one target are reduced to '
                        'one peak (default: aerial_isac.pipeline.detection.CfarConfig)')
    p.add_argument('--srs-config-idx', type=int, default=None)
    p.add_argument('--srs-sequence-id', type=int, default=None)
    p.add_argument('--srs-comb-size', type=int, default=None)
    p.add_argument('--srs-comb-offset', type=int, default=None)
    p.add_argument('--srs-cyclic-shift', type=int, default=None)
    p.add_argument('--srs-band-start-sc', type=int, default=None)
    p.add_argument('--srs-n-sym-buf', type=int, default=None)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Config helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_dsp_config(config_path: str | None, args: argparse.Namespace) -> dict:
    """Return a flat dict of DSP parameters, merging JSON config + CLI overrides."""
    # Defaults for the published OTA run (match app_config.json isac-dapp-001)
    cfg = {
        'carrier_freq_hz':       3.624990e9,
        'subcarrier_spacing_hz': 30_000.0,
        'slot_rate_hz':          400.0,
        'window_size':           40,
        'window_stride':         20,
        'fft_size_delay':        8192,
        'fft_size_doppler':      512,
        'svd_num_clutter':       2,
        'slow_time_window':      'blackman',
        'range_window':          'hann',
        'range_max_m':           40.0,
        'range_mode':            'monostatic',
        'bistatic_angle_deg':    0.0,
        'n_ant':                 4,
        'corrections':               Corrections(ta_mode='window_median'),
        # Antenna combine for the exported single RD map: the power sum the live
        # visualizer's combined view shows.
        'ant_combine':               'power_sum',
        # UE selection, as srs.select_start_sym of the live dApp
        'select_start_sym':   -1,
        # SRS pilot
        'srs_config_idx':     61,
        'srs_sequence_id':    40,
        'srs_comb_size':       2,
        'srs_comb_offset':     0,
        'srs_cyclic_shift':    0,
        'srs_band_start_sc':   0,
        'srs_n_sym_buf':       6,
    }
    if config_path is not None:
        with open(config_path) as f:
            raw = json.load(f)
        rd = raw.get('application', {}).get('isac_rd', {})
        srs = rd.get('srs', {})
        seq = srs.get('seq', {})
        cfg.update({
            'carrier_freq_hz':       float(rd.get('carrier_freq_hz', cfg['carrier_freq_hz'])),
            'subcarrier_spacing_hz': float(rd.get('subcarrier_spacing_hz',
                                                  cfg['subcarrier_spacing_hz'])),
            'slot_rate_hz':          float(rd.get('slot_rate_hz', cfg['slot_rate_hz'])),
            'window_size':           int(rd.get('window_size', cfg['window_size'])),
            'window_stride':         int(rd.get('window_stride', cfg['window_stride'])),
            'fft_size_delay':        int(rd.get('fft_size_delay', cfg['fft_size_delay'])),
            'fft_size_doppler':      int(rd.get('fft_size_doppler', cfg['fft_size_doppler'])),
            'svd_num_clutter':       int(rd.get('svd_num_clutter', cfg['svd_num_clutter'])),
            'slow_time_window':      str(rd.get('slow_time_window', cfg['slow_time_window'])),
            'range_window':          str(rd.get('range_window', cfg['range_window'])),
            'range_max_m':           float(rd.get('range_max_m', cfg['range_max_m'])),
            'range_mode':            str(rd.get('range_mode', cfg['range_mode'])),
            'bistatic_angle_deg':    float(rd.get('bistatic_angle_deg', cfg['bistatic_angle_deg'])),
            'n_ant':                 int(rd.get('n_ant', cfg['n_ant'])),
            'select_start_sym':      int(srs.get('select_start_sym', cfg['select_start_sym'])),
            'corrections':           Corrections.from_dict(rd.get('corrections', {}),
                                                           base=cfg['corrections']),
            'srs_config_idx':        int(seq.get('config_idx', cfg['srs_config_idx'])),
            'srs_sequence_id':       int(seq.get('sequence_id', cfg['srs_sequence_id'])),
            'srs_comb_size':         int(seq.get('comb_size', cfg['srs_comb_size'])),
            'srs_comb_offset':       int(seq.get('comb_offset', cfg['srs_comb_offset'])),
            'srs_cyclic_shift':      int(seq.get('cyclic_shift', cfg['srs_cyclic_shift'])),
            'srs_band_start_sc':     int(seq.get('band_start_sc', cfg['srs_band_start_sc'])),
            'srs_n_sym_buf':         int(srs.get('n_sym_buf', cfg['srs_n_sym_buf'])),
        })
        if cfg['corrections'].phase_mode == 'ref_tap':
            raise ValueError("isac_rd does not support corrections.phase.mode 'ref_tap'")
    # CLI overrides: apply only the ones the user actually passed (default None),
    # so they don't clobber JSON --config values.
    cli_map = {
        'srs_config_idx':    args.srs_config_idx,
        'srs_sequence_id':   args.srs_sequence_id,
        'srs_comb_size':     args.srs_comb_size,
        'srs_comb_offset':   args.srs_comb_offset,
        'srs_cyclic_shift':  args.srs_cyclic_shift,
        'srs_band_start_sc': args.srs_band_start_sc,
        'srs_n_sym_buf':     args.srs_n_sym_buf,
    }
    cfg.update({k: v for k, v in cli_map.items() if v is not None})
    if getattr(args, 'ant_combine', None) is not None:
        cfg['ant_combine'] = str(args.ant_combine)
    if getattr(args, 'select_start_sym', None) is not None:
        cfg['select_start_sym'] = int(args.select_start_sym)
    if getattr(args, 'range_window', None) is not None:
        cfg['range_window'] = str(args.range_window)
    return cfg


def range_mode_desc(range_mode: str) -> str:
    """Human-readable description of the range convention in force."""
    if normalize_range_mode(range_mode) == 'monostatic':
        return 'monostatic-equivalent (R_TX+R_RX)/2'
    return 'bistatic path length (R_TX+R_RX)'


def build_rd_axes(cfg: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (range_axis_m, velocity_axis_mps, n_range)."""
    from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes
    axes = compute_srs_rd_axes(
        cfg['fft_size_delay'], cfg['fft_size_doppler'],
        cfg['subcarrier_spacing_hz'], cfg['srs_comb_size'],
        cfg['slot_rate_hz'], SPEED_OF_LIGHT / cfg['carrier_freq_hz'],
        range_mode=cfg['range_mode'],
        bistatic_angle_deg=cfg['bistatic_angle_deg'],
        range_max_m=cfg['range_max_m'],
    )
    n_range = axes['n_range']
    return (axes['range_bins'][:n_range].astype(np.float32),
            axes['velocity_bins'].astype(np.float32), n_range)


# ─────────────────────────────────────────────────────────────────────────────
# Data loaders
# ─────────────────────────────────────────────────────────────────────────────

GT_KEYS = ('range_m', 'velocity_mps', 'track_peak_range_m', 'track_peak_velocity_mps',
           'confidence')


def load_gt_labels(path: str, range_scale: float = 1.0) -> list[dict]:
    """Load the dataset ``targets.jsonl``; return its rows grouped by label time.

    Returns ``[{window_time_s, objects}]`` sorted by time, in seconds from the
    trace's first record. Each object takes ``class_name`` and ``track_id`` from
    its trajectory name (``person_11_pass_2`` is person track 11, the id the
    image labels use) plus the row's :data:`GT_KEYS`.

    ``range_m`` / ``track_peak_range_m`` are bistatic path lengths
    (``R_TX + R_RX``), the convention the labels are published in, and the
    overlay draws them straight onto the range axis. ``range_scale`` converts
    them to the axis convention in use, 0.5 for a monostatic-equivalent axis,
    where the labels would otherwise sit at twice their true range.
    """
    by_time: dict[float, list[dict]] = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            class_name, track_id = row['target'].split('_')[:2]
            obj = {'class_name': class_name, 'track_id': int(track_id)}
            obj.update((key, row[key]) for key in GT_KEYS if key in row)
            for key in ('range_m', 'track_peak_range_m'):
                if obj.get(key) is not None:
                    obj[key] = float(obj[key]) * range_scale
            by_time.setdefault(float(row['time_s']), []).append(obj)
    return [{'window_time_s': t, 'objects': objs} for t, objs in sorted(by_time.items())]


def gt_match_gate_s(gt_list: list[dict], frame_dt_s: float) -> float:
    """Half the GT window spacing, never below half the RD frame step.

    The labels are published on their own stride (0.125 s), so gating
    on the RD stride alone would leave frames unlabeled wherever the RD runs
    finer than the labels. Gating on the label spacing instead reuses the
    nearest label across the frames in between; the median ignores the long gaps
    where a window has no objects.
    """
    times = [e['window_time_s'] for e in gt_list if 'window_time_s' in e]
    if len(times) < 2:
        return 0.5 * frame_dt_s
    return 0.5 * max(float(np.median(np.diff(sorted(times)))), frame_dt_s)


def load_image_labels(path: str | None) -> dict[int, list[dict]]:
    """Load camera pixel coordinates from a per-frame image-label JSON.

    Returns ``{frame_number: [{class_id, class_name, track_id, image_xy}, ...]}``
    from the dataset ``image_labels_pov1.json``. Empty dict when ``path`` is None or
    the file is missing/empty. Matched directly against the sync map
    ``frame_number``, with no offset.
    """
    if path is None:
        return {}
    with open(path) as f:
        doc = json.load(f)
    out: dict[int, list[dict]] = {}
    for entry in doc.get('labels', []):
        fn = entry.get('frame_number')
        if fn is None:
            continue
        fn = int(fn)
        objs: list[dict] = []
        for ob in (entry.get('objects') or []):
            ic = ob.get('image_xy')
            if ic is None:
                continue
            xy = np.asarray(ic, dtype=np.float64).ravel()[:2]
            if xy.size != 2 or not np.all(np.isfinite(xy)):
                continue
            tid = ob.get('track_id')
            objs.append({
                'class_id': (int(ob['class_id']) if ob.get('class_id') is not None else -1),
                'class_name': str(ob.get('class_name') or ''),
                'track_id': (int(tid) if tid is not None else -1),
                'image_xy': [float(xy[0]), float(xy[1])],
            })
        if objs:
            out[fn] = objs
    return out


def _nearest_gt(gt_list: list[dict], ts_s: float, max_gap_s: float = 2.0) -> list[dict]:
    """Return the objects list from the nearest GT entry (by timestamp)."""
    if not gt_list:
        return []
    times = [e['window_time_s'] for e in gt_list]
    idx = bisect.bisect_left(times, ts_s)
    best = None
    best_dt = float('inf')
    for i in (idx - 1, idx):
        if 0 <= i < len(gt_list):
            dt = abs(times[i] - ts_s)
            if dt < best_dt:
                best_dt = dt
                best = gt_list[i]
    if best is None or best_dt > max_gap_s:
        return []
    return best.get('objects', [])


def load_video_sync(path: str) -> tuple[list[float], list[int]]:
    """Return the sync map's frame times [s] and frame numbers, sorted by time.

    ``time_s`` in the dataset's ``video_sync_pov*.json`` is on the trace clock,
    seconds from its first record, the same clock as the labels.
    """
    with open(path) as f:
        frames = json.load(f)['frames']
    pairs = sorted((float(fr['time_s']), int(fr['frame_number'])) for fr in frames)
    return [p[0] for p in pairs], [p[1] for p in pairs]


def nearest_frame_number(frame_times_s: list[float], fn_list: list[int],
                         query_s: float) -> int | None:
    """Return the video frame_number nearest to query_s, or None if list empty."""
    if not frame_times_s:
        return None
    idx = bisect.bisect_left(frame_times_s, query_s)
    best = None
    best_dt = float('inf')
    for i in (idx - 1, idx):
        if 0 <= i < len(frame_times_s):
            dt = abs(frame_times_s[i] - query_s)
            if dt < best_dt:
                best_dt = dt
                best = fn_list[i]
    return best


def trim_to_video(windows: list[WindowRecord],
                  frame_times_s: list[float], fn_list: list[int],
                  tol_s: float | None = None) -> list[WindowRecord]:
    """Drop windows whose matched video frame is not actually contemporaneous.

    The frame lookup always returns *some* frame, so a window recorded before
    the camera started or after it stopped silently gets the first or last
    frame and the annotated video freezes on it. Those windows are cut here, as
    are any that fall in a gap in the video, leaving only the stretch of the
    trace that the video really covers.

    ``tol_s`` defaults to :data:`VIDEO_SYNC_TOL_FRAMES` video frame periods.
    """
    if tol_s is None:
        frame_dt_s = (float(np.median(np.diff(frame_times_s)))
                      if len(frame_times_s) > 1 else 0.0)
        tol_s = VIDEO_SYNC_TOL_FRAMES * max(frame_dt_s, 1e-3)
    fn_to_t_s = dict(zip(fn_list, frame_times_s, strict=True))
    kept = []
    for rec in windows:
        if rec.frame_number is None:
            continue
        frame_t_s = fn_to_t_s.get(int(rec.frame_number))
        if frame_t_s is None:
            continue
        if abs(rec.time_s - frame_t_s) <= tol_s:
            kept.append(rec)
    return kept


def report_video_trim(windows: list[WindowRecord],
                      frame_times_s: list[float], fn_list: list[int],
                      keep_unsynced: bool = False) -> list[WindowRecord]:
    """Apply :func:`trim_to_video` and say what it did."""
    if keep_unsynced:
        print('Keeping windows with no video coverage (--keep-unsynced-windows)')
        return windows
    kept = trim_to_video(windows, frame_times_s, fn_list)
    dropped = len(windows) - len(kept)
    if dropped and kept:
        span = kept[-1].time_s - kept[0].time_s
        print(f'Video coverage: kept {len(kept)}/{len(windows)} windows '
              f'(windows {kept[0].index}–{kept[-1].index}, {span:.1f} s); '
              f'dropped {dropped} outside the video')
    elif dropped:
        print(f'Video coverage: dropped all {dropped} windows', file=sys.stderr)
    else:
        print(f'Video coverage: all {len(windows)} windows are in sync')
    return kept


# ─────────────────────────────────────────────────────────────────────────────
# SRS despread
# ─────────────────────────────────────────────────────────────────────────────

def despread(iq_bytes: bytes, n_rx: int, n_sym_buf: int,
             x_conj: np.ndarray, sc_on: np.ndarray, sym: int) -> np.ndarray:
    """fp16 IQ blob → complex64 [n_rx, M_sc] LS channel estimate of symbol row ``sym``.

    Delegates to :mod:`aerial_isac.sensing.srs_pilot` (shared with the live dApp).
    """
    from aerial_isac.sensing.srs_pilot import despread_srs_grid, unpack_srs_iq_fp16
    grid = unpack_srs_iq_fp16(iq_bytes, n_rx, n_sym_buf, GRID_SC)
    H, _ = despread_srs_grid(grid, x_conj, sc_on, sym=sym)
    return H


RELOCK_AFTER_MISSES = 400
"""SRS slots without the locked UE before auto selection re-locks, as in
``isac_app.cpp``: about 1 s at a 2.5 ms SRS period."""


class UeSelector:
    """Picks a slot's UE by the rule of the live dApp's ``isac_app.cpp``.

    Only UEs on the despread comb offset and cyclic shift are candidates. With
    ``select_start_sym >= 0`` the slot's UE is the one candidate on that start
    symbol, and a slot with none or several is skipped. With ``-1`` the first
    candidate is locked and followed by RNTI; slots without it are skipped, and
    the lock moves after :data:`RELOCK_AFTER_MISSES` of them.
    """

    def __init__(self, cfg: dict):
        self.start_sym = int(cfg['select_start_sym'])
        self.comb_offset = int(cfg['srs_comb_offset'])
        self.cyclic_shift = int(cfg['srs_cyclic_shift'])
        self.locked_rnti: int | None = None
        self.n_missed = 0

    def __call__(self, ues):
        candidates = [u for u in ues if u.comb_offset == self.comb_offset
                      and u.cyclic_shift == self.cyclic_shift]
        if self.start_sym >= 0:
            on_sym = [u for u in candidates if u.start_sym == self.start_sym]
            return on_sym[0] if len(on_sym) == 1 else None
        ue = next((u for u in candidates if u.rnti == self.locked_rnti), None)
        if ue is None:
            if self.locked_rnti is not None:
                self.n_missed += 1
                if self.n_missed < RELOCK_AFTER_MISSES:
                    return None
            if not candidates:
                return None
            ue = candidates[0]
            self.locked_rnti = ue.rnti
        self.n_missed = 0
        return ue


# ─────────────────────────────────────────────────────────────────────────────
# RD computation
# ─────────────────────────────────────────────────────────────────────────────

def correct_window(win: np.ndarray, ta_us: np.ndarray | None,
                   cfg: dict, device):
    """Apply the TA + inter-slot phase corrections of the live ISAC chain.

    ``win`` is complex64 ``[W, n_rx, M_sc]``; ``cfg['corrections']`` selects the
    corrections, as the dApp's ``corrections`` block does.

    The window is uploaded to ``device`` here and both corrections run through
    the shared torch primitives the dApp uses, so the result stays on the GPU
    all the way into :func:`compute_window_rd`.

    Returns
    -------
    torch.Tensor, complex64 ``[W, n_rx, M_sc]`` on ``device``.
    """
    import torch

    from aerial_isac.sensing.corrections import correct_phase, correct_timing_advance

    corrections = cfg['corrections']
    out = torch.from_numpy(win).to(device)
    if ta_us is not None and len(ta_us):
        out = correct_timing_advance(out, np.asarray(ta_us, dtype=np.float64),
                                     cfg['srs_comb_size'] * cfg['subcarrier_spacing_hz'],
                                     corrections)
    return correct_phase(out, corrections).to(torch.complex64)


def window_rd_cubes(win, cfg: dict):
    """Per-antenna SVD-suppressed and raw RD cubes of a window, uncropped.

    Uses :func:`aerial_isac.sensing.torch_ops.range_doppler_pipeline_torch` (same entry
    point as the live dApp). SRS comb runs from DC, so ``freq_centered=False``.
    The cubes are magnitudes; :func:`combine_rd` reduces them to one map.

    Parameters
    ----------
    win : torch.Tensor, complex64 [W, n_rx, M_sc]
        already corrected by :func:`correct_window`, and already on the compute device
    cfg : DSP config dict

    Returns
    -------
    rd_svd2, rd_raw : torch.Tensor [n_rx, fft_v, fft_d] on the compute device
    """
    from aerial_isac.sensing.torch_ops import range_doppler_pipeline_torch

    fft_d  = cfg['fft_size_delay']
    fft_v  = cfg['fft_size_doppler']
    win_fn = cfg['slow_time_window']
    rng_fn = cfg['range_window']
    k      = cfg['svd_num_clutter']
    rd_kw = dict(
        fft_size_delay=fft_d,
        fft_size_doppler=fft_v,
        slow_time_window=win_fn,
        range_window=rng_fn,
        freq_centered=False,
    )

    # win: [W, n_rx, M_sc] → h_batch: [n_rx, W, M_sc]
    h_t = win.permute(1, 0, 2)

    rd_svd2_t = range_doppler_pipeline_torch(
        h_t, clutter="svd", svd_num_clutter=k, **rd_kw,
    )
    rd_raw_t = range_doppler_pipeline_torch(
        h_t, clutter="none", **rd_kw,
    )
    return rd_svd2_t, rd_raw_t


def combine_rd(rd_t, ant_combine: str):
    """One RD magnitude map ``[fft_v, R]`` from a per-antenna cube, on its device.

    ``power_sum`` is ``sqrt(sum_a |RD_a|^2)``, which needs no inter-antenna
    phase calibration; ``antenna0`` keeps the first antenna.
    """
    if ant_combine == 'antenna0':
        return rd_t[0]
    return rd_t.square().sum(dim=0).sqrt()


def compute_window_rd(win, cfg: dict,
                      n_range: int) -> tuple[np.ndarray, np.ndarray]:
    """Antenna-combined SVD-suppressed and raw RD maps of a window, cropped.

    :func:`window_rd_cubes` followed by :func:`combine_rd`, cropped to the
    first ``n_range`` range bins.

    Returns
    -------
    rd_svd2 : float16 [1, fft_v, n_range]
    rd_raw  : float16 [1, fft_v, n_range]
    """
    rd_svd2_t, rd_raw_t = window_rd_cubes(win, cfg)
    return (export_rd(rd_svd2_t, cfg, n_range), export_rd(rd_raw_t, cfg, n_range))


def export_rd(rd_t, cfg: dict, n_range: int) -> np.ndarray:
    """The stored form of a cube: combined, cropped, float16 ``[1, fft_v, n_range]``."""
    out = combine_rd(rd_t[:, :, :n_range], str(cfg['ant_combine']))
    return out[None].cpu().numpy().astype(np.float16)


# ─────────────────────────────────────────────────────────────────────────────
# Detection
# ─────────────────────────────────────────────────────────────────────────────

def cfar_config(args):
    """The :class:`aerial_isac.pipeline.detection.CfarConfig` the detector flags select.

    A flag left out keeps the field's default. A value the config refuses, such
    as ``--os-rank 1.5``, exits with the reason rather than a traceback.
    """
    from aerial_isac.pipeline.detection import CfarConfig

    flags = (
        ("method", args.cfar_method),
        ("os_rank", args.os_rank),
        ("pfa", args.pfa),
        ("grouping", args.grouping),
    )
    try:
        return CfarConfig(**{k: v for k, v in flags if v is not None})
    except ValueError as error:
        raise SystemExit(f"invalid detector settings: {error}") from error


class WindowDetector:
    """CFAR on one window's clutter-suppressed map, reported in the view.

    Detection runs on the whole delay period, which is cyclic, rather than on
    the ``range_max_m`` crop: at 40 m the crop is about 13 resolution cells,
    fewer than one CFAR window spans, so almost no cell of it could be
    evaluated. The crop is applied to what is reported instead.

    :func:`aerial_isac.pipeline.detection.detect_observations` reports the bistatic path
    length; rows here are rescaled to the run's ``range_mode``, the convention
    the labels, the axes and the snapshots are in.
    """

    def __init__(self, cfg: dict, n_tones: int, cfar):
        from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes

        self.cfar = cfar
        self.range_scale = range_mode_scale(cfg['range_mode'])
        self.range_max_m = float(cfg['range_max_m'])
        axes = compute_srs_rd_axes(
            int(cfg['fft_size_delay']), int(cfg['fft_size_doppler']), cfg['subcarrier_spacing_hz'],
            cfg['srs_comb_size'], cfg['slot_rate_hz'],
            SPEED_OF_LIGHT / cfg['carrier_freq_hz'],
            range_mode='bistatic', num_tones=n_tones, num_slots=cfg['window_size'],
            range_window=cfg['range_window'], slow_time_window=cfg['slow_time_window'],
            bistatic_angle_deg=cfg['bistatic_angle_deg'])
        self.axis_kw = dict(
            axis_bins=(axes['velocity_bins'], axes['range_bins']),
            axis_resolution=(axes['velocity_resolution'], axes['range_resolution']),
            axis_oversampling=(axes['velocity_oversampling'], axes['range_oversampling']),
        )
        self.detector_info: dict | None = None

    def __call__(self, power_map: np.ndarray) -> np.ndarray:
        """Observation rows, as :attr:`WindowRecord.observations`, of one map."""
        from aerial_isac.pipeline.detection import detect_observations

        # The map is thresholded as a single channel, because on these captures
        # the antennas' backgrounds are far from independent, as
        # run_measured_detection.py found.
        obs = detect_observations(power_map, self.cfar, n_integrated=1, **self.axis_kw).item()
        # The settings, without the counts of whichever map ran last.
        self.detector_info = {k: v for k, v in obs.detector_info.items()
                              if k not in ('n_detection_cells', 'n_groups')}
        obs.restrict(range_max_m=self.range_max_m / self.range_scale)
        return np.array([(o.range_m * self.range_scale, o.velocity_mps, o.snr)
                         for o in obs.observations], dtype=np.float64).reshape(-1, 3)


# ─────────────────────────────────────────────────────────────────────────────
# Rendering helpers
# ─────────────────────────────────────────────────────────────────────────────

# Shared look of the translucent chips overlaid on the RD heatmap.
_RD_CHIP_PAD = _sc(6)
_RD_CHIP_LINE_H = _sc(16)
_RD_CHIP_FONT_SCALE = 0.38 * TEXT_SCALE
_RD_CHIP_TEXT_BGR = (220, 220, 220)


def _shade_box(img: np.ndarray, x0: int, y0: int, x1: int, y1: int,
               alpha: float = 0.55) -> None:
    """Darken a rect in place as backing for overlay text."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)


def _draw_rd_legend(img: np.ndarray,
                    tracks_present: set[tuple[str, str, tuple[int, int, int]]],
                    *,
                    x1: int | None = None, y0: int = 6,
                    show_observations: bool = False
                    ) -> None:
    """Semi-transparent legend box in the top-right of an RD panel.

    ``x1`` is the right edge of the plot area (defaults to ``img`` width) so the
    legend stays over the heatmap when axis margins shrink the plot rect.
    """
    h, w = img.shape[:2]
    rows: list[tuple[str, str, tuple[int, int, int] | None]] = [
        (glyph, name, bgr) for name, glyph, bgr in sorted(tracks_present)]
    # Encoding keys
    rows.append(('hollow', 'GT label', (200, 200, 200)))
    rows.append(('x', 'Tracked peak', (200, 200, 200)))
    if show_observations:
        rows.append(('square', 'CFAR observation', _OBS_BGR))
    if not rows:
        return

    pad, line_h = _RD_CHIP_PAD, _RD_CHIP_LINE_H
    glyph_r, text_dx = _sc(5), _sc(24)
    text_w = max(cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX,
                                 _RD_CHIP_FONT_SCALE, 1)[0][0]
                 for _, name, _ in rows)
    box_w = text_dx + text_w + pad
    box_h = pad * 2 + line_h * len(rows)
    right = int(x1) if x1 is not None else w
    x0 = right - box_w - 6
    _shade_box(img, x0, y0, x0 + box_w, y0 + box_h)

    for i, (glyph, name, bgr) in enumerate(rows):
        cy = y0 + pad + i * line_h + line_h // 2
        cx = x0 + _sc(12)
        if glyph == 'hollow':
            cv2.circle(img, (cx, cy), glyph_r, bgr, 1, lineType=cv2.LINE_AA)
        elif glyph == 'x':
            cv2.drawMarker(img, (cx, cy), bgr, cv2.MARKER_TILTED_CROSS,
                           markerSize=glyph_r * 2, thickness=1,
                           line_type=cv2.LINE_AA)
        elif glyph == 'square':
            cv2.drawMarker(img, (cx, cy), bgr, cv2.MARKER_SQUARE,
                           markerSize=glyph_r * 2, thickness=1,
                           line_type=cv2.LINE_AA)
        else:
            _draw_class_glyph(img, (cx, cy), glyph, bgr, size=glyph_r,
                              thickness=1, rim=False)
        cv2.putText(img, name, (x0 + text_dx, cy + _sc(4)),
                    cv2.FONT_HERSHEY_SIMPLEX, _RD_CHIP_FONT_SCALE,
                    _RD_CHIP_TEXT_BGR, 1, cv2.LINE_AA)


def _draw_rd_caption(img: np.ndarray, text: str, *, x0: int, y0: int) -> None:
    """Legend-styled caption chip in the top-left of an RD panel."""
    pad, line_h = _RD_CHIP_PAD, _RD_CHIP_LINE_H
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                 _RD_CHIP_FONT_SCALE, 1)
    bx, by = x0 + 6, y0
    _shade_box(img, bx, by, bx + tw + 2 * pad, by + line_h + 2 * pad)
    cv2.putText(img, text, (bx + pad, by + pad + line_h // 2 + _sc(4)),
                cv2.FONT_HERSHEY_SIMPLEX, _RD_CHIP_FONT_SCALE,
                _RD_CHIP_TEXT_BGR, 1, cv2.LINE_AA)


def _nice_ticks(lo: float, hi: float, n: int = 5, tol: float = 0.0) -> list[float]:
    """About ``n`` round tick values spanning ``[lo, hi]``.

    Rounds the step *down* onto ``{1,2,5}×10^k`` so the ends of the axis are
    usually labelled rather than left hanging past the last interior tick.
    ``tol`` widens both ends; the caller clamps the extra tick onto the plot.
    """
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return []
    if hi <= lo:
        return [float(lo)]
    span = float(hi - lo)
    raw = span / max(n - 1, 1)
    exp = math.floor(math.log10(raw)) if raw > 0 else 0
    frac = raw / (10.0 ** exp)          # in [1, 10)
    # Round down onto a nice fraction so we err toward denser ticks.
    if frac < 2.0:
        nice = 1.0
    elif frac < 5.0:
        nice = 2.0
    else:
        nice = 5.0
    step = nice * (10.0 ** exp)
    if step <= 0:
        return [float(lo), float(hi)]
    lo_lim = lo - tol - 1e-9 * max(abs(lo), 1.0)
    hi_lim = hi + tol + 1e-9 * max(abs(hi), 1.0)
    ticks: list[float] = []
    t = math.ceil(lo_lim / step) * step
    for _ in range(64):
        if t > hi_lim:
            break
        if t >= lo_lim:
            ticks.append(float(t))
        t += step
    return ticks or [float(lo), float(hi)]


def _format_tick(v: float) -> str:
    """Compact tick label: integers when close, else one decimal."""
    if abs(v - round(v)) < 1e-6:
        return f'{int(round(v))}'
    return f'{v:.1f}'


def _compact_range_label(range_mode: str) -> str:
    """Short range label; ``range_axis_label`` is too long for these panels."""
    if normalize_range_mode(range_mode) == 'bistatic':
        return 'Bistatic range [m]'
    return 'Range [m]'


def _half_bin(axis: np.ndarray) -> float:
    """Half the bin spacing of an axis of bin centres."""
    if np.size(axis) < 2:
        return 0.0
    return 0.5 * abs(float(np.median(np.diff(np.asarray(axis, dtype=np.float64)))))


# Margins (px) reserved around the RD heatmap for tick marks and axis labels.
# Left holds velocity ticks + a vertical label; bottom holds range ticks + label;
# right holds the colour bar with its own ticks.
_RD_CBAR_GAP = _sc(18)
_RD_CBAR_W = _sc(12)
_RD_AXIS_LEFT = _sc(54)
_RD_AXIS_TOP = EDGE_MARGIN_PX
_RD_AXIS_RIGHT = _RD_CBAR_GAP + _RD_CBAR_W + _sc(30)
_RD_AXIS_BOTTOM = _sc(40)


def _draw_rd_axes(img: np.ndarray, plot: tuple[int, int, int, int],
                  range_axis_m: np.ndarray, velocity_axis_mps: np.ndarray,
                  range_label: str = 'Range [m]',
                  velocity_label: str = 'Velocity [m/s]') -> None:
    """Draw range (x) / velocity (y) ticks and labels around the RD plot rect.

    ``plot`` is ``(x0, y0, x1, y1)`` inclusive-exclusive image coords of the
    heatmap; axis ink goes in the surrounding margins of ``img``.
    """
    x0, y0, x1, y1 = (int(v) for v in plot)
    pw, ph = max(x1 - x0, 1), max(y1 - y0, 1)
    r_min, r_max = float(range_axis_m[0]), float(range_axis_m[-1])
    v_min, v_max = float(velocity_axis_mps[0]), float(velocity_axis_mps[-1])
    r_rng = max(r_max - r_min, 1e-6)
    v_rng = max(v_max - v_min, 1e-6)
    font = cv2.FONT_HERSHEY_SIMPLEX
    tick_len = _sc(5)

    # Plot border
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), _RD_AXIS_BGR, 1,
                  lineType=cv2.LINE_AA)

    # Bin centres end half a bin short of the limit; tolerate and clamp.
    def _px_frac(value: float, lo: float, rng: float) -> float:
        return float(np.clip((value - lo) / rng, 0.0, 1.0))

    # X ticks (range)
    for r in _nice_ticks(r_min, r_max, n=6, tol=_half_bin(range_axis_m)):
        px = x0 + int(round(_px_frac(r, r_min, r_rng) * (pw - 1)))
        cv2.line(img, (px, y1), (px, y1 + tick_len), _RD_AXIS_BGR, 1,
                 lineType=cv2.LINE_AA)
        label = _format_tick(r)
        (tw, th), _ = cv2.getTextSize(label, font, _TICK_FONT, 1)
        cv2.putText(img, label, (px - tw // 2, y1 + tick_len + th + 2),
                    font, _TICK_FONT, _RD_AXIS_BGR, 1, cv2.LINE_AA)

    # Y ticks (velocity); image y grows downward, axis grows upward.
    y_ticks = _nice_ticks(v_min, v_max, n=5, tol=_half_bin(velocity_axis_mps))
    for v in y_ticks:
        py = y0 + int(round((1.0 - _px_frac(v, v_min, v_rng)) * (ph - 1)))
        cv2.line(img, (x0 - tick_len, py), (x0, py), _RD_AXIS_BGR, 1,
                 lineType=cv2.LINE_AA)
        label = _format_tick(v)
        (tw, th), _ = cv2.getTextSize(label, font, _TICK_FONT, 1)
        cv2.putText(img, label, (x0 - tick_len - tw - 3, py + th // 2),
                    font, _TICK_FONT, _RD_AXIS_BGR, 1, cv2.LINE_AA)

    # Axis titles
    (xw, xh), _ = cv2.getTextSize(range_label, font, _AXIS_FONT, 1)
    cv2.putText(img, range_label,
                (x0 + max((pw - xw) // 2, 0),
                 min(img.shape[0] - 4, y1 + _sc(36))),
                font, _AXIS_FONT, _RD_AXIS_BGR, 1, cv2.LINE_AA)

    # Vertical velocity label: render upright then rotate.
    (yw, yh), _ = cv2.getTextSize(velocity_label, font, _AXIS_FONT, 1)
    pad = 2
    lab = np.full((yh + 2 * pad, yw + 2 * pad, 3), _RD_AXIS_BG, dtype=np.uint8)
    cv2.putText(lab, velocity_label, (pad, yh + pad - 1), font, _AXIS_FONT,
                _RD_AXIS_BGR, 1, cv2.LINE_AA)
    lab = cv2.rotate(lab, cv2.ROTATE_90_COUNTERCLOCKWISE)
    lh, lw = lab.shape[:2]
    lx = max(2, x0 - _sc(50))
    ly = y0 + max((ph - lh) // 2, 0)
    ly2 = min(ly + lh, img.shape[0])
    lx2 = min(lx + lw, img.shape[1])
    if ly2 > ly and lx2 > lx:
        roi = img[ly:ly2, lx:lx2]
        src = lab[: ly2 - ly, : lx2 - lx]
        # Only stamp non-background pixels so we don't erase ticks underneath.
        mask = np.any(src != _RD_AXIS_BG, axis=2)
        roi[mask] = src[mask]


def _draw_rd_colorbar(img: np.ndarray, plot: tuple[int, int, int, int],
                      db_floor: float) -> None:
    """Viridis ramp for the heatmap, in the right gutter, labelled in dB."""
    x0, y0, x1, y1 = (int(v) for v in plot)
    ph = max(y1 - y0, 1)
    bx0 = x1 + _RD_CBAR_GAP
    bx1 = bx0 + _RD_CBAR_W
    if bx1 >= img.shape[1]:
        return

    # Same mapping as the heatmap: db_floor at the bottom, 0 dB at the top.
    ramp = np.linspace(255, 0, ph).astype(np.int32)
    img[y0:y1, bx0:bx1] = _VIRIDIS_LUT[ramp][:, None, :]
    cv2.rectangle(img, (bx0, y0), (bx1 - 1, y1 - 1), _RD_AXIS_BGR, 1,
                  lineType=cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    tick_len = _sc(4)
    for db in _nice_ticks(db_floor, 0.0, n=4):
        py = y0 + int(round(db / db_floor * (ph - 1)))
        cv2.line(img, (bx1, py), (bx1 + tick_len, py), _RD_AXIS_BGR, 1,
                 lineType=cv2.LINE_AA)
        label = _format_tick(db)
        (_, th), _ = cv2.getTextSize(label, font, _TICK_FONT, 1)
        cv2.putText(img, label, (bx1 + tick_len + _sc(3), py + th // 2),
                    font, _TICK_FONT, _RD_AXIS_BGR, 1, cv2.LINE_AA)

    # Unit right under the bar, on the baseline of the range ticks.
    (uw, uh), _ = cv2.getTextSize('dB', font, _AXIS_FONT, 1)
    cv2.putText(img, 'dB', (bx0 + (_RD_CBAR_W - uw) // 2,
                            y1 + _sc(5) + uh + 2),
                font, _AXIS_FONT, _RD_AXIS_BGR, 1, cv2.LINE_AA)


def _rd_frame_fast(rd_map: np.ndarray, range_axis_m: np.ndarray,
                   velocity_axis_mps: np.ndarray, gt_objects: list,
                   width: int = 640, height: int = 360,
                   db_floor: float = -30.0, title: str = '',
                   track_names: dict[tuple[str, int], str] | None = None,
                   range_mode: str = 'monostatic',
                   draw_axes: bool = True,
                   observations: np.ndarray | None = None
                   ) -> np.ndarray:
    """Fast RD render using precomputed viridis LUT + OpenCV. Returns BGR uint8.

    ``observations`` are :attr:`WindowRecord.observations` rows, drawn as
    hollow squares under the GT markers.

    ``width`` × ``height`` are the heatmap plot size. When ``draw_axes`` is True,
    white axis gutters are added *outside* that rect so the returned image is
    larger by the axis margins, matching a same-sized video panel beside it.
    """
    pw, ph = int(width), int(height)
    if draw_axes:
        x0, y0 = _RD_AXIS_LEFT, _RD_AXIS_TOP
        x1, y1 = x0 + pw, y0 + ph
        canvas_w = pw + _RD_AXIS_LEFT + _RD_AXIS_RIGHT
        canvas_h = ph + _RD_AXIS_TOP + _RD_AXIS_BOTTOM
    else:
        x0, y0, x1, y1 = 0, 0, pw, ph
        canvas_w, canvas_h = pw, ph
    canvas = np.full((canvas_h, canvas_w, 3), _RD_AXIS_BG, dtype=np.uint8)

    rd = rd_map.astype(np.float32)
    rd_db = 20.0 * np.log10(rd + 1e-12)
    rd_db -= rd_db.max()
    # Constant / all-zero maps normalise to 0 dB everywhere → saturated yellow.
    # Render a dark panel instead so degeneracy is never mistaken for signal.
    if float(np.ptp(rd_db)) < 1e-6:
        heat = np.zeros((ph, pw, 3), dtype=np.uint8)
    else:
        # Map [db_floor, 0] → [0, 255]
        lut_idx = np.clip(
            ((rd_db - db_floor) / (-db_floor) * 255.0 + 0.5).astype(np.int32),
            0, 255)
        heat = _VIRIDIS_LUT[lut_idx]              # [D, R, 3] BGR uint8
        # origin='lower': flip rows so low velocity is at image bottom
        heat = cv2.resize(heat[::-1], (pw, ph))
    canvas[y0:y1, x0:x1] = heat

    if draw_axes:
        _draw_rd_axes(canvas, (x0, y0, x1, y1), range_axis_m, velocity_axis_mps,
                      range_label=_compact_range_label(range_mode),
                      velocity_label='Velocity [m/s]')
        _draw_rd_colorbar(canvas, (x0, y0, x1, y1), db_floor)

    # Draw GT markers + tracked peaks (coords relative to the heatmap rect).
    r_min, r_rng = float(range_axis_m[0]), float(range_axis_m[-1] - range_axis_m[0])
    v_min, v_rng = float(velocity_axis_mps[0]), float(velocity_axis_mps[-1] - velocity_axis_mps[0])
    tracks_present: set[tuple[str, str, tuple[int, int, int]]] = set()

    def _to_px(r: float, v: float) -> tuple[int, int] | None:
        """Heatmap pixel for a target, or None when it falls outside the view.

        Targets do leave the plotted grid, since GT reaches ~55 m against a 40 m
        axis and a bistatic-corrected peak can land just below 0 m, so they
        are dropped rather than drawn over the axis gutters.
        """
        fr = (float(r) - r_min) / max(r_rng, 1e-6)
        fv = (float(v) - v_min) / max(v_rng, 1e-6)
        if not (0.0 <= fr <= 1.0 and 0.0 <= fv <= 1.0):
            return None
        return x0 + int(fr * (pw - 1)), y0 + int((1.0 - fv) * (ph - 1))

    for r, v, _snr in (observations if observations is not None else ()):
        obs_px = _to_px(r, v)
        if obs_px is None:
            continue
        cv2.drawMarker(canvas, obs_px, _RIM_BGR, cv2.MARKER_SQUARE,
                       markerSize=_sc(14), thickness=3, line_type=cv2.LINE_AA)
        cv2.drawMarker(canvas, obs_px, _OBS_BGR, cv2.MARKER_SQUARE,
                       markerSize=_sc(14), thickness=1, line_type=cv2.LINE_AA)

    for obj in gt_objects:
        r, v = obj.get('range_m'), obj.get('velocity_mps')
        if r is None or v is None or not (np.isfinite(r) and np.isfinite(v)):
            continue
        cls = str(obj.get('class_name', '')).lower()
        st = track_style(track_names, cls, obj.get('track_id'))
        c = st['bgr']
        lbl = track_name(track_names, cls, obj.get('track_id'))
        gt_px = _to_px(r, v)
        if gt_px is not None:
            px, py = gt_px
            tracks_present.add((lbl, st['glyph'], c))
            _draw_class_glyph(canvas, (px, py), st['glyph'], c, size=_sc(9),
                              thickness=2)
            _put_label_outlined(canvas, lbl,
                                (px + _sc(13), max(py - _sc(10), y0 + _sc(14))),
                                c, thickness=1)
        # Tracked peak ('x' marker) + connector to GT
        tr, tv = obj.get('track_peak_range_m'), obj.get('track_peak_velocity_mps')
        if tr is None or tv is None or not (np.isfinite(tr) and np.isfinite(tv)):
            continue
        pk_px = _to_px(tr, tv)
        if pk_px is None:
            continue
        if gt_px is not None:
            cv2.line(canvas, gt_px, pk_px, _RIM_BGR, 3, cv2.LINE_AA)
            cv2.line(canvas, gt_px, pk_px, c, 1, cv2.LINE_AA)
        tracks_present.add((lbl, st['glyph'], c))
        _draw_class_glyph(canvas, pk_px, 'cross', c, size=_sc(7), thickness=2)
    _draw_rd_legend(canvas, tracks_present, x1=x1, y0=y0 + 4,
                    show_observations=observations is not None)
    if title:
        _draw_rd_caption(canvas, title, x0=x0, y0=y0 + 4)
    return canvas


def read_video_frame(cap: cv2.VideoCapture,
                     frame_number: int | None) -> np.ndarray | None:
    """Seek to frame_number and return the BGR frame, or None on failure."""
    if frame_number is None or cap is None:
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ok, frame = cap.read()
    return frame if ok else None


def _draw_yolo_markers(img: np.ndarray, objects: list[dict],
                       scale: float = 1.0,
                       track_names: dict[tuple[str, int], str] | None = None
                       ) -> None:
    """Draw hollow per-class YOLO markers (image_xy scaled by ``scale``)."""
    for ob in objects:
        ixy = ob.get('image_xy')
        if ixy is None:
            continue
        x = int(float(ixy[0]) * scale)
        y = int(float(ixy[1]) * scale)
        st = track_style(track_names, ob.get('class_name'), ob.get('track_id'))
        _draw_class_glyph(img, (x, y), st['glyph'], st['bgr'], size=_sc(10),
                          thickness=2)
        lbl = track_name(track_names, ob.get('class_name'), ob.get('track_id'))
        _put_label_outlined(img, lbl,
                            (x + _sc(15), max(y - _sc(10), _sc(14))),
                            st['bgr'], scale=0.5 * TEXT_SCALE, thickness=1)


def make_side_by_side(video_frame: np.ndarray | None,
                      rd_img: np.ndarray,
                      plot_w: int = 640,
                      plot_h: int = 360,
                      yolo_objects: list[dict] | None = None,
                      frame_number: int | None = None,
                      gap_px: int = PANEL_GAP_PX,
                      track_names: dict[tuple[str, int], str] | None = None
                      ) -> np.ndarray:
    """Compose ``[video | gap | RD]`` with matching plot sizes.

    ``rd_img`` is the full RD panel from :func:`_rd_frame_fast` (heatmap
    ``plot_w`` × ``plot_h`` plus axis gutters). The video is resized to the same
    plot size and padded with white top/bottom gutters so the content regions
    line up.
    """
    top, bot = _RD_AXIS_TOP, _RD_AXIS_BOTTOM
    row_h = plot_h + top + bot
    gap = np.full((row_h, max(int(gap_px), 0), 3), GAP_BGR, dtype=np.uint8)

    content = np.zeros((plot_h, plot_w, 3), dtype=np.uint8)
    if video_frame is None:
        if frame_number is not None:
            _put_label_outlined(content, f'Video frame {frame_number}',
                                (6, _sc(18)), (200, 200, 200))
    else:
        h, w = video_frame.shape[:2]
        scale = float(plot_h) / float(h)
        vw = int(round(w * scale))
        resized = cv2.resize(video_frame, (vw, plot_h))
        xoff = 0
        if vw == plot_w:
            content = resized
        elif vw > plot_w:
            x0 = (vw - plot_w) // 2
            content = resized[:, x0:x0 + plot_w]
            xoff = -x0
        else:
            content = np.full((plot_h, plot_w, 3), GAP_BGR, dtype=np.uint8)
            xoff = (plot_w - vw) // 2
            content[:, xoff:xoff + vw] = resized
        if yolo_objects:
            # image_xy is in the original frame; apply resize scale + letterbox.
            scaled = []
            for ob in yolo_objects:
                ob2 = dict(ob)
                ixy = ob.get('image_xy')
                if ixy is not None:
                    ob2['image_xy'] = [float(ixy[0]) * scale + xoff,
                                       float(ixy[1]) * scale]
                scaled.append(ob2)
            _draw_yolo_markers(content, scaled, scale=1.0,
                               track_names=track_names)
        if frame_number is not None:
            _put_label_outlined(content, f'Video frame {frame_number}',
                                (6, _sc(18)), (220, 220, 220))

    video_panel = np.full((row_h, EDGE_MARGIN_PX + plot_w, 3), _RD_AXIS_BG,
                          dtype=np.uint8)
    video_panel[top:top + plot_h, EDGE_MARGIN_PX:] = content
    return np.hstack([video_panel, gap, rd_img])


def open_video_writer(path: str, width: int, height: int,
                      fps: float = 10.0) -> cv2.VideoWriter | None:
    """Open a VideoWriter; returns None on failure."""
    if path is None:
        return None
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if vw.isOpened():
        return vw
    vw.release()
    return None


def _legend_grid(rows: list[list]) -> tuple[list, int]:
    """Order handles so a column-major legend lays ``rows`` out as literal rows.

    Matplotlib fills a multi-column legend down each column in turn, so the
    handles are interleaved here and short rows padded with invisible entries.
    Returns ``(handles, ncol)`` to hand straight to ``ax.legend``.
    """
    from matplotlib.lines import Line2D
    ncol = max((len(r) for r in rows), default=1)
    ordered = []
    for c in range(ncol):
        for row in rows:
            ordered.append(row[c] if c < len(row)
                           else Line2D([], [], ls='none', label=''))
    return ordered, max(ncol, 1)


def build_track_strip(windows: list[WindowRecord], *,
                      width: int = 1280, height: int = 440,
                      range_label: str = 'Range [m]',
                      track_names: dict[tuple[str, int], str] | None = None
                      ) -> tuple[np.ndarray | None, dict | None]:
    """Build a range/velocity-vs-time strip once per run.

    Returns ``(strip_bgr, cursor_map)`` where ``cursor_map`` is
    ``{x0_px, x1_px, t_min, t_max}`` in strip image coordinates, or
    ``(None, None)`` when there are no finite track points.
    """
    import os
    from collections import defaultdict
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    # Accumulate per (class, track_id)
    series: dict[tuple[str, int], dict] = defaultdict(lambda: {
        't': [], 'gt_r': [], 'gt_v': [], 'pk_r': [], 'pk_v': [], 'cls': '',
    })
    if not windows:
        return None, None
    t0 = float(windows[0].time_s)
    for rec in windows:
        t_rel = float(rec.time_s) - t0
        for obj in rec.gt_objects:
            tid = _track_id(obj.get('track_id'))
            r, v = obj.get('range_m'), obj.get('velocity_mps')
            if r is None or v is None or not (np.isfinite(r) and np.isfinite(v)):
                continue
            cls = str(obj.get('class_name', '') or '')
            s = series[(cls, tid)]
            s['t'].append(t_rel)
            s['gt_r'].append(float(r))
            s['gt_v'].append(float(v))
            tr = obj.get('track_peak_range_m')
            tv = obj.get('track_peak_velocity_mps')
            s['pk_r'].append(float(tr) if tr is not None and np.isfinite(tr) else np.nan)
            s['pk_v'].append(float(tv) if tv is not None and np.isfinite(tv) else np.nan)
            s['cls'] = cls or s['cls']

    if not series:
        return None, None

    ink, bg = THEME['mpl_ink'], THEME['mpl_bg']
    fig_w, fig_h = width / 100.0, height / 100.0
    fig, (ax_r, ax_v) = plt.subplots(
        2, 1, figsize=(fig_w, fig_h), dpi=100, sharex=True,
        gridspec_kw={'hspace': 0.45})
    fig.patch.set_facecolor(bg)

    legend_handles = []
    # Ordered by first appearance, so the legend reads like the plot does.
    def _entry_time(key: tuple[str, int]) -> tuple[float, tuple[str, int]]:
        ts = series[key]['t']
        return (min(ts) if ts else math.inf, key)

    for (_cls, tid) in sorted(series, key=_entry_time):
        s = series[(_cls, tid)]
        color = track_style(track_names, s['cls'], tid)['hex']
        t = np.asarray(s['t'], dtype=np.float64)
        gt_r = np.asarray(s['gt_r'], dtype=np.float64)
        gt_v = np.asarray(s['gt_v'], dtype=np.float64)
        pk_r = np.asarray(s['pk_r'], dtype=np.float64)
        pk_v = np.asarray(s['pk_v'], dtype=np.float64)
        label = track_name(track_names, s['cls'], tid)
        ax_r.plot(t, gt_r, color=color, lw=1.2, ls='--', alpha=0.8, label=label)
        ax_v.plot(t, gt_v, color=color, lw=1.2, ls='--', alpha=0.8, label=label)
        valid = np.isfinite(pk_r) & np.isfinite(pk_v)
        if np.any(valid):
            ax_r.plot(t[valid], pk_r[valid], color=color, lw=1.4, ls='-')
            ax_v.plot(t[valid], pk_v[valid], color=color, lw=1.4, ls='-')
        legend_handles.append(
            Line2D([0], [0], color=color, lw=1.4, label=label))

    style_handles = [
        Line2D([0], [0], color=THEME['mpl_key'], lw=1.2, ls='--', label='GT label'),
        Line2D([0], [0], color=THEME['mpl_key'], lw=1.4, ls='-', label='Tracked peak'),
    ]
    ordered, ncol = _legend_grid([legend_handles, style_handles])

    ax_r.set_ylabel(range_label, fontsize=_STRIP_FONT)
    ax_r.set_title('Range vs time', fontsize=_STRIP_TITLE_FONT)
    # In the gap between the two plots: inside a frame it sat on the tracks.
    ax_r.legend(handles=ordered, loc='upper right', bbox_to_anchor=(1.0, 0.0),
                fontsize=_STRIP_FONT, ncol=ncol, frameon=False, labelcolor=ink,
                handlelength=1.5, handletextpad=0.4, columnspacing=0.9,
                labelspacing=0.25, borderpad=0.2, borderaxespad=0.4)

    ax_v.set_ylabel('Velocity [m/s]', fontsize=_STRIP_FONT)
    ax_v.set_xlabel('Time [s]', fontsize=_STRIP_FONT)
    ax_v.set_title('Velocity vs time', fontsize=_STRIP_TITLE_FONT)

    # Round the limits onto the tick step so the extreme ticks are labelled.
    ax_r.set_ylim(min(0.0, ax_r.get_ylim()[0]),
                  10.0 * math.ceil(ax_r.get_ylim()[1] / 10.0))
    # Velocity is signed, so keep zero on the mid-line.
    v_step = 5.0
    v_lim = v_step * math.ceil(max(abs(y) for y in ax_v.get_ylim()) / v_step)
    ax_v.set_ylim(-v_lim, v_lim)

    for ax in (ax_r, ax_v):
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=14, steps=[1, 2, 5, 10]))
        ax.tick_params(labelsize=_STRIP_FONT, colors=ink)
        ax.set_facecolor(bg)
        ax.grid(True, alpha=0.3, lw=0.5, color=ink)
        ax.title.set_color(ink)
        ax.xaxis.label.set_color(ink)
        ax.yaxis.label.set_color(ink)
        for spine in ax.spines.values():
            spine.set_color(ink)
    ax_v.yaxis.set_major_locator(MultipleLocator(v_step))

    t_all = [tt for s in series.values() for tt in s['t']]
    t_min, t_max = float(min(t_all)), float(max(t_all))
    if t_max <= t_min:
        t_max = t_min + 1.0
    ax_r.set_xlim(t_min, t_max)

    # Left gutter matches the RD heatmap; the right runs out to the page margin
    # so the strip spans the full width, colour bar included.
    margin = 2 * EDGE_MARGIN_PX
    fig.subplots_adjust(left=(margin + _RD_AXIS_LEFT) / float(width),
                        right=1.0 - margin / float(width),
                        top=1.0 - (margin + _sc(14)) / float(height),
                        bottom=0.14 + margin / float(height),
                        hspace=0.45)
    fig.canvas.draw()
    # Cursor mapping from the *lower* axis (shared x), in display pixels.
    bbox_disp = ax_v.get_window_extent()
    x0_px = float(bbox_disp.x0)
    x1_px = float(bbox_disp.x1)
    buf = np.asarray(fig.canvas.buffer_rgba())
    strip_rgb = buf[:, :, :3].copy()
    strip_bgr = strip_rgb[:, :, ::-1].copy()
    # Ensure exact size (rounding can off-by-one).
    if strip_bgr.shape[1] != width or strip_bgr.shape[0] != height:
        strip_bgr = cv2.resize(strip_bgr, (width, height))
        # Scale cursor x coords proportionally if resized.
        scale_x = width / float(buf.shape[1])
        x0_px *= scale_x
        x1_px *= scale_x
    plt.close(fig)

    cursor_map = {
        'x0_px': x0_px,
        'x1_px': x1_px,
        # Full height bar the page margin, so it clears the strip borders.
        'y0_px': float(margin),
        'y1_px': float(strip_bgr.shape[0] - margin),
        't_min': t_min,
        't_max': t_max,
        't0': t0,
        'height': strip_bgr.shape[0],
        'width': strip_bgr.shape[1],
    }
    return strip_bgr, cursor_map


def render_output_video(windows: list[WindowRecord], cap: cv2.VideoCapture | None,
                        range_axis_m: np.ndarray, velocity_axis_mps: np.ndarray,
                        video_out: str, fps: float,
                        out_h: int = 360, out_rdw: int = 640,
                        frames_per_entry: int = 1,
                        label_objects: dict[int, list[dict]] | None = None,
                        strip_h: int = 440,
                        range_mode: str = 'monostatic',
                        track_names: dict[tuple[str, int], str] | None = None
                        ) -> None:
    """Render the annotated video from accumulated windows (fast, no matplotlib).

    frames_per_entry: duplicate each entry this many times so that the video
                      plays at real-time speed when fps is a standard rate (e.g. 25).
    label_objects: optional ``{frame_number: [yolo objs]}`` for video-panel markers.
    range_mode: range convention of ``range_axis_m``, used for the strip label.
    track_names: readable per-track names from :func:`build_track_names`.
    """
    rd_full_w = out_rdw + _RD_AXIS_LEFT + _RD_AXIS_RIGHT
    rd_full_h = out_h + _RD_AXIS_TOP + _RD_AXIS_BOTTOM
    # Video content matches the heatmap; RD panel is wider by the axis gutters.
    out_w = EDGE_MARGIN_PX + out_rdw + PANEL_GAP_PX + rd_full_w
    label_objects = label_objects or {}

    strip_bgr, cursor_map = build_track_strip(
        windows, width=out_w, height=strip_h,
        range_label=_compact_range_label(range_mode), track_names=track_names)
    use_strip = strip_bgr is not None and cursor_map is not None
    row_gap = ROW_GAP_PX if use_strip else 0
    total_h = rd_full_h + row_gap + (strip_bgr.shape[0] if use_strip else 0)

    vwriter = open_video_writer(video_out, out_w, total_h, fps)
    if vwriter is None:
        print(f'WARNING: cannot open video writer for {video_out}', file=sys.stderr)
        return

    t0 = windows[0].time_s if windows else 0.0
    n = len(windows)
    total = n * frames_per_entry
    print(f'Rendering {n} entries × {frames_per_entry} = {total} frames at '
          f'{fps:.0f} fps → {video_out}'
          + (f'  (with {strip_bgr.shape[0]}px tracking strip)' if use_strip else ''))
    for i, rec in enumerate(windows):
        ts, frame_number = rec.time_s, rec.frame_number
        rd_img = _rd_frame_fast(rec.rd_svd2.astype(np.float32), range_axis_m,
                                 velocity_axis_mps, rec.gt_objects,
                                 width=out_rdw, height=out_h,
                                 title=f't = {ts - t0:.1f} s',
                                 track_names=track_names,
                                 range_mode=range_mode,
                                 observations=rec.observations)
        vf = read_video_frame(cap, frame_number)
        yolo = label_objects.get(int(frame_number), []) if frame_number is not None else []
        composite = make_side_by_side(
            vf, rd_img, plot_w=out_rdw, plot_h=out_h,
            yolo_objects=yolo, frame_number=frame_number,
            track_names=track_names)
        # Pad/crop top row to out_w if video aspect gave a different width.
        if composite.shape[1] != out_w:
            if composite.shape[1] < out_w:
                pad = np.full((rd_full_h, out_w - composite.shape[1], 3), GAP_BGR,
                              dtype=np.uint8)
                composite = np.hstack([composite, pad])
            else:
                composite = composite[:, :out_w]

        if use_strip:
            strip = strip_bgr.copy()
            t_rel = float(ts) - float(cursor_map['t0'])
            t_min, t_max = cursor_map['t_min'], cursor_map['t_max']
            frac = (t_rel - t_min) / max(t_max - t_min, 1e-9)
            frac = float(np.clip(frac, 0.0, 1.0))
            cx = int(cursor_map['x0_px']
                     + frac * (cursor_map['x1_px'] - cursor_map['x0_px']))
            cv2.line(strip, (cx, int(cursor_map['y0_px'])),
                     (cx, int(cursor_map['y1_px'])), _RD_AXIS_BGR, 2, cv2.LINE_AA)
            gap = np.full((row_gap, out_w, 3), GAP_BGR, dtype=np.uint8)
            composite = np.vstack([composite, gap, strip])

        for _ in range(frames_per_entry):
            vwriter.write(composite)
        if i % 100 == 0:
            print(f'  {i}/{n} entries ({i*frames_per_entry}/{total} frames)')
    vwriter.release()
    print(f'Video written: {video_out}')


# ─────────────────────────────────────────────────────────────────────────────
# Snapshot selection and writing
# ─────────────────────────────────────────────────────────────────────────────

def score_window_gt(gt_objects: list[dict]) -> int:
    """Rank how useful a window is as a snapshot: more targets, clearer peaks.

    Every labeled object with a finite range/velocity scores 2, and an object
    that also carries a tracked RD peak scores 3 more, so windows where the
    energy actually shows up on the map outrank windows that only have a label.
    A window with no usable object scores 0 and is skipped unless nothing
    better exists.
    """
    score = 0
    for obj in gt_objects:
        r, v = obj.get('range_m'), obj.get('velocity_mps')
        if r is None or v is None or not (np.isfinite(r) and np.isfinite(v)):
            continue
        score += 2
        tr, tv = obj.get('track_peak_range_m'), obj.get('track_peak_velocity_mps')
        if tr is not None and tv is not None and np.isfinite(tr) and np.isfinite(tv):
            score += 3
    return score


def select_snapshot_indices(scores: list[int] | np.ndarray,
                            n_snap: int) -> list[int]:
    """Pick ``n_snap`` window indices that hold targets, spread over the run.

    The run is cut into ``n_snap`` equal bins and the best-scoring window of
    each bin is taken, so the snapshots still cover the whole recording. Bins
    that are empty of targets hand their slot to the nearest window that has
    one, initially keeping picks at least ``n_windows / (2 * n_snap)`` apart so
    the set never collapses onto a single busy stretch; that spacing is then
    eased until the count is met. Even spacing is the last resort, used only
    when there are too few labeled windows to fill the request.
    """
    scores = np.asarray(scores, dtype=np.int64)
    n = int(scores.size)
    if n == 0:
        return []
    n_snap = max(1, min(int(n_snap), n))
    min_sep = max(1, n // (2 * n_snap))

    chosen: list[int] = []
    taken: set[int] = set()

    def _accept(idx: int, sep: int = min_sep) -> bool:
        if idx in taken:
            return False
        if any(abs(idx - c) < sep for c in chosen):
            return False
        chosen.append(idx)
        taken.add(idx)
        return True

    edges = np.linspace(0, n, n_snap + 1).astype(int)
    starved_bins: list[int] = []
    for b in range(n_snap):
        lo, hi = int(edges[b]), int(edges[b + 1])
        seg = scores[lo:hi]
        if seg.size == 0 or int(seg.max()) <= 0:
            starved_bins.append(b)
            continue
        best = int(seg.max())
        centre = (lo + hi - 1) / 2.0
        cands = sorted((int(i) + lo for i in np.flatnonzero(seg == best)),
                       key=lambda i: abs(i - centre))
        if not any(_accept(i) for i in cands):
            starved_bins.append(b)

    # Bins with nothing to show borrow the nearest window that has a target.
    for b in starved_bins:
        lo, hi = int(edges[b]), int(edges[b + 1])
        centre = (lo + max(hi - 1, lo)) // 2
        for d in range(n):
            probes = (centre,) if d == 0 else (centre - d, centre + d)
            if any(0 <= i < n and scores[i] > 0 and _accept(i) for i in probes):
                break

    # Still short: take the best-scoring windows left, easing the spacing rule
    # rather than spending a slot on a window with nothing in it.
    sep = min_sep
    while len(chosen) < n_snap and sep > 1:
        sep = max(1, sep // 2)
        for idx in np.argsort(-scores, kind='stable'):
            if len(chosen) >= n_snap or scores[idx] <= 0:
                break
            _accept(int(idx), sep)

    if len(chosen) < n_snap:
        step = max(1, n // n_snap)
        for i in range(n_snap):
            if len(chosen) >= n_snap:
                break
            idx = min(i * step, n - 1)
            if idx not in taken:
                chosen.append(idx)
                taken.add(idx)

    return sorted(chosen)


def save_snapshot(out_dir: Path, rec: WindowRecord, *,
                  label_objects: dict[int, list[dict]],
                  cap: cv2.VideoCapture | None,
                  range_axis_m: np.ndarray,
                  velocity_axis_mps: np.ndarray,
                  range_mode: str,
                  track_names: dict[tuple[str, int], str] | None = None,
                  detector_info: dict | None = None) -> str:
    """Write one ``snapshot_XXXXX.npz`` and return its path.

    Windows that went through detection add ``obs_range_m`` (in ``range_mode``),
    ``obs_velocity_mps``, ``obs_snr`` (linear) and ``detector_info``, the CFAR
    settings as a JSON string.
    """
    def _as_3d(arr):
        arr = np.asarray(arr)
        return arr[None] if arr.ndim == 2 else arr

    gt_objects = rec.gt_objects
    frame_number = rec.frame_number
    vf = read_video_frame(cap, frame_number)
    vf_rgb = cv2.cvtColor(vf, cv2.COLOR_BGR2RGB) if vf is not None else None
    yolo = (label_objects.get(int(frame_number), [])
            if frame_number is not None else [])
    save_kw: dict = dict(
        rd_svd2=_as_3d(rec.rd_svd2),
        range_axis_m=range_axis_m, velocity_axis_mps=velocity_axis_mps,
        range_mode=normalize_range_mode(range_mode),
        window_time_s=np.float64(rec.time_s),
        window_idx=np.int32(rec.index),
        gt_range_m=np.array([o.get('range_m', np.nan) for o in gt_objects], dtype=np.float32),
        gt_velocity_mps=np.array([o.get('velocity_mps', np.nan) for o in gt_objects], dtype=np.float32),
        gt_track_id=np.array([_track_id(o.get('track_id')) for o in gt_objects], dtype=np.int32),
        gt_class=np.array([o.get('class_name', '') for o in gt_objects]),
        gt_name=np.array([track_name(track_names, o.get('class_name'), o.get('track_id'))
                          for o in gt_objects]),
        track_peak_range_m=np.array([o.get('track_peak_range_m', np.nan) for o in gt_objects],
                                    dtype=np.float32),
        track_peak_velocity_mps=np.array([o.get('track_peak_velocity_mps', np.nan)
                                          for o in gt_objects], dtype=np.float32),
        yolo_image_xy=np.array([o['image_xy'] for o in yolo], dtype=np.float32).reshape(-1, 2),
        yolo_track_id=np.array([_track_id(o.get('track_id')) for o in yolo], dtype=np.int32),
        yolo_class=np.array([o.get('class_name', '') for o in yolo]),
        yolo_name=np.array([track_name(track_names, o.get('class_name'), o.get('track_id'))
                            for o in yolo]),
    )
    if rec.rd_raw is not None:
        save_kw['rd_raw'] = _as_3d(rec.rd_raw)
    if rec.observations is not None:
        save_kw['obs_range_m'] = rec.observations[:, 0].astype(np.float32)
        save_kw['obs_velocity_mps'] = rec.observations[:, 1].astype(np.float32)
        save_kw['obs_snr'] = rec.observations[:, 2].astype(np.float32)
        save_kw['detector_info'] = json.dumps(detector_info or {})
    if vf_rgb is not None:
        save_kw['video_frame_rgb'] = vf_rgb
    snap_path = out_dir / f'snapshot_{rec.index:05d}.npz'
    np.savez_compressed(snap_path, **save_kw)
    return str(snap_path)


def write_snapshots(windows: list[WindowRecord], out_dir: Path, n_snap: int, *,
                    label_objects: dict[int, list[dict]],
                    cap: cv2.VideoCapture | None,
                    range_axis_m: np.ndarray,
                    velocity_axis_mps: np.ndarray,
                    range_mode: str,
                    track_names: dict[tuple[str, int], str] | None = None,
                    detector_info: dict | None = None
                    ) -> list[str]:
    """Score every window, pick the target-bearing ones, and write them out."""
    scores = [score_window_gt(rec.gt_objects) for rec in windows]
    indices = select_snapshot_indices(scores, n_snap)
    n_with_targets = sum(1 for i in indices if scores[i] > 0)
    print(f'Snapshot selection: {len(indices)} windows '
          f'({n_with_targets} with GT targets, '
          f'{sum(1 for s in scores if s > 0)}/{len(scores)} candidates), '
          f'score range {min(scores, default=0)}–{max(scores, default=0)}')

    return [save_snapshot(
        out_dir, windows[i],
        label_objects=label_objects, cap=cap,
        range_axis_m=range_axis_m, velocity_axis_mps=velocity_axis_mps,
        range_mode=range_mode, track_names=track_names,
        detector_info=detector_info) for i in indices]


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def _run_from_rd_windows(args) -> int:
    """Fast path: load pre-computed corrected RD maps and generate video + snapshots."""
    cfg = load_dsp_config(args.config, args)
    range_mode = cfg['range_mode']
    range_scale = range_mode_scale(range_mode)

    print(f'Loading pre-computed RD windows: {args.rd_windows}')
    npz = np.load(args.rd_windows)
    rd_maps           = npz['rd_maps']            # float16 [N, D, R]
    # Optional raw (clutter='none') maps from the export.
    # Older exports only carry SVD k=2; do not fabricate rd_raw from rd_maps.
    rd_maps_raw       = npz['rd_maps_raw'] if 'rd_maps_raw' in npz.files else None
    window_time_s     = npz['window_time_s']      # float64 [N]
    range_axis_m      = npz['range_axis_m']       # float32 [R]
    velocity_axis_mps = npz['velocity_axis_mps']  # float32 [D]
    # Per-window video frame number from the export (-1 = no sync).
    # Using these directly gives the exact same sync as the reference pipeline.
    if 'video_frame_number' in npz.files:
        video_frame_numbers = npz['video_frame_number'].tolist()   # [N] int
    else:
        video_frame_numbers = None   # fallback: offset-corrected timestamps
    n_windows = len(window_time_s)

    # The export ships a bistatic path-length axis; rescale it (and the labels
    # below) to the configured convention so both paths present the same
    # geometry, monostatic-equivalent unless a config asks for bistatic.
    range_axis_m = (range_axis_m * range_scale).astype(np.float32)
    range_max_m = float(cfg['range_max_m'])
    if range_axis_m.size and range_axis_m[-1] > range_max_m:
        n_keep = max(1, int(np.searchsorted(range_axis_m, range_max_m, side='right')))
        range_axis_m = range_axis_m[:n_keep]
        rd_maps = rd_maps[..., :n_keep]
        if rd_maps_raw is not None:
            rd_maps_raw = rd_maps_raw[..., :n_keep]
        print(f'  Cropped range axis to {n_keep} bins '
              f'(range_max_m={range_max_m:.1f} m)')

    if n_windows > 1:
        dt_s = float(np.diff(window_time_s).mean())
    else:
        dt_s = 0.125   # fallback: 400 Hz / stride 50
    out_fps = float(args.video_fps) if args.video_fps else 1.0 / dt_s
    print(f'  {n_windows} windows, RD shape {rd_maps.shape[1:]}, '
          f'range 0–{range_axis_m[-1]:.1f} m '
          f'({range_mode_desc(range_mode)}), dt={dt_s*1000:.1f} ms, '
          f'output {out_fps:.0f} fps (1 frame/window)'
          + (', raw maps present' if rd_maps_raw is not None
             else ', no rd_maps_raw (snapshots omit rd_raw)'))

    # The labels are bistatic path lengths; scale them onto the axis above.
    gt_list = load_gt_labels(args.gt_labels, range_scale=range_scale)
    gt_max_gap_s = gt_match_gate_s(gt_list, dt_s)
    frame_times_s, fn_list = load_video_sync(args.video_sync)
    label_objects = load_image_labels(args.image_labels)
    print(f'Polished GT: {len(gt_list)} windows  |  Video sync: {len(frame_times_s)} frames'
          + (f'  |  YOLO labels: {len(label_objects)} frames' if label_objects else '')
          + f'  |  GT match gate: {gt_max_gap_s*1e3:.0f} ms')
    if video_frame_numbers is None:
        print('video_frame_number missing; matching frames by window time')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f'WARNING: cannot open video {args.video}', file=sys.stderr)
        cap = None
    OUT_H, OUT_RDW = 360, 640

    windows: list[WindowRecord] = []
    for wi in range(n_windows):
        ts   = float(window_time_s[wi])
        gt_objects = _nearest_gt(gt_list, ts, max_gap_s=gt_max_gap_s)
        # Prefer the frame number from the reference pipeline when available.
        if video_frame_numbers is not None:
            fn = video_frame_numbers[wi]
            frame_number = fn if fn >= 0 else None
        else:
            frame_number = nearest_frame_number(frame_times_s, fn_list, ts)
        windows.append(WindowRecord(
            index=wi, time_s=ts, rd_svd2=rd_maps[wi],
            rd_raw=rd_maps_raw[wi] if rd_maps_raw is not None else None,
            gt_objects=gt_objects, frame_number=frame_number))

    print(f'\nMain pass done. {n_windows} windows.')
    windows = report_video_trim(windows, frame_times_s, fn_list,
                                keep_unsynced=args.keep_unsynced_windows)
    if not windows:
        print('ERROR: no window overlaps the video; check that --video-sync '
              'belongs to this run.', file=sys.stderr)
        return 1

    track_names = build_track_names(gt_list, label_objects)
    snapshots_saved = write_snapshots(
        windows, out_dir, args.n_snapshots,
        label_objects=label_objects, cap=cap,
        range_axis_m=range_axis_m, velocity_axis_mps=velocity_axis_mps,
        range_mode=range_mode, track_names=track_names)
    print(f'{len(snapshots_saved)} snapshots in: {out_dir}')

    if args.video_out:
        render_output_video(windows, cap, range_axis_m, velocity_axis_mps,
                            args.video_out, out_fps,
                            out_h=OUT_H, out_rdw=OUT_RDW,
                            frames_per_entry=1,
                            label_objects=label_objects,
                            range_mode=range_mode, track_names=track_names)
    if cap is not None:
        cap.release()
    return 0


def main() -> int:
    args = parse_args()
    if cv2 is None:
        raise SystemExit(
            "OpenCV is required for video I/O and is not bundled: "
            "pip install opencv-python imageio-ffmpeg"
        )
    set_theme(args.theme)

    # ── validate inputs ───────────────────────────────────────────────────────
    if args.rd_windows is None and args.trace is None:
        print('ERROR: provide either --trace or --rd-windows', file=sys.stderr)
        return 1
    if args.rd_windows is not None and args.trace is not None:
        print('ERROR: --trace and --rd-windows are mutually exclusive', file=sys.stderr)
        return 1
    required = [('--gt-labels', args.gt_labels),
                ('--video-sync', args.video_sync),
                ('--video', args.video)]
    if args.rd_windows:
        required.append(('--rd-windows', args.rd_windows))
    else:
        required.append(('--trace', args.trace))
    for flag, path in required:
        if not os.path.exists(path):
            print(f'ERROR: {flag} file not found: {path}', file=sys.stderr)
            return 1
    if args.image_labels is not None and not os.path.exists(args.image_labels):
        print(f'ERROR: --image-labels file not found: {args.image_labels}',
              file=sys.stderr)
        return 1
    if args.config is not None and not os.path.exists(args.config):
        print(f'ERROR: --config file not found: {args.config}', file=sys.stderr)
        return 1

    # ── pre-computed RD path (--rd-windows) ──────────────────────────────────
    if args.rd_windows:
        return _run_from_rd_windows(args)

    # ── config & axes (trace path) ────────────────────────────────────────────
    cfg = load_dsp_config(args.config, args)
    range_axis_m, velocity_axis_mps, n_range = build_rd_axes(cfg)
    W = cfg['window_size']
    stride = cfg['window_stride']

    print(f'DSP config: W={W}, stride={stride}, '
          f'fft_d={cfg["fft_size_delay"]}, fft_v={cfg["fft_size_doppler"]}, '
          f'n_range={n_range}, range_max={range_axis_m[-1]:.1f} m, '
          f'mode={range_mode_desc(cfg["range_mode"])}, '
          f'slow_time_window={cfg["slow_time_window"]}, '
          f'range_window={cfg["range_window"]}')
    corrections = cfg['corrections']
    print(f'Corrections: TA={corrections.ta_mode} (|ta|<={corrections.ta_max_abs_us:.1f} us), '
          f'inter-slot phase={corrections.phase_mode} '
          f'(gamma_gate={corrections.gamma_gate}, '
          f'coherence_threshold={corrections.coherence_threshold}, '
          f'zero_doppler_anchor={corrections.zero_doppler_anchor}), '
          f'ant_combine={cfg["ant_combine"]}')

    # ── SRS pilot ────────────────────────────────────────────────────────────
    x, sc_on = build_srs_sequence(
        config_idx=cfg['srs_config_idx'],
        sequence_id=cfg['srs_sequence_id'],
        comb_size=cfg['srs_comb_size'],
        comb_offset=cfg['srs_comb_offset'],
        cyclic_shift=cfg['srs_cyclic_shift'],
        band_start_sc=cfg['srs_band_start_sc'],
    )
    x_conj = np.conj(x).astype(np.complex64)
    print(f'SRS pilot: config_idx={cfg["srs_config_idx"]}, '
          f'seq_id={cfg["srs_sequence_id"]}, comb={cfg["srs_comb_size"]}, '
          f'M_sc={len(sc_on)}, n_sym_buf={cfg["srs_n_sym_buf"]}')

    # ── load GT and video sync ─────────────────────────────────────────────
    # The labels are bistatic path lengths; the axis convention is the config's.
    gt_list = load_gt_labels(args.gt_labels,
                               range_scale=range_mode_scale(cfg['range_mode']))
    frame_times_s, fn_list = load_video_sync(args.video_sync)
    label_objects = load_image_labels(args.image_labels)
    print(f'Polished GT: {len(gt_list)} windows '
          f'(range as {range_mode_desc(cfg["range_mode"])})')
    print(f'Video sync:  {len(frame_times_s)} frames')
    if label_objects:
        print(f'YOLO labels: {len(label_objects)} frames')

    # ── output dir ────────────────────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── compute device ────────────────────────────────────────────────────────
    try:
        from aerial_isac.sensing.torch_ops import resolve_device

        device = resolve_device(args.device)
    except ImportError:
        print('ERROR: --trace path requires PyTorch (CUDA or CPU). '
              'Install torch, or use --rd-windows with pre-computed maps.',
              file=sys.stderr)
        return 1
    except RuntimeError as error:
        print(f"ERROR: --device {args.device}: {error}", file=sys.stderr)
        return 1
    print(f'Compute device: {device}')

    # ── video reader ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f'WARNING: cannot open video {args.video}; frames will be blank',
              file=sys.stderr)
        cap = None
    out_fps = (float(args.video_fps) if args.video_fps
               else float(cfg['slot_rate_hz']) / float(stride))
    OUT_H, OUT_RDW = 360, 640
    gt_max_gap_s = gt_match_gate_s(gt_list,
                                   float(stride) / float(cfg['slot_rate_hz']))
    print(f'GT match gate: {gt_max_gap_s*1e3:.0f} ms '
          f'(RD frame step {1e3*stride/float(cfg["slot_rate_hz"]):.0f} ms)')

    # ── detector ──────────────────────────────────────────────────────────────
    # CFAR runs on the CPU while the GPU computes the next windows. Its filters
    # release the GIL, so threads scale; the queue is bounded because each
    # full-period map in flight is fft_v x fft_d float32.
    detector = None
    if args.detect:
        detector = WindowDetector(cfg, len(sc_on), cfar_config(args))
        n_workers = min(16, os.cpu_count() or 1)
        det_pool = ThreadPoolExecutor(max_workers=n_workers)
        det_pending: deque = deque()
        print(f"Detection: {detector.cfar}, on {n_workers} threads")

    def _collect_detections(max_pending: int) -> None:
        while len(det_pending) > max_pending:
            idx, fut = det_pending.popleft()
            windows[idx] = windows[idx]._replace(observations=fut.result())

    # ── main loop ─────────────────────────────────────────────────────────────
    # (tai_ns, H [n_rx, M_sc], toa_us)
    window_buf: deque[tuple[int, np.ndarray, float]] = deque(maxlen=W)
    stride_ctr = stride    # emit first window as soon as the buffer is full
    window_idx = 0
    n_records = 0
    n_despread_err = 0
    n_unselected = 0
    n_outside_buffer = 0
    select_ue = UeSelector(cfg)

    all_window_ts: list[float] = []
    # Every window is kept so the snapshots can be picked on where the targets
    # actually are, which is only known once the whole trace has been read.
    windows: list[WindowRecord] = []
    origin_ns: int | None = None

    print(f'Processing trace: {args.trace}')
    with TraceReader(args.trace) as reader:
        for srs_slot, ues, iq_bytes in reader:
            if origin_ns is None:
                origin_ns = srs_slot.timestamp_tai_ns
            if not ues:
                continue
            ue = select_ue(ues)
            if ue is None:
                n_unselected += 1
                continue
            sym = ue.start_sym - srs_slot.srs_cell_start_sym
            if not 0 <= sym < cfg['srs_n_sym_buf']:
                n_outside_buffer += 1
                continue
            n_rx = srs_slot.n_rx_ant_srs
            n_rx = min(n_rx, cfg['n_ant'])

            # Despread
            try:
                H = despread(iq_bytes, n_rx, cfg['srs_n_sym_buf'], x_conj, sc_on, sym)
            except Exception:
                n_despread_err += 1
                continue

            window_buf.append((srs_slot.timestamp_tai_ns, H, float(ue.toa_us)))
            stride_ctr += 1
            n_records += 1

            if len(window_buf) < W or stride_ctr < stride:
                continue
            stride_ctr = 0

            # ── window ready ──────────────────────────────────────────────
            H_arr = np.stack([h for _, h, _ in window_buf], axis=0)  # [W, n_rx, M_sc]
            ta_arr = np.array([t for _, _, t in window_buf], dtype=np.float64)

            # Time of the window's first slot from the trace's first record, the
            # dataset's clock. The labels are keyed the same way, so they and
            # the video frames line up with these instead of sitting half a
            # window away.
            window_ts_s = (window_buf[0][0] - origin_ns) * 1e-9

            all_window_ts.append(window_ts_s)

            # Pad H_arr to requested n_rx if trace has fewer antennas
            if H_arr.shape[1] < cfg['n_ant']:
                pad = np.zeros((W, cfg['n_ant'] - H_arr.shape[1], len(sc_on)),
                               dtype=np.complex64)
                H_arr = np.concatenate([H_arr, pad], axis=1)

            # Corrections (TA + common-mode inter-slot phase), then RD
            win_t = correct_window(H_arr, ta_arr, cfg, device)
            rd_svd2_t, rd_raw_t = window_rd_cubes(win_t, cfg)
            rd_svd2 = export_rd(rd_svd2_t, cfg, n_range)
            rd_raw = export_rd(rd_raw_t, cfg, n_range)

            # GT lookup (fast dict search, no I/O)
            gt_objects = _nearest_gt(gt_list, window_ts_s, max_gap_s=gt_max_gap_s)
            frame_number = nearest_frame_number(frame_times_s, fn_list, window_ts_s)

            # ── accumulate for snapshots + video render (no I/O here) ───────
            windows.append(WindowRecord(
                index=window_idx, time_s=window_ts_s,
                rd_svd2=rd_svd2[0].copy(), rd_raw=rd_raw[0].copy(),
                gt_objects=gt_objects, frame_number=frame_number))
            if detector is not None:
                power = combine_rd(rd_svd2_t, str(cfg['ant_combine'])).float() ** 2
                det_pending.append((len(windows) - 1,
                                    det_pool.submit(detector, power.cpu().numpy())))
                _collect_detections(2 * n_workers)

            window_idx += 1
            if window_idx % 50 == 0:
                elapsed = window_ts_s - all_window_ts[0]
                n_obs = [len(w.observations) for w in windows[-50:]
                         if w.observations is not None]
                print(f'  window {window_idx:5d}  t={elapsed:.1f} s  '
                      f'GT objs={len(gt_objects)}'
                      + (f'  CFAR obs in view/window={np.mean(n_obs):.1f}'
                         if n_obs else ''), flush=True)

    if detector is not None:
        _collect_detections(0)
        det_pool.shutdown()
    print(f'\nMain pass done. Processed {n_records:,} SRS records, '
          f'{window_idx:,} windows.')
    if n_despread_err:
        print(f'WARNING: {n_despread_err:,} slot(s) skipped on despread errors.',
              file=sys.stderr)
    if n_unselected:
        print(f'{n_unselected:,} slot(s) skipped without the selected UE '
              f'(select_start_sym={cfg["select_start_sym"]}, '
              f'comb_offset={cfg["srs_comb_offset"]}, cs={cfg["srs_cyclic_shift"]}).')
    if n_outside_buffer:
        print(f'WARNING: {n_outside_buffer:,} slot(s) skipped: the UE\'s SRS symbol is '
              f'outside the {cfg["srs_n_sym_buf"]}-symbol buffer.', file=sys.stderr)

    # ── keep only the stretch the video actually covers ──────────────────────
    windows = report_video_trim(windows, frame_times_s, fn_list,
                                keep_unsynced=args.keep_unsynced_windows)
    if not windows:
        print('ERROR: no window overlaps the video; check that --video-sync '
              'belongs to this run.', file=sys.stderr)
        return 1

    # ── snapshot selection (needs the whole run to find the busy windows) ────
    track_names = build_track_names(gt_list, label_objects)
    snapshots_saved = write_snapshots(
        windows, out_dir, args.n_snapshots,
        label_objects=label_objects, cap=cap,
        range_axis_m=range_axis_m, velocity_axis_mps=velocity_axis_mps,
        range_mode=cfg['range_mode'], track_names=track_names,
        detector_info=detector.detector_info if detector is not None else None)
    print(f'{len(snapshots_saved)} snapshots in: {out_dir}')

    # ── video render pass (fast: numpy LUT + OpenCV, no matplotlib) ───────────
    if args.video_out:
        render_output_video(windows, cap, range_axis_m, velocity_axis_mps,
                            args.video_out, out_fps, out_h=OUT_H, out_rdw=OUT_RDW,
                            frames_per_entry=1,
                            label_objects=label_objects,
                            range_mode=cfg['range_mode'],
                            track_names=track_names)

    if cap is not None:
        cap.release()

    if not snapshots_saved:
        print('WARNING: no snapshots were saved (trace may be shorter than '
              'window_size × stride).', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
