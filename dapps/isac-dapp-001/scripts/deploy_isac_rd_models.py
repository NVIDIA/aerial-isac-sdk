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
# ISAC dApp Model Deployment for Triton
#
# Generates a single Triton model directory:
#   - isac_rd: Python backend (SRS LS-from-IQ range-Doppler + PDP DSP)
#
# Reads DSP knobs from arguments (forwarded by deploy_models.sh from
# e3_config.json) and bakes them into config.pbtxt as model parameters.
# Output rd_per_ant/pdp_per_ant dims are pre-computed so the C++ side can read
# them from Triton metadata at startup with no DSP duplication.

import argparse
import json
import shutil
import sys
from pathlib import Path

from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.corrections import Corrections
from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes


def _pbtxt_param(key, value):
    """Render one Triton parameters{key:..., value{string_value:...}} block."""
    return (
        f'parameters: {{\n'
        f'  key: "{key}"\n'
        f'  value: {{ string_value: "{value}" }}\n'
        f'}}\n'
    )


def write_rd_model(base_dir: Path, src_model_py: Path, params: dict) -> None:
    model_dir = base_dir / 'isac_rd'
    version_dir = model_dir / '1'
    version_dir.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(src_model_py, version_dir / 'model.py')

    # One map per antenna; the C++ side reads the dims back from Triton metadata.
    n_ant = int(params['n_ant'])
    n_doppler = int(params['fft_size_doppler'])
    n_range = compute_srs_rd_axes(
        int(params['fft_size_delay']), n_doppler,
        float(params['subcarrier_spacing_hz']), int(params.get('srs_comb_size', 2)),
        float(params['slot_rate_hz']), SPEED_OF_LIGHT / float(params['carrier_freq_hz']),
        range_mode=str(params.get('range_mode', 'monostatic')),
        range_max_m=float(params['range_max_m']),
    )['n_range']

    # Input contract. Input ORDER is the C++ positional scalar contract
    # (isac_app.cpp push_scalar indices: 1 sfn_slot, 2 ta_us, 3 n_rx_srs, 4 srs_sym).
    # channel_data is the raw int16 srs_iq grid (the model reinterprets fp16 and
    # despreads); n_rx_srs arrives as a scalar. srs_sym is the selected UE's
    # symbol row in the grid, always inside [0, srs_n_sym_buf).
    input_block = (
        'input [\n'
        '  { name: "channel_data" data_type: TYPE_INT16 dims: [ -1 ] }\n'
        ']\n'
        'input [\n'
        '  { name: "sfn_slot" data_type: TYPE_INT32 dims: [ 1 ] }\n'
        ']\n'
        'input [\n'
        '  { name: "ta_us"  data_type: TYPE_FP32 dims: [ 1 ] }\n'
        ']\n'
        'input [\n'
        '  { name: "n_rx_srs" data_type: TYPE_INT32 dims: [ 1 ] }\n'
        ']\n'
        'input [\n'
        '  { name: "srs_sym" data_type: TYPE_INT32 dims: [ 1 ] }\n'
        ']\n'
    )

    pbtxt = (
        'name: "isac_rd"\n'
        'backend: "python"\n'
        'max_batch_size: 0\n'
        '\n'
        + input_block +
        '\n'
        f'output [\n'
        f'  {{ name: "rd_per_ant" data_type: TYPE_FP32 '
        f'dims: [ {n_ant}, {n_doppler}, {n_range} ] }}\n'
        f']\n'
        f'output [\n'
        f'  {{ name: "pdp_per_ant" data_type: TYPE_FP32 '
        f'dims: [ {n_ant}, {n_range} ] }}\n'
        f']\n'
        'output [\n'
        '  # status = [code, n_filled, window_size, stride_ctr, window_stride]\n'
        '  { name: "status" data_type: TYPE_INT32 dims: [ 5 ] }\n'
        ']\n'
        '\n'
        'instance_group [ { count: 1 kind: KIND_GPU } ]\n'
        '\n'
    )
    # Bake every DSP knob the model reads.
    for k, v in params.items():
        pbtxt += _pbtxt_param(k, v)

    (model_dir / 'config.pbtxt').write_text(pbtxt)
    print("  isac_rd:")
    print(f"    model.py:     {version_dir / 'model.py'}")
    print(f"    config.pbtxt: {model_dir / 'config.pbtxt'}")
    print(f"    rd_per_ant dims:  [{n_ant}, {n_doppler}, {n_range}]")
    print(f"    pdp_per_ant dims: [{n_ant}, {n_range}]")


def main() -> int:
    ap = argparse.ArgumentParser(description='Deploy isac_rd model to Triton.')
    ap.add_argument('--base-dir', default='/models')
    ap.add_argument('--model-template', default=None,
                    help='Path to isac_rd_model.py (default: alongside this script).')

    # DSP knobs (forwarded into config.pbtxt as string parameters).
    ap.add_argument('--n-ant',                   type=int,   default=4)
    ap.add_argument('--window-size',             type=int,   default=40)
    ap.add_argument('--window-stride',           type=int,   default=50)
    ap.add_argument('--fft-size-delay',          type=int,   default=16384)
    ap.add_argument('--fft-size-doppler',        type=int,   default=256)
    ap.add_argument('--clutter',                 default='svd')
    ap.add_argument('--svd-num-clutter',         type=int,   default=2)
    ap.add_argument('--gram-fp64',               default='false')
    ap.add_argument('--cuda-graph',              default='true')
    ap.add_argument('--slow-time-window',        default='blackman')
    ap.add_argument('--range-window',            default='hann')
    ap.add_argument('--velocity-notch-bins',     type=int,   default=0)
    ap.add_argument('--range-max-m',             type=float, default=150.0)
    ap.add_argument('--range-mode',              default='monostatic')
    ap.add_argument('--carrier-freq-hz',         type=float, default=3.65e9)
    ap.add_argument('--subcarrier-spacing-hz',   type=float, default=30000.0)
    ap.add_argument('--bistatic-angle-deg',      type=float, default=0.0)
    ap.add_argument('--slot-rate-hz',            type=float, default=400.0)
    ap.add_argument('--max-slot-gap',            type=int,   default=5)
    ap.add_argument('--corrections',             type=json.loads, default={},
                    help="the app config's corrections block, as JSON")
    ap.add_argument('--srs-sequence-id',         type=int, default=0)
    ap.add_argument('--srs-config-idx',          type=int, default=0)
    ap.add_argument('--srs-comb-size',           type=int, default=2)
    ap.add_argument('--srs-comb-offset',         type=int, default=0)
    ap.add_argument('--srs-cyclic-shift',        type=int, default=0)
    ap.add_argument('--srs-band-start-sc',       type=int, default=0)
    ap.add_argument('--srs-n-sym-buf',           type=int, default=6)
    ap.add_argument('--verbose',                 default='false')

    args = ap.parse_args()

    src = Path(args.model_template) if args.model_template \
          else Path(__file__).resolve().parent / 'isac_rd_model.py'
    if not src.exists():
        print(f"Error: model template not found: {src}", file=sys.stderr)
        return 1
    try:
        corrections = Corrections.from_dict(args.corrections)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if corrections.phase_mode == 'ref_tap':
        print("Error: isac_rd does not support corrections.phase.mode 'ref_tap'", file=sys.stderr)
        return 1

    params = {
        'n_ant':                  args.n_ant,
        'window_size':            args.window_size,
        'window_stride':          args.window_stride,
        'fft_size_delay':         args.fft_size_delay,
        'fft_size_doppler':       args.fft_size_doppler,
        'clutter':                args.clutter,
        'svd_num_clutter':        args.svd_num_clutter,
        'gram_fp64':              args.gram_fp64,
        'cuda_graph':             args.cuda_graph,
        'slow_time_window':       args.slow_time_window,
        'range_window':           args.range_window,
        'velocity_notch_bins':    args.velocity_notch_bins,
        'range_max_m':            args.range_max_m,
        'range_mode':             args.range_mode,
        'carrier_freq_hz':        args.carrier_freq_hz,
        'subcarrier_spacing_hz':  args.subcarrier_spacing_hz,
        'bistatic_angle_deg':     args.bistatic_angle_deg,
        'slot_rate_hz':           args.slot_rate_hz,
        'max_slot_gap':           args.max_slot_gap,
        'ta_mode':                corrections.ta_mode,
        'ta_max_abs_us':          float(corrections.ta_max_abs_us),
        'phase_mode':             corrections.phase_mode,
        'phase_zero_doppler_anchor': str(corrections.zero_doppler_anchor).lower(),
        'phase_gamma_gate':       str(corrections.gamma_gate).lower(),
        'phase_coherence_threshold': float(corrections.coherence_threshold),
        'srs_sequence_id':        args.srs_sequence_id,
        'srs_config_idx':         args.srs_config_idx,
        'srs_comb_size':          args.srs_comb_size,
        'srs_comb_offset':        args.srs_comb_offset,
        'srs_cyclic_shift':       args.srs_cyclic_shift,
        'srs_band_start_sc':      args.srs_band_start_sc,
        'srs_n_sym_buf':          args.srs_n_sym_buf,
        'verbose':                args.verbose,
    }

    base = Path(args.base_dir)
    base.mkdir(parents=True, exist_ok=True)

    print('=' * 70)
    print('ISAC dApp Model Deployment')
    print('=' * 70)
    print(f'  Model repo: {base}')
    print(f'  Template:   {src}')
    print(f'  Params:     {json.dumps(params, default=str)}')
    print('=' * 70)

    write_rd_model(base, src, params)

    print('\nDeployment complete: isac_rd (Python backend, SRS-IQ range-Doppler + PDP).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
