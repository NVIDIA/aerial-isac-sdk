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

"""Tests for the UE selection, antenna combine and CFAR detection in
``examples/scripts/process_rd_video_sync.py``."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from conftest import OTA_CONFIG, load_offline_module  # noqa: E402

from aerial_isac.sensing.const import SPEED_OF_LIGHT  # noqa: E402


@pytest.fixture(scope="module")
def offline():
    return load_offline_module()


@pytest.fixture(scope="module")
def cfg(offline):
    """The DSP dict the script builds for ota/dapp-001-trace-replay.json (monostatic, 40 m)."""
    args = SimpleNamespace(
        srs_config_idx=None, srs_sequence_id=None, srs_comb_size=None,
        srs_comb_offset=None, srs_cyclic_shift=None, srs_band_start_sc=None,
        srs_n_sym_buf=None, ant_combine=None, range_window=None,
    )
    return offline.load_dsp_config(str(OTA_CONFIG), args)


@pytest.fixture(scope="module")
def detector(offline, cfg):
    from aerial_isac.pipeline.detection import CfarConfig

    return offline.WindowDetector(cfg, 1632, CfarConfig())


def _point_target(cfg, velocity_axis, path_length_m, velocity_mps, peak=1e4):
    """A noise map over the whole delay period with one target on it.

    The target is a separable Blackman x Hann main lobe, so the parabolic
    refinement has a peak of the right shape to fit.
    """
    fft_v, fft_d = int(cfg['fft_size_doppler']), int(cfg['fft_size_delay'])
    bin_m = SPEED_OF_LIGHT / (fft_d * cfg['srs_comb_size'] * cfg['subcarrier_spacing_hz'])
    power = np.random.default_rng(3).exponential(size=(fft_v, fft_d))
    v0 = int(np.argmin(np.abs(velocity_axis - velocity_mps)))
    r0 = int(round(path_length_m / bin_m))
    dv, dr = np.arange(-30, 31), np.arange(-10, 11)
    lobe = np.outer(np.exp(-(dv / 12.0) ** 2), np.exp(-(dr / 4.0) ** 2))
    power[np.ix_((v0 + dv) % fft_v, (r0 + dr) % fft_d)] += peak * lobe
    return power, r0 * bin_m, float(velocity_axis[v0])


def _detector_args(**flags):
    """The detector flags as argparse leaves them, unset unless given."""
    args = dict(cfar_method=None, os_rank=None, pfa=None, grouping=None)
    return SimpleNamespace(**(args | flags))


def _ue(rnti, start_sym=0, comb_offset=0, cyclic_shift=0):
    from aerial_isac.pipeline.e3_trace import SrsUe

    return SrsUe(rnti=rnti, start_sym=start_sym, comb_offset=comb_offset,
                 cyclic_shift=cyclic_shift)


def _selector(offline, cfg, select_start_sym):
    return offline.UeSelector(cfg | {'select_start_sym': select_start_sym,
                                     'srs_comb_offset': 0, 'srs_cyclic_shift': 0})


class TestUeSelector:
    def test_a_seat_takes_the_one_ue_on_its_symbol_and_sequence(self, offline, cfg):
        select = _selector(offline, cfg, 1)
        ues = [_ue(1, start_sym=0), _ue(2, start_sym=1, cyclic_shift=4), _ue(3, start_sym=1)]

        assert select(ues).rnti == 3

    def test_a_seat_skips_a_slot_with_none_or_several(self, offline, cfg):
        select = _selector(offline, cfg, 1)

        assert select([_ue(1, start_sym=0)]) is None
        assert select([_ue(1, start_sym=1), _ue(2, start_sym=1)]) is None

    def test_auto_follows_the_locked_rnti(self, offline, cfg):
        select = _selector(offline, cfg, -1)

        assert select([_ue(5, comb_offset=1), _ue(7), _ue(9)]).rnti == 7
        assert select([_ue(9), _ue(7)]).rnti == 7
        assert select([_ue(9)]) is None

    def test_auto_relocks_after_the_miss_limit(self, offline, cfg):
        select = _selector(offline, cfg, -1)
        select([_ue(7)])

        picks = [select([_ue(9)]) for _ in range(offline.RELOCK_AFTER_MISSES)]

        assert picks[:-1] == [None] * (offline.RELOCK_AFTER_MISSES - 1)
        assert picks[-1].rnti == 9
        assert select([_ue(7), _ue(9)]).rnti == 9


def test_power_sum_combine_is_the_root_sum_of_squares(offline):
    import torch

    rd = torch.tensor([[[3.0, 1.0]], [[4.0, 0.0]]])

    out = offline.combine_rd(rd, 'power_sum')

    np.testing.assert_allclose(out.numpy(), [[5.0, 1.0]])


class TestCfarConfig:
    def test_unset_flags_keep_the_defaults(self, offline):
        from aerial_isac.pipeline.detection import CfarConfig

        assert offline.cfar_config(_detector_args()) == CfarConfig()

    def test_the_flags_select_the_method(self, offline):
        cfar = offline.cfar_config(_detector_args(cfar_method="os", os_rank=0.5, pfa=1e-4))
        assert (cfar.method, cfar.os_rank, cfar.pfa) == ("os", 0.5, 1e-4)

    def test_a_refused_value_exits_with_the_reason(self, offline):
        with pytest.raises(SystemExit, match="os_rank must lie in"):
            offline.cfar_config(_detector_args(os_rank=1.5))


class TestWindowDetector:
    def test_reports_a_target_in_the_runs_range_mode(self, offline, cfg, detector):
        _r, velocity_axis, _n = offline.build_rd_axes(cfg)
        power, path_m, vel = _point_target(cfg, velocity_axis, 50.0, 1.5)

        rows = detector(power)

        assert rows.shape == (1, 3)
        # ota/dapp-001-trace-replay.json is monostatic: half the bistatic path length.
        assert rows[0, 0] == pytest.approx(path_m / 2, abs=0.2)
        assert rows[0, 1] == pytest.approx(vel, abs=0.05)
        assert 1e3 < rows[0, 2]

    def test_drops_targets_beyond_the_plotted_range(self, offline, cfg, detector):
        _r, velocity_axis, _n = offline.build_rd_axes(cfg)
        # 100 m of path is 50 m monostatic, past the config's 40 m view.
        power, _path, _vel = _point_target(cfg, velocity_axis, 100.0, 1.5)

        assert detector(power).shape == (0, 3)

    def test_records_the_settings_but_not_the_last_maps_counts(self, offline, cfg, detector):
        _r, velocity_axis, _n = offline.build_rd_axes(cfg)
        detector(_point_target(cfg, velocity_axis, 50.0, 1.5)[0])

        assert detector.detector_info['pfa'] == 1e-6
        assert 'n_groups' not in detector.detector_info
