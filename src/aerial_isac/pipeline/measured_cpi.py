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

"""One CPI of a measured UE's SRS CSI, from its raw comb CSI to observations.

The processing every measured application shares: the offline detection over a
capture (:mod:`aerial_isac.pipeline.run_measured_detection`), its figures
(:mod:`aerial_isac.pipeline.plot_channel`) and the real-time detector
(:mod:`aerial_isac.pipeline.realtime_detection`). They differ in where a CPI's CSI comes
from -- a capture read in bulk, or slots arriving one at a time -- and hand it
here as a :class:`Cpi`. :func:`cpi_map` turns it into a range-Doppler power
map and :func:`detect_cpi` into observations.

For slots arriving one at a time, :class:`SlotRing` gathers them into the CPIs
the offline sweep would take, :func:`process_cpi` processes one and times it, and
:func:`warm_up` gets a device up to speed before the first. A live receiver,
such as a dApp's model, imports them from here, which brings none of the
applications' capture readers, results writers or plotting.

On a device
-----------
A CPI is processed where its arrays are: in numpy for numpy arrays, and on a
torch device, such as a GPU, for tensors there, which never leave it. Every
step is the same code either way (see :mod:`aerial_isac.sensing._backend`); only the
observations, the direct path's range and the peaks they are measured at come
back to the host. Putting the CSI there is the caller's:
:attr:`CpiSettings.device` records where an application chose to.

Range scale
-----------
Path lengths are reported on the scale the UE's synchronisation gives them,
with no reference removed: the TX/RX chain delay, what is left of the timing
advance after its correction, and the direct path's own length all stay in the
numbers. That offset is one constant per link for as long as the
synchronisation holds, which is a single parameter for a tracker to estimate,
rather than something to guess per CPI from which static tap looks like the
direct path.

The delay axis is cyclic, and the synchronisation puts the direct path just
below zero on it, so the axis is centred -- it runs from minus to plus half the
unambiguous path length -- to keep the room's returns contiguous rather than
split across the wrap. That is why the reported window has a lower edge,
``plot.min_range_plot``.

A UE's ports
------------
The channels of the transmissions sharing the UE's comb are separated first
(next section). The UE's own ports then each get their own
phase compensation and range-Doppler cube, and their power is summed with the
antennas'. They share the UE's motion, so a return has the same Doppler on
every port, but not quite its timing: each RF chain adds its own delay, so each
port is first delayed onto port 0's direct path (:func:`align_ports`). A return
then lands in the same cell on every port, and only its phase differs, which a
power sum ignores. Another UE's transmissions are dropped.

The transmissions on a UE's comb
--------------------------------
The CSI of a measured UE is the pilot despread with the UE's first port's
sequence, which is not only that port's channel. Every transmission on the same
comb, symbol and base sequence -- the UE's other SRS ports, and any UE
co-scheduled with it -- differs from it by a cyclic shift alone, so despreads
to its own channel, displaced along the cyclic delay axis by that shift. The
SRS configuration says where: :func:`comb_occupants`.

Those channels are disjoint in delay, but not in what the phase compensation
estimates. It takes one phase step per slot from the band-wide correlation of
consecutive slots, ``sum_f H_t(f) H*_{t-1}(f)``, whose angle is exact for one
transmitter however many paths it has. With two, ``H = e^{j phi_0} G_0 +
e^{j phi_1} G_1``, the cross terms cancel over the band and the correlation is
``P_0 e^{j dphi_0} + P_1 e^{j dphi_1}``: a power-weighted mixture of two
drifts. Two transmitters, or two ports behind two RF chains, do not drift
together, so the step taken is wrong by an amount that changes slot to slot,
and the error spreads the direct path, the strongest return, across every
Doppler bin.

So the channels are separated first, after the timing-advance correction --
which moves them all alike -- and before the phase compensation: each is
moved to zero delay and kept from a timing margin before its own zero to the
same margin before the next one's, the room its multipath has
(:func:`occupant_windows`, :func:`separate_comb_occupants`).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from aerial_isac.pipeline.detection import (
    ObservationSet,
    combine_antennas,
    compute_rd_cube,
    detect_in_window,
    full_range_ambiguity,
    neural_mti_cfar,
    neural_mti_map,
    oversampled_fft_size,
)
from aerial_isac.pipeline.detection_config import DetectionConfig, PreprocessingConfig
from aerial_isac.sensing import _backend
from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.corrections import (
    Corrections,
    correct_phase,
    correct_timing_advance,
    delay_gate,
)
from aerial_isac.sensing.delay import (
    centre_delay_axis,
    centred_range_bins,
    delay_shift,
    delay_window_taps,
    first_arrival_in_profile,
    first_arrival_range,
    static_delay_profile,
)
from aerial_isac.sensing.preproc import grid_misfit
from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes
from aerial_isac.sensing.srs_pilot import SRS_CS_MAX

FIRST_PATH_MARGIN_DB = 6.0
"""How far below the strongest static return the line-of-sight estimate looks
for an earlier one. The direct path is the first arrival -- nothing reaches
the receiver sooner -- but not always the strongest: the static channel can
hold two copies of itself a sample or more apart when the UE's timing steps
within a CPI, and the later copy is as strong. Within this margin of the
strongest, the earliest peak is taken; well clear of the Hann taper's -31 dB
sidelobes, so a sidelobe is never taken for an arrival."""

LOS_OVERSAMPLING = 8.0
"""Least delay-IFFT oversampling of the line-of-sight estimate, rounded up to a
power of two: bins a fraction of a resolution cell apart, so the parabolic
refinement interpolates rather than extrapolates, and a grid of its own, so the
estimate does not change with the detector's FFT size."""


# ---------------------------------------------------------------------------
# The transmissions that share a UE's comb, and separating their channels
# ---------------------------------------------------------------------------

DEFAULT_TIMING_MARGIN_M = 100.0
"""How far before its synchronisation zero a transmission's direct path is
allowed to arrive, as path length. Wider than the direct path's distance below
zero on any link seen so far, some 40 m; a transmission's channel is kept from
this far before its zero to this far before the next one's."""


@dataclass(frozen=True)
class CombOccupant:
    """One transmission that the despreading of a UE puts on its delay axis."""

    label: str
    """``"port 0"``, ``"port 1"``, ... for the UE's own ports; ``"UE <IMSI> port <n>"``
    for another UE's."""
    arrival: float
    """Where its synchronisation zero lands, as a fraction of the unambiguous
    delay in ``[0, 1)``; 0 for the UE's first port."""
    port: int | None
    """The UE's own port number, ``None`` for another UE's transmission."""


def _base_sequence(ue):
    """What identifies a UE's base Zadoff-Chu sequence.

    Without hopping, the sequence group is ``sequence_id mod 30`` (TS 38.211
    section 6.4.1.4.2), so two ids 30 apart send the same pilot; with hopping,
    the group changes per slot from a seed the id alone sets.
    """
    return ue.sequence_id % 30 if ue.group_or_sequence_hopping == 0 else ("hopping", ue.sequence_id)


def comb_occupants(ue, streams) -> list[CombOccupant]:
    """Every transmission the despreading of ``ue`` puts on its delay axis.

    The pilot is despread with the UE's first port's sequence, which puts that
    port's channel at zero. Every other transmission on the same comb, symbol
    and base sequence despreads to its own channel, displaced by its cyclic
    shift's difference ``d`` from the first port's: ``-d / n_SRS^cs,max`` of
    the unambiguous delay. They are

    - the UE's other ports, ``n_SRS^cs,max / N_ap`` shifts apart (TS 38.211
      section 6.4.1.4.2), counted from :attr:`UeStream.max_ant_ports` because a
      UE may add a port partway through a capture;
    - every port of another UE co-scheduled with it -- sharing records -- on
      that comb, symbol and base sequence.

    Where the specification splits four ports across two combs, they are
    counted as if they shared one, which can only narrow the windows.

    Parameters
    ----------
    ue : UeStream
        Its :attr:`~UeStream.record_index` limits which records another UE must
        share to count: the CPI's, to count only who was there.
    streams : sequence of UeStream
        The capture's UEs, ``ue`` among them, matched by IMSI and RNTI.

    Returns
    -------
    list of CombOccupant
        By arrival, so the UE's first port, at 0, comes first.

    Raises
    ------
    ValueError
        For a comb size the specification has no cyclic shifts for.
    """
    if ue.comb_size not in SRS_CS_MAX:
        raise ValueError(f"no n_SRS^cs,max for comb size {ue.comb_size}")
    cs_max = SRS_CS_MAX[ue.comb_size]
    occupants = []
    for other in streams:
        itself = (other.imsi, other.rnti) == (ue.imsi, ue.rnti)
        shares = itself or (
            (other.comb_size, other.comb_offset, other.symbol_index)
            == (ue.comb_size, ue.comb_offset, ue.symbol_index)
            and _base_sequence(other) == _base_sequence(ue)
            and np.intersect1d(other.record_index, ue.record_index).size
        )
        if not shares:
            continue
        for port in range(other.max_ant_ports):
            shift = other.cyclic_shift - ue.cyclic_shift + cs_max * port / other.max_ant_ports
            occupants.append(
                CombOccupant(
                    label=f"port {port}" if itself else f"UE {other.imsi or other.rnti} port {port}",
                    arrival=round((-shift / cs_max) % 1.0, 9),
                    port=port if itself else None,
                )
            )
    # Own ports before others at the same arrival, so a collision with the
    # first port leaves it first, for occupant_windows to refuse.
    return sorted(occupants, key=lambda o: (o.arrival, o.port is None))


def occupant_windows(occupants, unambiguous_m: float, margin_m: float) -> list[tuple[float, float]]:
    """The path lengths that belong to each comb occupant, in its own frame.

    A channel starts at its direct path, which the synchronisation puts at most
    ``margin_m`` before the occupant's zero, and trails after it, so its window
    runs from ``margin_m`` before its zero to ``margin_m`` before the next
    occupant's, round the cyclic axis -- all the room there is for its
    multipath, rather than the half a symmetric window would leave.

    Parameters
    ----------
    occupants : sequence of CombOccupant
        :func:`comb_occupants`, by arrival.
    unambiguous_m : float
        The unambiguous path length.
    margin_m : float
        How far before its zero a direct path may arrive.

    Returns
    -------
    list of tuple of float
        ``(start_m, stop_m)`` per occupant, path lengths from its own zero; one
        occupant's window is the whole axis.

    Raises
    ------
    ValueError
        When the margin is negative, which would gate out each direct path;
        when two occupants land at the same place, so cannot be separated; or
        when the margin leaves one no window.
    """
    if not 0 <= margin_m:
        raise ValueError(f"the margin must be non-negative, got {margin_m:g} m")
    arrivals = [o.arrival for o in occupants]
    windows = []
    for i, occupant in enumerate(occupants):
        # A lone occupant's next is itself, a whole axis on.
        gap = 1.0 if len(arrivals) == 1 else (arrivals[(i + 1) % len(arrivals)] - arrivals[i]) % 1.0
        if gap == 0.0:
            raise ValueError(
                f"{occupant.label} and {occupants[(i + 1) % len(occupants)].label} land together"
            )
        if not margin_m < gap * unambiguous_m:
            raise ValueError(
                f"a margin of {margin_m:g} m leaves {occupant.label} no window: the next transmission "
                f"is {gap * unambiguous_m:.0f} m away"
            )
        windows.append((-margin_m, gap * unambiguous_m - margin_m))
    return windows


def separate_comb_occupants(h, occupants, windows, tone_spacing_hz: float) -> list:
    """One channel estimate per comb occupant, each moved to zero delay.

    Despread with the UE's first port's sequence, the CSI holds every
    occupant's channel, each at its own arrival. Each is moved to zero by the
    phase ramp that undoes its cyclic shift and windowed to its own path
    lengths, which is exact on the taps it keeps.

    Parameters
    ----------
    h : array_like or torch.Tensor
        Comb CSI ``[..., M_sc]``, its timing advance taken out. A tensor is
        separated on its device.
    occupants : sequence of CombOccupant
    windows : sequence of tuple of float
        :func:`occupant_windows`.
    tone_spacing_hz : float

    Returns
    -------
    list of np.ndarray or torch.Tensor
        Same order as ``occupants``, each ``h``'s shape and kind.
    """
    xp, like = _backend.array_namespace(h)
    h = xp.asarray(h)
    n_tones = h.shape[-1]
    channels = []
    for occupant, window_m in zip(occupants, windows, strict=True):
        # Advanced by its arrival, a whole number of cyclic shifts, to zero.
        moved = delay_shift(h, -occupant.arrival / tone_spacing_hz, tone_spacing_hz)
        keep = xp.asarray(delay_window_taps(n_tones, tone_spacing_hz, window_m), device=like["device"])
        channels.append(delay_gate(moved, keep))
    return channels


@dataclass(frozen=True)
class CpiSettings:
    """How every CPI of a run is processed: the shared detection config and
    the link's radio parameters, in one object so a worker process is handed
    exactly what the main process would have used."""

    processing: DetectionConfig
    carrier_hz: float
    scs_hz: float
    corrections: Corrections = Corrections()
    timing_margin_m: float = DEFAULT_TIMING_MARGIN_M
    device: str = "cpu"
    """Where the application processes its CPIs: ``"cpu"`` in numpy, anything
    else a torch device. The processing follows the arrays it is handed; this
    is what the application hands it, and what its results record."""

    @property
    def wavelength_m(self) -> float:
        return SPEED_OF_LIGHT / self.carrier_hz

    @property
    def direct_path_window_m(self) -> tuple[float, float]:
        """Path lengths the direct path is searched over: from the timing
        margin before zero, where the synchronisation can put it at the
        earliest, to the end of the reported window. Not the reported window's
        start, which may lie after the direct path, just below zero."""
        return -float(self.timing_margin_m), float(self.processing.plot.max_range_plot)


@dataclass(frozen=True)
class Cpi:
    """One CPI of one UE's raw comb CSI, and what processing it needs to know
    about the UE."""

    h: Any
    """Raw comb CSI ``[n_rx_ant, n_slots, M_sc]``, a numpy array or a tensor."""
    toa_us: Any
    """The UE's time-of-arrival measurement per slot, ``[n_slots]``, of
    :attr:`h`'s kind and on its device."""
    comb_size: int
    occupants: tuple[CombOccupant, ...]
    """:func:`comb_occupants` of the UE over these
    slots: who else shared its comb, port 0 first."""
    slot_rate_hz: float

    def tone_spacing_hz(self, scs_hz: float) -> float:
        """Spacing of the comb tones: the subcarrier spacing times the comb size."""
        return scs_hz * self.comb_size


def rd_axes(
    pre: PreprocessingConfig, n_tones: int, n_slots: int, *, cpi: Cpi, settings: CpiSettings
) -> dict:
    """Range-Doppler axes of one CPI, the range labels centred.

    The same axis builder the RT app uses, so the bins, the resolutions and the
    window broadening are computed identically; only the range labels differ,
    being centred to match :func:`aerial_isac.sensing.delay.centre_delay_axis`.
    """
    axes = compute_srs_rd_axes(
        pre.fft_size_delay(n_tones),
        pre.fft_size_doppler(n_slots),
        settings.scs_hz,
        cpi.comb_size,
        cpi.slot_rate_hz,
        settings.wavelength_m,
        range_mode="bistatic",
        num_tones=n_tones,
        num_slots=n_slots,
        range_window=pre.range_window,
        slow_time_window=pre.slow_time_window,
        velocity_mode="range_rate",
    )
    axes["range_bins"] = centred_range_bins(axes["range_bins"])
    return axes


def ta_corrected_csi(h, toa_us, tone_spacing_hz: float, corrections: Corrections):
    """A CPI of a UE's raw comb CSI with its timing advance taken back out.

    So the delay axis does not jump when the network adjusts the UE's timing:
    every transmission on the comb moves together, and lands where the
    capture's SRS configuration says it should.

    Parameters
    ----------
    h : array_like or torch.Tensor
        Comb CSI ``[n_rx_ant, n_slots, M_sc]`` as
        :meth:`aerial_isac.pipeline.capture.SrsCapture.read_csi` returns it.
    toa_us : array_like or torch.Tensor
        The UE's per-record time-of-arrival measurements, ``[n_slots]``, of
        ``h``'s kind.
    tone_spacing_hz : float
        Subcarrier spacing times the comb size.
    corrections : Corrections
        Its ``timing_advance`` settings say how the TA is taken out.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``[n_rx_ant, n_slots, M_sc]``.
    """
    xp, _like = _backend.array_namespace(h)
    win = correct_timing_advance(
        xp.permute_dims(xp.asarray(h), (1, 0, 2)), toa_us, tone_spacing_hz, corrections)
    return xp.permute_dims(win, (1, 0, 2))


def phase_corrected_csi(h, *, corrections: Corrections, fft_size_delay: int):
    """A CPI of one transmitter's comb CSI with its per-slot phase drift aligned.

    The one knob that decides how much of the CPI is coherent: residual drift
    spreads a *static* return across Doppler, which is indistinguishable from
    a moving target and buries one.

    The estimate is one phase step per slot boundary, from the band-wide
    correlation of consecutive slots, which is exact for any number of paths
    that share one oscillator. It is not for two transmitters whose phases
    drift apart, so ``h`` must hold one: see
    :func:`separate_comb_occupants`.

    Parameters
    ----------
    h : array_like or torch.Tensor
        Comb CSI ``[n_rx_ant, n_slots, M_sc]`` of one transmitter.
    corrections : Corrections
        Its ``phase`` settings say how the drift is estimated.
    fft_size_delay : int
        Delay-IFFT size the ``ref_tap`` mode searches on.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``[n_rx_ant, n_slots, M_sc]``, complex64.
    """
    xp, like = _backend.array_namespace(h)
    win = correct_phase(
        xp.permute_dims(xp.asarray(h), (1, 0, 2)),
        corrections,
        fft_delay=int(fft_size_delay),
        range_keep=xp.ones(int(fft_size_delay), dtype=xp.bool, device=like["device"]),
    )
    return xp.astype(xp.permute_dims(win, (1, 0, 2)), xp.complex64)


def centred_ports(cpi: Cpi, settings: CpiSettings) -> list:
    """The CPI's CSI, one channel per SRS port of the UE, each corrected and
    with the delay axis centred.

    Corrected in three steps: the timing advance is taken out, the channels of
    the transmissions sharing the UE's comb are separated (see
    :mod:`aerial_isac.pipeline.measured_cpi`), and each of the UE's own ports has its
    phase drift aligned on its own, since each drifts with its own RF chain.

    Returns
    -------
    list of np.ndarray or torch.Tensor
        ``[n_rx_ant, n_slots, M_sc]`` per port, port 0 first; one entry when
        nothing else shares the comb. Of :attr:`Cpi.h`'s kind.

    Raises
    ------
    ValueError
        When the reported window reaches past a port's channel, or the comb's
        transmissions cannot be separated.
    """
    h = cpi.h
    tone_spacing_hz = cpi.tone_spacing_hz(settings.scs_hz)
    h_ta = ta_corrected_csi(h, cpi.toa_us, tone_spacing_hz, settings.corrections)
    occupants = cpi.occupants
    ports = [h_ta]
    if 1 < len(occupants):
        windows = occupant_windows(occupants, SPEED_OF_LIGHT / tone_spacing_hz, settings.timing_margin_m)
        plot = settings.processing.plot
        for occupant, (_, stop_m) in zip(occupants, windows, strict=True):
            if occupant.port is not None and stop_m < plot.max_range_plot:
                raise ValueError(
                    f"the reported path lengths reach {plot.max_range_plot:g} m, past "
                    f"{occupant.label}'s channel, which ends at {stop_m:.0f} m"
                )
        channels = separate_comb_occupants(h_ta, occupants, windows, tone_spacing_hz)
        # Another UE's transmissions are dropped; the UE's own ports are kept,
        # port 0 first, since comb_occupants sorts it to the front.
        ports = [channel for channel, o in zip(channels, occupants, strict=True) if o.port is not None]
    fft_size_delay = settings.processing.preprocessing.fft_size_delay(h.shape[2])
    # Centre the delay axis, so the returns either side of the synchronisation
    # point -- the direct path sits just below it -- are contiguous rather than
    # split across the cyclic wrap. Applied to the CSI, so the detector's map
    # and the figure's finer one are centred identically whatever their grids.
    centred = [
        centre_delay_axis(
            phase_corrected_csi(port, corrections=settings.corrections, fft_size_delay=fft_size_delay)
        )
        for port in ports
    ]
    return align_ports(centred, tone_spacing_hz, window_m=settings.direct_path_window_m)


def los_range(h_centred, tone_spacing_hz: float, *, window_m) -> float:
    """The line-of-sight path's ``range_m``: where the direct path sits on the
    map's path-length axis, on the same scale as the observations.

    :func:`aerial_isac.sensing.delay.first_arrival_range` on a grid
    :data:`LOS_OVERSAMPLING` times finer than the tones, within
    :data:`FIRST_PATH_MARGIN_DB` of the strongest return.

    Observations' path lengths carry the synchronisation's offset, so it is
    this that turns one into a place in the room: ``range_m - los_range_m`` is
    the excess path over the direct path, ``R_TX + R_RX`` less the baseline.

    Parameters
    ----------
    h_centred : array_like or torch.Tensor
        Corrected CSI with its delay axis centred, ``[n_rx_ant, n_slots, M_sc]``.
    tone_spacing_hz : float
        Spacing of the comb tones.
    window_m : tuple of float
        Shortest and longest path length searched.
    """
    return first_arrival_range(
        h_centred,
        tone_spacing_hz,
        window_m=window_m,
        n_fft=oversampled_fft_size(h_centred.shape[-1], LOS_OVERSAMPLING, True),
        margin_db=FIRST_PATH_MARGIN_DB,
    )


def align_ports(ports, tone_spacing_hz: float, *, window_m) -> list:
    """Delay every port's channel so its direct path lands on port 0's.

    The ports of one UE do not arrive together: each RF chain adds its own
    delay, tens of metres of path length apart on some UEs, so the same return
    sits in different delay cells on each port until they are aligned. Each
    port is delayed by the difference of its :func:`los_range` from port 0's,
    in this CPI, by a phase ramp over the tones, which moves it exactly.

    Parameters
    ----------
    ports : sequence of array_like or torch.Tensor
        Centred CSI ``[n_rx_ant, n_slots, M_sc]`` per port, port 0 first.
    tone_spacing_hz : float
        Spacing of the comb tones.
    window_m : tuple of float
        Path lengths the direct path is searched in.

    Returns
    -------
    list of np.ndarray or torch.Tensor
        The ports, port 0 unchanged.
    """
    if len(ports) < 2:
        return list(ports)
    reference_m = los_range(ports[0], tone_spacing_hz, window_m=window_m)
    aligned = [ports[0]]
    for port in ports[1:]:
        delay_m = reference_m - los_range(port, tone_spacing_hz, window_m=window_m)
        aligned.append(delay_shift(port, delay_m / SPEED_OF_LIGHT, tone_spacing_hz))
    return aligned


def los_range_of_ports(ports, *, comb_size: int, settings: CpiSettings) -> float:
    """:func:`los_range` of one snapshot's :func:`centred_ports`, searched over
    :attr:`CpiSettings.direct_path_window_m`, with the ports' delay profiles
    summed as the antennas' are."""
    xp, _like = _backend.array_namespace(*ports)
    return los_range(
        xp.concat(list(ports), axis=0),
        settings.scs_hz * comb_size,
        window_m=settings.direct_path_window_m,
    )


def port_power(ports, pre: PreprocessingConfig, *, slot_rate_hz: float):
    """The range-Doppler power map of a UE's ports, summed over antennas and ports.

    Each port gets its own cube, so the static spatial null of
    ``pre.static_spatial_null_rank`` is taken across that port's receive antennas
    alone: the ports' static channels differ, and their skirts are spread by
    independent phase noise.

    Parameters
    ----------
    ports : sequence of array_like or torch.Tensor
        :func:`centred_ports`.
    pre : PreprocessingConfig
    slot_rate_hz : float
        Slow-time sampling rate, which puts the clutter band in Hz on the slots.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``[n_doppler, n_delay]``, as :func:`aerial_isac.pipeline.detection.combine_antennas`.
    """
    return sum(combine_antennas(compute_rd_cube(port, pre, slot_rate_hz=slot_rate_hz)) for port in ports)


def cpi_map(cpi: Cpi, pre: PreprocessingConfig, settings: CpiSettings):
    """One CPI of a UE's raw CSI, to its range-Doppler power map.

    The one place a CPI is processed, so the detector's map and the figures'
    cannot drift apart: they differ only in ``pre``, the figures drawing on a
    finer grid (:func:`aerial_isac.pipeline.plot_channel.plot_preprocessing`).

    Parameters
    ----------
    cpi : Cpi
    pre : PreprocessingConfig
        The transforms and clutter suppression the map is made with.
    settings : CpiSettings

    Returns
    -------
    ports : list of np.ndarray or torch.Tensor
        :func:`centred_ports`.
    axes : dict
        The map's axes, from :func:`rd_axes`.
    power : np.ndarray or torch.Tensor
        :func:`port_power`, ``[n_doppler, n_delay]``, of :attr:`Cpi.h`'s kind.
    """
    ports = centred_ports(cpi, settings)
    axes = rd_axes(pre, ports[0].shape[2], ports[0].shape[1], cpi=cpi, settings=settings)
    # The same chain the RT app runs, on the same config objects. Sionna is
    # never reached: `aerial_isac.pipeline.detection` builds the cubes itself
    # rather than depending on `aerial_isac.pipeline.rt.radar_processing`, precisely
    # so this import stays clean.
    return ports, axes, port_power(ports, pre, slot_rate_hz=cpi.slot_rate_hz)


def neural_mti_stage(settings: CpiSettings, *, slot_rate_hz: float):
    """A new NeuralMTI stage for ``settings.processing.neural_mti``, or ``None`` when it is off.

    The caller owns it and passes it to :func:`detect_cpi` (or
    :func:`process_cpi`): it holds the loaded model and each link's history of
    earlier CPIs, so one stage serves one run, whose CPIs of a link come in time
    order. A second run, or a worker process, builds its own. A stage is not
    safe for concurrent calls on one link.
    """
    nm = settings.processing.neural_mti
    if nm is None:
        return None
    from aerial_isac.pipeline.neural_mti.stage import NeuralMtiStage

    plot = settings.processing.plot
    return NeuralMtiStage.for_run(
        nm,
        settings.processing.preprocessing,
        carrier_hz=settings.carrier_hz,
        slot_rate_hz=slot_rate_hz,
        range_window_m=(plot.min_range_plot, plot.max_range_plot),
    )


def detect_cpi(
    power,
    axes,
    *,
    settings: CpiSettings,
    time: float,
    link_id: str,
    ports=None,
    slot_rate_hz: float | None = None,
    stage=None,
) -> tuple[ObservationSet, int]:
    """CA-CFAR on one CPI's :func:`cpi_map`, restricted to the reported window.

    With ``settings.processing.neural_mti``, the map goes through NeuralMTI
    first (:func:`aerial_isac.pipeline.detection.neural_mti_map`), as the
    ray-traced application's does, through ``stage``
    (:func:`neural_mti_stage`), which the caller owns and which needs a link's
    CPIs in time order. NeuralMTI v0.1.0 was trained on simulation only, and is
    untested on captures.

    Parameters
    ----------
    power, axes
        :func:`cpi_map`'s.
    settings : CpiSettings
    time : float
        The CPI's first sample, epoch seconds; the detector leaves it unset.
    link_id : str
        The link the CPI was read on.
    ports : sequence of array_like or torch.Tensor, optional
        :func:`cpi_map`'s, for NeuralMTI.
    slot_rate_hz : float, optional
        The CPI's, for NeuralMTI.
    stage : NeuralMtiStage, optional
        With ``ports`` and ``slot_rate_hz``, required by ``settings.processing.neural_mti``.

    Returns
    -------
    observations : ObservationSet
        What survives the reporting window and cap.
    n_found : int
        Observations over the whole map, before the window and cap.
    """
    processing = settings.processing
    # power_map dimension order: axis 0 is Doppler, axis 1 is delay.
    axis_bins = (axes["velocity_bins"], axes["range_bins"])
    # combine_antennas summed the power of the antennas, but on these
    # captures their background is far from independent, so the
    # Gamma(n_rx_ant) threshold that assumes it sits too low: at 4
    # antennas an empty room flagged thousands of cells against ~1
    # expected. Thresholded as a single channel until the background is
    # understood -- the ports' summed power too: as Gamma(n_ports) the
    # threshold flagged about twice the false alarms of a single port at
    # the same pfa, while as one channel the two-port sum detects more
    # than either port alone at fewer false alarms.
    n_integrated = 1
    cfar = processing.cfar
    ambiguity_m = None
    if processing.neural_mti is not None:
        if stage is None or ports is None or slot_rate_hz is None:
            raise ValueError(
                "processing.neural_mti is set: pass its stage (neural_mti_stage), "
                "and the CPI's ports and slot_rate_hz"
            )
        ambiguity_m = full_range_ambiguity(axis_bins)
        cfar = neural_mti_cfar(cfar)
        power, axis_bins = neural_mti_map(
            stage,
            power,
            axis_bins,
            ports=ports,
            preprocessing=processing.preprocessing,
            slot_rate_hz=slot_rate_hz,
            link_id=link_id,
            time_s=time,
        )
        n_integrated = processing.neural_mti.n_integrated
    found, n_found = detect_in_window(
        power,
        cfar,
        axis_bins=axis_bins,
        axis_resolution=(axes["velocity_resolution"], axes["range_resolution"]),
        axis_oversampling=(axes["velocity_oversampling"], axes["range_oversampling"]),
        n_integrated=n_integrated,
        range_window_m=(processing.plot.min_range_plot, processing.plot.max_range_plot),
        time=time,
        link_id=link_id,
    ).item()
    if ambiguity_m is not None:
        found = replace(found, range_ambiguity_m=ambiguity_m)
    return found, n_found


GRID_TOLERANCE = 0.01
"""How far a slow-time sample may sit from the best-placed uniform grid the
Doppler FFT assumes, as a fraction of the sampling period
(:func:`aerial_isac.sensing.preproc.grid_misfit`).

A sample ``delta`` off the grid takes a phase error of ``2 pi f_d delta``, at
most ``pi delta / T`` at the edge of the unambiguous Doppler band: 1.8 degrees
here. A capture's timestamps are the radio's slot times, so a scheduling gap or
a dropped record moves a sample by at least a whole slot, far outside this,
while a uniformly scheduled UE steps by exactly the period."""


class SlotRing:
    """The last CPI of one UE's slots, on a device, and the snapshots they complete.

    Slots are pushed in time order, each the UE's ``[n_rx_ant, M_sc]`` comb CSI
    with its time; a push returns every snapshot the slot completes. Snapshot
    ``k`` is the CPI of ``cpi_slots`` slots starting at the first slot at or
    after ``start_s + k * interval_s``, within :data:`GRID_TOLERANCE` of a
    period, exactly as :func:`aerial_isac.pipeline.run_measured_detection.snapshot_windows`
    places them, and one that is not uniformly sampled is counted in
    :attr:`n_skipped` instead.

    The ring holds one CPI of slots, which is all a snapshot needs once its
    last slot has arrived: at that moment the ring's contents are exactly its
    slots.

    Parameters
    ----------
    n_rx_ant, n_tones : int
        Shape of one slot's CSI.
    cpi_slots : int
        Slots per CPI.
    period_s : float
        The UE's nominal slot period, which the uniformity check and the
        Doppler axis assume.
    interval_s : float
        Time between the starts of consecutive snapshots.
    start_s : float, optional
        Time of snapshot 0, which the offline sweep puts at its start or at
        the UE's first record, whichever is later; the first slot's time when
        omitted.
    end_s : float, optional
        Snapshots must end by here; none past it is completed.
    first_record : int
        The UE's record number of the first slot pushed, which the snapshots'
        ``(start, stop)`` count from.
    device : str or torch.device
        Where the slots are kept.
    """

    def __init__(
        self,
        n_rx_ant: int,
        n_tones: int,
        *,
        cpi_slots: int,
        period_s: float,
        interval_s: float,
        start_s: float | None = None,
        end_s: float | None = None,
        first_record: int = 0,
        device="cuda",
    ):
        if not 0 < interval_s:
            raise ValueError(f"snapshot interval must be positive, got {interval_s}")
        self.cpi_slots = int(cpi_slots)
        self.period_s = float(period_s)
        self.interval_s = float(interval_s)
        self.start_s = start_s
        self.end_s = end_s
        self.n_skipped = 0
        self._csi = torch.zeros(
            (self.cpi_slots, n_rx_ant, n_tones), dtype=torch.complex64, device=device
        )
        self._time_s = np.zeros(self.cpi_slots)
        self._next = first_record
        self._first_s: float | None = None
        self._k = 0
        self._pending: list[int] = []

    def push(self, csi, time_s: float) -> list[tuple[int, int, torch.Tensor]]:
        """Add one slot; return the snapshots it completes.

        Parameters
        ----------
        csi : array_like or torch.Tensor
            ``[n_rx_ant, M_sc]`` comb CSI of the slot.
        time_s : float
            Its time, on the clock ``start_s`` and ``end_s`` are given on.

        Returns
        -------
        list of tuple
            ``(start, stop, h)`` per completed, uniformly sampled snapshot:
            its records, counted from ``first_record``, and its CSI
            ``[n_rx_ant, cpi_slots, M_sc]`` on the device.
        """
        record = self._next
        self._next += 1
        slot = record % self.cpi_slots
        self._csi[slot].copy_(torch.as_tensor(csi))
        self._time_s[slot] = time_s
        if self._first_s is None:
            self._first_s = time_s if self.start_s is None else float(self.start_s)
        first_s = self._first_s
        tolerance_s = GRID_TOLERANCE * self.period_s
        # Every snapshot time this slot is the first at or after starts here;
        # several, after a gap longer than the interval, are one snapshot.
        while first_s + self._k * self.interval_s - tolerance_s <= time_s:
            if not self._pending or self._pending[-1] != record:
                self._pending.append(record)
            self._k += 1
        done = []
        while self._pending and self._pending[0] + self.cpi_slots <= self._next:
            start = self._pending.pop(0)
            if self.end_s is not None and self.end_s < time_s:
                continue
            # The ring holds exactly this snapshot's slots, oldest at start's.
            order = (start + np.arange(self.cpi_slots)) % self.cpi_slots
            if tolerance_s < float(grid_misfit(self._time_s[order], self.period_s)):
                self.n_skipped += 1
                continue
            index = torch.as_tensor(order, device=self._csi.device)
            # Contiguous, as a CSI read from a capture is: a strided layout
            # would plan its FFTs afresh on the first CPI, after the warm-up.
            h = self._csi.index_select(0, index).permute(1, 0, 2).contiguous()
            done.append((start, start + self.cpi_slots, h))
        return done


@dataclass
class CpiResult:
    """What :func:`process_cpi` returns for one CPI."""

    observations: ObservationSet
    """Restricted to the reported window, as
    :func:`aerial_isac.pipeline.measured_cpi.detect_cpi` leaves them."""
    los_range_m: float
    """:func:`aerial_isac.pipeline.measured_cpi.los_range_of_ports`."""
    n_ports: int
    axes: dict
    latency_s: float
    """Wall time from the CPI's CSI to these results on the host."""


def process_cpi(
    cpi: Cpi, *, settings: CpiSettings, time_s: float, link_id: str, stage=None
) -> CpiResult:
    """Detect one CPI and time it, from its CSI to the observations on the host.

    The time is wall time and needs no synchronisation of its own: the
    observations and the direct path's range are host values, which the device
    has finished computing by the time they exist.
    """
    started = time.perf_counter()
    ports, axes, power = cpi_map(cpi, settings.processing.preprocessing, settings)
    obs, _n_found = detect_cpi(
        power,
        axes,
        settings=settings,
        time=time_s,
        link_id=link_id,
        ports=ports,
        slot_rate_hz=cpi.slot_rate_hz,
        stage=stage,
    )
    los_m = los_range_of_ports(ports, comb_size=cpi.comb_size, settings=settings)
    return CpiResult(obs, los_m, len(ports), axes, time.perf_counter() - started)


WARM_UP_TARGET_DB = 30.0
"""Power of the target in :func:`warm_up`'s CSI over its noise, per sample:
enough that every CPI finds it, so the warm-up runs the peaks' refinement too."""


def warm_up(settings: CpiSettings, like: Cpi, *, repeats: int = 3) -> None:
    """Run :func:`process_cpi` on a CSI shaped like ``like`` until it is at speed.

    The first CPI on a device plans its FFTs, builds the Doppler band's basis
    and allocates memory, which takes far longer than a CPI does after it; done
    here, before the first deadline, rather than on the first real CPI. The
    CSI is noise with one moving target in it: on noise alone CFAR finds no
    peak, and the first real one would set up their refinement, some 40 ms
    on a GPU.
    """
    rng = np.random.default_rng(0)
    n_rx_ant, n_slots, n_tones = tuple(like.h.shape)
    shape = (n_rx_ant, n_slots, n_tones)
    noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    # A tenth of the delay axis out, moving at a tenth of the Doppler band.
    slots, tones = np.arange(n_slots)[:, None], np.arange(n_tones)[None, :]
    target = np.exp(2j * np.pi * (0.1 * slots - 0.1 * tones))
    h = (noise + 10 ** (WARM_UP_TARGET_DB / 20) * target).astype(np.complex64)
    if torch.is_tensor(like.h):
        h = torch.as_tensor(h, device=like.h.device)
    stage = neural_mti_stage(settings, slot_rate_hz=like.slot_rate_hz)     # its own, thrown away
    for _ in range(repeats):
        process_cpi(replace(like, h=h), settings=settings, time_s=0.0, link_id="warm-up", stage=stage)


def _batch_key(cpi: Cpi) -> tuple | None:
    """What CPIs must share to be processed together by :func:`cpi_maps`, or
    ``None`` for a CPI processed alone: one off a torch device, or one of a UE
    with several ports, whose alignment reads each port's direct path back to
    the host."""
    if not torch.is_tensor(cpi.h) or sum(o.port is not None for o in cpi.occupants) > 1:
        return None
    return (
        tuple(cpi.h.shape), cpi.h.dtype, cpi.toa_us.dtype, cpi.h.device, cpi.comb_size, cpi.slot_rate_hz,
        tuple((o.arrival, o.port) for o in cpi.occupants),
    )


def cpi_maps(
    cpis: Sequence[Cpi], pre: PreprocessingConfig, settings: CpiSettings
) -> list[tuple[list, dict, Any]]:
    """:func:`cpi_map` of several CPIs, the same values to float rounding, in their order.

    CPIs that share a shape, a comb, a slot rate and their comb occupants'
    arrivals go through :func:`centred_ports` and :func:`port_power` together,
    under :func:`torch.func.vmap`, each step dispatched once for all of them.
    Any other CPI is processed alone.
    """
    out: list = [None] * len(cpis)
    groups: dict[tuple, list[int]] = {}
    for i, cpi in enumerate(cpis):
        key = _batch_key(cpi)
        if key is None:
            out[i] = cpi_map(cpi, pre, settings)
        else:
            groups.setdefault(key, []).append(i)
    for members in groups.values():
        if len(members) == 1:
            out[members[0]] = cpi_map(cpis[members[0]], pre, settings)
            continue
        like = cpis[members[0]]

        def one(h, toa_us, like=like):
            ports = centred_ports(replace(like, h=h, toa_us=toa_us), settings)
            return tuple(ports), port_power(ports, pre, slot_rate_hz=like.slot_rate_hz)

        ports, power = torch.func.vmap(one)(
            torch.stack([cpis[i].h for i in members]), torch.stack([cpis[i].toa_us for i in members])
        )
        axes = rd_axes(pre, like.h.shape[2], like.h.shape[1], cpi=like, settings=settings)
        for g, i in enumerate(members):
            out[i] = ([port[g] for port in ports], axes, power[g])
    return out


_DETECTION_AXES = (
    "velocity_bins",
    "range_bins",
    "velocity_resolution",
    "range_resolution",
    "velocity_oversampling",
    "range_oversampling",
)
"""Keys of :func:`rd_axes`' output the detector reads: maps detected together
must agree on all of them."""


def detect_cpis(
    powers: Sequence, axes: Sequence[dict], *, settings: CpiSettings, times: Sequence[float],
    link_ids: Sequence[str],
) -> list[tuple[ObservationSet, int]]:
    """:func:`detect_cpi` of several CPIs' maps, the same results, in their order.

    Maps of one shape and one set of axes on one device are detected together
    and their peaks read back in one copy.
    """
    if settings.processing.neural_mti is not None:
        # The batch thresholds the maps as they are; the network stage is per link and
        # sequential (detect_cpi), so batching would return detections it never filtered.
        raise ValueError("detect_cpis does not apply processing.neural_mti: use detect_cpi per CPI")
    out: list = [None] * len(powers)
    groups: dict[tuple, list[int]] = {}
    for i, power in enumerate(powers):
        if torch.is_tensor(power):
            axes_key = tuple(np.asarray(axes[i][k]).tobytes() for k in _DETECTION_AXES)
            groups.setdefault((tuple(power.shape), power.device, axes_key), []).append(i)
        else:
            out[i] = detect_cpi(power, axes[i], settings=settings, time=times[i], link_id=link_ids[i])
    processing = settings.processing
    for members in groups.values():
        if len(members) == 1:
            i = members[0]
            out[i] = detect_cpi(
                powers[i], axes[i], settings=settings, time=times[i], link_id=link_ids[i]
            )
            continue
        a = axes[members[0]]
        found = detect_in_window(
            torch.stack([powers[i] for i in members]),
            processing.cfar,
            axis_bins=(a["velocity_bins"], a["range_bins"]),
            axis_resolution=(a["velocity_resolution"], a["range_resolution"]),
            axis_oversampling=(a["velocity_oversampling"], a["range_oversampling"]),
            # As detect_cpi: thresholded as a single channel.
            n_integrated=1,
            range_window_m=(processing.plot.min_range_plot, processing.plot.max_range_plot),
            time=[times[i] for i in members],
            link_id=[link_ids[i] for i in members],
        )
        for i, result in zip(members, found, strict=True):
            out[i] = result
    return out


def los_ranges_of_ports(
    ports_of_cpis: Sequence[list], *, comb_sizes: Sequence[int], settings: CpiSettings
) -> list[float]:
    """:func:`los_range_of_ports` of several CPIs, the same values, in their order.

    The static delay profiles of CPIs of one shape and comb are computed
    together and read back in one copy; the first arrival is then searched for
    in each on the host, as :func:`los_range` does.
    """
    out: list = [None] * len(ports_of_cpis)
    groups: dict[tuple, list[int]] = {}
    for i, ports in enumerate(ports_of_cpis):
        if all(torch.is_tensor(p) for p in ports):
            h = ports[0]
            groups.setdefault((len(ports), tuple(h.shape), h.device, comb_sizes[i]), []).append(i)
        else:
            out[i] = los_range_of_ports(ports, comb_size=comb_sizes[i], settings=settings)
    for (_n, shape, _device, comb_size), members in groups.items():
        if len(members) == 1:
            i = members[0]
            out[i] = los_range_of_ports(ports_of_cpis[i], comb_size=comb_size, settings=settings)
            continue
        n_fft = oversampled_fft_size(shape[-1], LOS_OVERSAMPLING, True)
        stacked = torch.stack([torch.cat(list(ports_of_cpis[i]), dim=0) for i in members])
        profiles = torch.func.vmap(lambda h, n_fft=n_fft: static_delay_profile(h, n_fft))(stacked)
        profiles = profiles.cpu().numpy()
        for i, profile in zip(members, profiles, strict=True):
            out[i] = first_arrival_in_profile(
                profile,
                settings.scs_hz * comb_size,
                window_m=settings.direct_path_window_m,
                margin_db=FIRST_PATH_MARGIN_DB,
            )
    return out
