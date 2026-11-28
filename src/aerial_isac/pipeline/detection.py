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

"""Peak detection and observation formation (§3.5 of ``docs/overview.md``).

Turns a range-Doppler map into a sparse list of observations -- the
detection -> tracking boundary of §2. One function per stage, each doing one
thing, composed by the caller:

.. code-block:: python

    cube = compute_rd_cube(h_csi, pre)          # clutter, tapers, both FFTs
    power_map = combine_antennas(cube)          # |.|^2 summed over antennas
    bins = axes.bins                            # axes: RadarCubeAxes
    if stage is not None:                       # optional NeuralMTI, one map per call
        power_map, bins = neural_mti_map(stage, power_map, bins, ports=[h_csi],
                                         preprocessing=pre, slot_rate_hz=slot_rate_hz,
                                         link_id=link_id, time_s=time_s)
    observations = detect_observations(         # CFAR, grouping, refinement
        power_map,
        cfar,
        axis_bins=bins,
        axis_resolution=axes.resolution,
        axis_oversampling=axes.oversampling,
        n_integrated=cube.shape[-1],            # antennas summed above
    )

:func:`neural_mti_map` is the one optional step, between :func:`combine_antennas`
and the detector: a learned clutter filter (``DetectionConfig.neural_mti``). It
differs from the other stages in two ways. It has state, the link's earlier CPIs,
which the stage object holds, so it takes one ``[n_doppler, n_range]`` map at a
time and never a batch. And it crops the range axis to the span the network was
trained on, so it returns the axis bins with the map.

:func:`cfar_stage` and :func:`group_detections` are the first two steps of
:func:`detect_observations` on their own -- the threshold and the flagged
cells, then the peak each group of them is reduced to -- for a caller that
needs to look inside the stage rather than at its result.

There is deliberately no wrapper over the three. Every caller needs the
intermediates anyway -- the power map to plot, or the cube to detect on per antenna -- and a
wrapper that has to hand them back is a wrapper that should not own the
pipeline.

:func:`detect_observations` takes a power map and its axis metadata **and
nothing else**. That is what lets a simulated study and a lab measurement be
compared knob for knob: live SRS I/Q, ``.trace`` replay and Sionna-simulated
channels all converge on the same array upstream, so the detector sits above
the convergence point and needs no data-source branching.

Every stage also takes a torch tensor and keeps it on its device: a CSI on a
GPU gives a cube and a map there, which either CFAR method and
``"local_maximum"`` grouping detect there too, and only the peaks' values are copied back to
build the observations. The detector thresholds in float64 either way, so a
map detects the same on the host and on a device.

**This module must not import Sionna**, directly or transitively, so that
processing a capture does not pull in a ray tracer. That is why the range-Doppler cubes are built here,
and not in :mod:`aerial_isac.pipeline.rt.radar_processing`.

Choosing a detector
-------------------
The detection method is selected by the *type* of the ``detector`` argument,
:class:`CfarConfig` being the only one so far. A further method -- §3.3 names CLEAN, OMP,
RELAX and SAGE as an iterative-cancellation family -- joins as another config
dataclass and another branch in :func:`detect_observations`, with nothing
else to edit.

What this module does not do
----------------------------
It does not restrict what it found. Every observation is returned, sorted by
SNR, with no range window, no velocity window and no cap on the count. Cutting
that list down is the caller's -- :meth:`ObservationSet.restrict` is there for
an application that wants a reporting window -- or the tracker's, and §3.5
argues the same way from the other end: keep the threshold low, because a
false alarm is recoverable downstream and a discarded weak target is not.

It does not reference ranges to anything either. A path length is reported as
the delay axis gives it, carrying whatever common bias the acquisition chain
imposes -- zero for a ray-traced delay, an uncalibrated TX/RX chain delay for a
capture. Removing that bias needs a reference the detector cannot see, such as
the direct-path peak of the unsuppressed CSI, so it belongs to the application
that knows how its data was acquired.

Scoring observations against known truth lives in
:mod:`aerial_isac.pipeline.evaluation`; drawing them lives in
:mod:`aerial_isac.pipeline.plot_channel`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import array_api_compat
import numpy as np
import numpy.typing as npt
import torch
from scipy import ndimage

from aerial_isac.sensing import _backend
from aerial_isac.sensing.peak import (
    OS_CFAR_RANK,
    ca_cfar,
    ca_cfar_threshold_factor,
    connected_components,
    local_maximum_mask,
    os_cfar,
    os_cfar_threshold_factor,
    os_noise_scale,
    os_order_statistic,
    parabolic_refine,
)
from aerial_isac.sensing.torch_ops import range_doppler_pipeline_torch

if TYPE_CHECKING:  # the stage imports the model; only its type is needed here
    from aerial_isac.pipeline.neural_mti.stage import NeuralMtiStage

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def oversampled_fft_size(n_samples: int, oversampling: float, power_of_two: bool) -> int:
    """FFT size that oversamples ``n_samples`` by at least ``oversampling``.

    Parameters
    ----------
    n_samples : int
        Samples transformed along the axis: comb tones for the delay IFFT,
        slots for the Doppler FFT.
    oversampling : float
        Ratio of FFT size to ``n_samples``. At least 1: a shorter FFT would
        silently drop samples rather than zero-pad.
    power_of_two : bool
        Round the size up to the next power of two, which the FFT runs fastest
        at; the oversampling actually applied is then anywhere from
        ``oversampling`` to twice it.

    Returns
    -------
    int
        ``ceil(n_samples * oversampling)``, rounded up to a power of two if
        asked. Rounded up rather than down so the oversampling applied is never
        less than asked for.

    Raises
    ------
    ValueError
        If ``oversampling`` is below 1 or ``n_samples`` is not positive.
    """
    if not 1.0 <= oversampling:
        raise ValueError(f"oversampling must be at least 1, got {oversampling}")
    if not 0 < n_samples:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    # Rounded before the ceiling so float error in the product -- 100 * 1.1 is
    # 110.00000000000001 -- does not add a bin.
    size = math.ceil(round(n_samples * oversampling, 9))
    if power_of_two:
        size = 1 << (size - 1).bit_length()
    return size


@dataclass
class PreprocessingConfig:
    """Everything that turns comb CSI into the spectrum the detector runs on.

    Today that is clutter suppression, windowing, the two FFTs and the
    antenna combination. The name is deliberately wider than that: array
    processing belongs here too when it arrives, since forming a
    range-Doppler-angle cube is the same stage, just with one more axis.
    :func:`aerial_isac.sensing.peak.ca_cfar` is already N-dimensional, so growing that
    axis does not touch :class:`CfarConfig`.

    What the carrier *is* lives in the caller's NR configuration, and what a
    link *sends* lives in its SRS configuration. The field names follow the
    isac-dapp-001 dApp's ``application.isac_rd`` block, so the offline study
    and the live pipeline describe the stage with the same words -- bar
    ``svd_n_clutter``, which the dApp spells ``svd_num_clutter``, and the FFT
    sizes. The dApp fixes those, its model being compiled to fixed tensor
    shapes; here they follow the data, through :meth:`fft_size_delay` and
    :meth:`fft_size_doppler`.
    """

    oversampling_delay: float = 1.2
    """Delay-IFFT size over the number of comb tones, at least 1.

    Configured as a ratio rather than a size so that a resolution cell spans
    the same number of bins whatever the bandwidth. Zero-padding only samples
    the range axis more densely; it does not sharpen the resolution cell. The
    point is enough samples on the main lobe's flanks for the sub-bin peak
    fit, which ``docs/overview.md`` §3.5 puts at roughly 1.5."""

    oversampling_doppler: float = 1.2
    """Doppler-FFT size over the number of slots, at least 1; as
    :attr:`oversampling_delay` for the velocity axis, so a velocity cell spans
    the same number of bins whatever the CPI."""

    fft_size_power_of_two: bool = True
    """Round both FFT sizes up to the next power of two. The oversampling
    applied is then anywhere from the configured ratio to twice it."""

    clutter: str = "none"
    """Delay-signature clutter suppression ahead of :attr:`clutter_band_hz`:
    ``'none'``, ``'svd'`` or ``'subspace_projection'``.

    Both suppressing methods null the clutter's delay direction at *every*
    Doppler bin, so a target sharing the clutter's range loses SNR at every
    velocity -- the vertical trench a strong direct path leaves across the map.
    The band is the complement, removing zero Doppler at every range, and
    alone is the default: one method for ray-traced and measured data, which
    differ only in its width. Against an SVD of rank 1 it detected as many
    targets on the lab captures and more on ray-traced links, most of all
    near the direct path's range, where the SVD's trench lies."""

    svd_n_clutter: int = 1
    """Singular values treated as clutter and removed, by ``'svd'``."""

    clutter_band_hz: float | None = 0.0
    """Half-width in Hz of a Doppler band around zero removed at every range,
    after :attr:`clutter`; ``lambda`` times it in range rate. Zero Doppler is
    removed exactly whatever the width. ``None`` removes no band, which with
    :attr:`clutter` ``'none'`` is the unsuppressed reference map.

    What :attr:`clutter` leaves near zero Doppler is static and slow returns
    whose delay signatures it did not remove: weaker multipath, and the
    residual of the ones it did, spread off zero Doppler by the phase drift
    the slot-to-slot compensation leaves. The band removes all of it whatever
    its range, rather than one direction at a time; a target slower than the
    band goes with it. ``0``, the default, removes zero Doppler alone, the
    slow-time mean: all a static scene needs. A measured one, whose phase
    drift spreads the static channel, needs more -- ±0.78 Hz on the lab
    captures.

    In Hz because the spread is a frequency, set by the oscillators rather
    than by the CPI; only how sharply the band's edge is drawn depends on the
    CPI, about one Nyquist cell, ``1 / T_cpi``. See
    :func:`aerial_isac.sensing.rangedoppler.doppler_band_stop`."""

    static_spatial_null_rank: int = 0
    """Spatial signatures of the static channel projected out of every cell of
    the cube, across the receive antennas; ``0`` projects nothing. See
    :func:`static_spatial_null_projector`.

    The suppression above works on the slow-time sequence and leaves the strong
    direct path's skirt -- its phase noise, spread across every Doppler bin at
    its own range -- which buries a target near the direct path's range at any
    velocity. The skirt arrives from where the direct path does, and a target
    from elsewhere, so removing the direct path's spatial signature removes the
    skirt and keeps most of the target. It costs one antenna's worth of degrees
    of freedom per rank, and a target arriving along the direct path. The
    noise :func:`combine_antennas` sums is then Gamma of order ``n_rx_ant``
    less the rank, the ``n_integrated`` to pass :func:`detect_observations`."""

    svd_fallback: bool = False
    """Fall back to the SVD path if subspace projection fails."""

    slow_time_window: str = "blackman"
    """Taper applied across slots before the Doppler FFT, to suppress sidelobes
    at the cost of a broader resolution cell."""

    range_window: str = "hann"
    """Taper applied across comb tones before the delay IFFT."""

    def fft_size_delay(self, n_tones: int) -> int:
        """Delay-IFFT size for ``n_tones`` comb tones; see
        :func:`oversampled_fft_size`."""
        return oversampled_fft_size(n_tones, self.oversampling_delay, self.fft_size_power_of_two)

    def fft_size_doppler(self, n_slots: int) -> int:
        """Doppler-FFT size for a CPI of ``n_slots`` slots; see
        :func:`oversampled_fft_size`."""
        return oversampled_fft_size(n_slots, self.oversampling_doppler, self.fft_size_power_of_two)

    def suppression_label(self) -> str:
        """Every clutter suppression stage this applies, in order, for a
        figure's title: :attr:`clutter`, :attr:`clutter_band_hz` and
        :attr:`static_spatial_null_rank`. ``"none"`` when there is none.

        :attr:`clutter` alone would read ``none`` for a map whose zero-Doppler
        band and spatial null removed the clutter.
        """
        stages = []
        if self.clutter == "svd":
            stages.append(f"SVD rank {self.svd_n_clutter}")
        elif self.clutter != "none":
            stages.append(self.clutter.replace("_", " "))
        if self.clutter_band_hz:
            stages.append(f"zero-Doppler band ±{self.clutter_band_hz:g} Hz")
        elif self.clutter_band_hz is not None:
            stages.append("zero Doppler")
        if self.static_spatial_null_rank:
            stages.append(f"static spatial null rank {self.static_spatial_null_rank}")
        return " + ".join(stages) or "none"


GROUPING_METHODS = ("local_maximum", "connected_components")
"""The values :attr:`CfarConfig.grouping` accepts."""

CFAR_METHODS = ("ca", "os")
"""The values :attr:`CfarConfig.method` accepts."""


@dataclass
class CfarConfig:
    """CFAR, and the grouping of its detections into observations.

    A *detection* here is one flagged cell of the CFAR mask; an *observation*
    is a group of them reduced to a peak and mapped to physical units.
    """

    guard_width: list[float] = field(default_factory=lambda: [3.0, 2.0])
    """Guard window per side, per axis, as ``[Doppler, range]``, in Nyquist
    resolution cells: the taper's main lobe. Excluded from the noise estimate,
    together with :attr:`guard_extent`, so a target's own response does not
    raise its threshold.

    A Nyquist resolution cell is the untapered aperture's Rayleigh cell --
    ``lambda / T_cpi`` in range rate and ``c / B`` in path length -- which is
    one bin of an FFT that is not zero-padded. It depends on neither the FFT
    size nor the taper, so a
    width means the same wherever it is used; the detector converts it to bins
    of the map it is given, rounding up. The defaults reach the first null of
    the default tapers' main lobes -- 3 cells for the Blackman across slots, 2
    for the Hann across tones -- beyond which a target's response is below
    -30 dB. A different taper may warrant a different guard; it does not
    change what the unit means.

    This width is in cells because the main lobe is: it scales with the
    aperture, and so with the CPI and the bandwidth."""

    guard_extent: list[float] = field(default_factory=lambda: [0.0, 0.0])
    """The target's own spread per side, per axis, as ``[Doppler, range]`` in
    the axes' units -- m/s of range rate and m of path length -- beyond which
    the guard need not reach. The guard is whichever of this and
    :attr:`guard_width` is the wider once both are in bins of the map.

    It is in the axes' units because what sets it is: a person's limbs spread
    their return over a few m/s of range rate, and a target that accelerates
    during the CPI smears over what it gains, whatever the resolution. The main
    lobe dominates at a short CPI, where a Nyquist cell is wide, and this at a
    long one. Zero, the default, leaves the guard to the main lobe."""

    training_extent: list[float] = field(default_factory=lambda: [2.28, 12.2])
    """Training window per side, per axis, beyond the guard, as
    ``[Doppler, range]`` in the axes' units: m/s of range rate and m of path
    length. The noise estimate is taken over it, as :attr:`method` says.

    In the axes' units because what bounds it is how far the background stays
    homogeneous, which is a property of the scene, not of the resolution: in
    Nyquist cells a shorter CPI would stretch the window over more of the
    Doppler axis, into the clutter band and the next target. A shorter CPI
    therefore estimates the noise from fewer cells; the threshold factor is
    derived for the cells there are, so that costs sensitivity, not false
    alarms. The defaults are 4 Nyquist cells per axis at the ray-traced
    default scenario's resolution, 0.571 m/s and 3.06 m."""

    method: str = "ca"
    """How the training window sets each cell's threshold, one of
    :data:`CFAR_METHODS`.

    ``"ca"``, cell averaging, thresholds against the training cells' mean
    (:func:`aerial_isac.sensing.peak.ca_cfar`). It is the most sensitive in a homogeneous
    background, but the mean is dominated by its strongest cells, so strong
    interference in the window -- another target, the residue of suppressed
    clutter -- raises the threshold of every cell around it.

    ``"os"``, ordered statistic, thresholds against the training cell of rank
    :attr:`os_rank` (:func:`aerial_isac.sensing.peak.os_cfar`), ignoring the strongest
    cells above it, at slightly more threshold in a homogeneous background and
    more computation."""

    os_rank: float = OS_CFAR_RANK
    """Rank of the training cell ``"os"`` thresholds against, as a fraction of
    the training cells in ``(0, 1]``; unused by ``"ca"``. The strongest
    ``1 - os_rank`` of the window can hold interference without raising the
    threshold."""

    pfa: float = 1e-6
    """Per-cell probability of false alarm. The expected false-alarm count over
    the whole map is ``pfa`` times its cell count, i.e. ~1 cell at 1e-6 on a
    512 x 2048 map, which is why this sits below the textbook 1e-4."""

    wrap: list[bool] = field(default_factory=lambda: [True, True])
    """Per-axis cyclic flag, as ``[Doppler, range]``. Both axes are DFT outputs
    and alias, so both default to cyclic."""

    grouping: str = "local_maximum"
    """How the flagged cells of one target are reduced to one peak, one of
    :data:`GROUPING_METHODS`.

    ``"local_maximum"`` keeps a detection only if no other detection within
    ``grouping_extent`` of it is larger -- the peak grouping, or non-maximum
    suppression, of the radar literature; see
    :func:`aerial_isac.sensing.peak.local_maximum_mask`. Two targets whose detections
    touch stay two observations as long as their peaks are more than
    ``grouping_extent`` apart.

    ``"connected_components"`` merges every run of adjacent detections into
    one group and keeps its largest cell; see
    :func:`aerial_isac.sensing.peak.connected_components`. Two targets whose detections touch
    become one observation, and the weaker is lost; in exchange nothing
    within a group can survive twice, however wide its main lobe."""

    grouping_extent: list[float] = field(default_factory=lambda: [1.71, 6.1])
    """Neighbourhood per side, per axis, as ``[Doppler, range]`` in the axes'
    units -- m/s of range rate and m of path length -- within which
    ``"local_maximum"`` grouping lets only the largest detection survive.
    Unused by ``"connected_components"``.

    It is the scale over which one target's energy spreads, so it is in the
    units of the target: wider lets a strong target's skirt suppress a weaker
    target outright, which in Nyquist cells would happen over a wider span of
    range rate the shorter the CPI; narrower lets one target survive at
    several cells of its main lobe. The defaults are the default tapers' main
    lobes, 3 and 2 Nyquist cells, at the ray-traced default scenario's
    resolution, 0.571 m/s and 3.06 m."""

    sub_bin_refinement: bool = True
    """Refine each observation's position below the bin spacing with
    :func:`aerial_isac.sensing.peak.parabolic_refine`, as ``docs/overview.md`` §3.5 asks.
    Off, an observation sits at the centre of its peak cell, which is only
    useful to measure what the refinement gains: the position is then
    quantised to the bin spacing, and the reported standard deviations add
    that quantisation, ``bin / sqrt(12)`` per axis, to the bound."""

    def __post_init__(self):
        if self.method not in CFAR_METHODS:
            raise ValueError(f"method must be one of {', '.join(CFAR_METHODS)}, got {self.method!r}")
        if not 0.0 < self.os_rank <= 1.0:
            raise ValueError(f"os_rank must lie in (0, 1], got {self.os_rank}")
        if self.grouping not in GROUPING_METHODS:
            raise ValueError(
                f"grouping must be one of {', '.join(GROUPING_METHODS)}, got {self.grouping!r}"
            )
        for name in ("guard_width", "guard_extent", "training_extent", "grouping_extent"):
            if np.any(np.asarray(getattr(self, name), dtype=float) < 0):
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")


@dataclass
class Observation:
    """One measurement in link-native coordinates (§2).

    Never a target position -- resolving position is the tracker's job,
    because it needs several links to do it.
    """

    range_m: float
    """The **bistatic path length**, TX -> target -> RX [m]. §2 asks for the
    range convention to be declared rather than assumed, and this is the
    declaration: there is one convention here, not a flag to read. The
    monostatic-equivalent half-path some of the SDK plots in is a display
    choice, applied where a figure is drawn."""
    velocity_mps: float
    """The **range rate**, the rate that path length changes [m/s], positive
    when it lengthens, as :func:`aerial_isac.sensing.geometry.compute_bistatic_range_rate`
    computes it. Declared for the same reason as ``range_m``: the map velocity
    ``f_D * lambda / 2`` some of the SDK plots in is ``-1/2`` of it. The name
    ``velocity`` is kept; ``velocity_std_mps`` and the set's velocity
    ambiguity and resolution are in range rate too."""
    power: float
    """Peak cell power, in the map's own (arbitrary) units."""
    snr: float
    """Peak cell power over the local noise estimate there, as a **linear**
    power ratio -- so it measures the local noise-plus-residual-clutter
    background rather than a global noise figure.

    Linear because this is a value to compute with: the location accuracy of a
    peak goes as ``1 / sqrt(SNR)``, a tracker weights a measurement by it, and
    ratios of two observations' SNR are meaningful. Decibels are a display
    format, applied where a number is shown rather than carried in the record;
    :func:`aerial_isac.sensing.units.gain2db` converts at that boundary."""
    range_std_m: float
    """Standard deviation of ``range_m`` [m]: the Cramer-Rao bound of an
    untapered aperture at this SNR and antenna count; see :func:`_crlb_std`.
    A taper raises the actual spread above it by a factor ``c_w`` that
    depends on the window and is left to the caller to apply."""
    velocity_std_mps: float
    """Standard deviation of ``velocity_mps`` [m/s], as ``range_std_m``."""
    spatial_freq_v: float | None = None
    spatial_freq_h: float | None = None
    """Vertical / horizontal spatial frequency at the receive array. Unset:
    there is no array-processing stage yet, so the cube is 2-D per antenna."""

    def as_dict(self) -> dict:
        """Plain-dict form, for JSON artifacts and ground-truth overlays.

        Returns
        -------
        dict
            One key per field, values as stored -- ``snr`` therefore linear.
            A caller writing a human-facing artifact converts it with
            :func:`aerial_isac.sensing.units.gain2db` at that boundary.
        """
        return {
            "range_m": self.range_m,
            "velocity_mps": self.velocity_mps,
            "power": self.power,
            "snr": self.snr,
            "range_std_m": self.range_std_m,
            "velocity_std_mps": self.velocity_std_mps,
            "spatial_freq_v": self.spatial_freq_v,
            "spatial_freq_h": self.spatial_freq_h,
        }


@dataclass
class ObservationSet:
    """The observations of one map, with what is constant across them.

    The link description, the timestamp, the range convention and the
    ambiguity intervals do not vary within a single range-Doppler map, so
    they sit here rather than being repeated on every row. None of it is
    provenance: a consumer cannot *use* an observation without it, since
    gating needs the uncertainties, association needs the ambiguity
    intervals and fusion to a position needs the link geometry.
    """

    observations: list[Observation]
    range_ambiguity_m: float
    velocity_ambiguity_mps: float
    """Unambiguous interval per axis: the full span of its cyclic FFT axis.
    Delay aliases every ``c / eff_scs``, range rate every
    ``lambda * slot_rate``. Identical for every observation of this map,
    which is why they live here."""
    range_resolution_m: float
    velocity_resolution_mps: float
    """Window-broadened resolution cells of the occupied aperture."""
    detector: str
    """Which detection method produced these, as its config class name."""
    detector_info: dict = field(default_factory=dict)
    """Method-specific counters, for reporting."""
    time: float | None = None
    """CPI timestamp, network time. Unset offline -- there is no network clock."""
    link_id: str | None = None
    """Which TX/RX pair produced these, implying the geometry."""

    def __len__(self) -> int:
        return len(self.observations)

    def __iter__(self):
        return iter(self.observations)

    def restrict(
        self,
        *,
        range_min_m: float | None = None,
        range_max_m: float | None = None,
        velocity_max_mps: float | None = None,
        max_observations: int | None = None,
    ) -> ObservationSet:
        """Drop the observations outside a reporting window, **in place**.

        Detection deliberately does none of this -- it returns everything it
        finds, for the reason the module docstring gives -- so this is what an
        application that does want a window reaches for. It is a reporting
        restriction, not the statistical gate a tracker applies to decide
        which observations could belong to a track; that one needs the
        innovation covariance and the tracker's own state.

        Modifies this set rather than returning a filtered copy, so the caller
        chooses whether to keep the original::

            reported = replace(obs, observations=list(obs.observations))
            reported.restrict(range_max_m=45.0)

        Parameters
        ----------
        range_min_m, range_max_m : float, optional
            Drop observations short of or beyond these ranges. ``None`` leaves
            that side open. A lower bound matters where the range axis is not
            referenced to zero, as on a measured capture, where the direct path
            can sit at a negative path length.
        velocity_max_mps : float, optional
            Drop observations outside ``+/-`` this velocity. ``None`` keeps
            every velocity.
        max_observations : int, optional
            Keep at most this many, strongest first -- the list is already
            sorted by SNR. ``None`` keeps all that survive the windows.

        Returns
        -------
        ObservationSet
            This set, so a restriction can be chained onto its construction.
            The axes, the link description and the detector counters are
            untouched: which observations are reported does not change what
            the map or the link was.
        """
        kept = self.observations
        if range_min_m is not None:
            kept = [o for o in kept if range_min_m <= o.range_m]
        if range_max_m is not None:
            kept = [o for o in kept if o.range_m <= range_max_m]
        if velocity_max_mps is not None:
            kept = [o for o in kept if abs(o.velocity_mps) <= velocity_max_mps]
        self.observations = kept[:max_observations]
        return self

    def as_dict(self) -> dict:
        """Plain-dict form, for JSON artifacts.

        Returns
        -------
        dict
            The set's own fields, with ``observations`` a list of
            :meth:`Observation.as_dict`.
        """
        return {
            "time": self.time,
            "link_id": self.link_id,
            "range_ambiguity_m": self.range_ambiguity_m,
            "velocity_ambiguity_mps": self.velocity_ambiguity_mps,
            "range_resolution_m": self.range_resolution_m,
            "velocity_resolution_mps": self.velocity_resolution_mps,
            "detector": self.detector,
            "detector_info": self.detector_info,
            "observations": [o.as_dict() for o in self.observations],
        }


# ---------------------------------------------------------------------------
# Cube stages
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class Axis:
    """One axis of a radar cube: what it measures, where its bins are, and how
    finely it resolves.

    A radar cube has one axis per transform (``docs/overview.md`` §3.4): today
    Doppler and delay, later the vertical and horizontal spatial frequencies
    of the receive array. Each is described the same way, so a cube that gains
    an axis gains an entry in :attr:`RadarCubeAxes.axes` rather than new
    fields.
    """

    name: str
    """What the axis measures: ``"velocity"`` or ``"range"`` today, and e.g.
    ``"spatial_frequency_v"`` / ``"spatial_frequency_h"`` once the array axes
    exist."""
    convention: str
    """How the measured quantity is expressed, e.g. ``"range_rate"`` or
    ``"monostatic"`` for velocity and ``"bistatic"`` or ``"monostatic"`` for
    range; see :func:`aerial_isac.sensing.rangedoppler.compute_srs_rd_axes`."""
    bins: np.ndarray
    """The value at each bin, in the order of the cube's axis; uniformly
    spaced, and may descend."""
    resolution: float
    """Window-broadened resolution cell, in the axis's units: what two returns
    must be apart to be told apart. Not the bin spacing."""
    resolution_rayleigh: float
    """Resolution cell of the untapered aperture, the Nyquist cell."""
    oversampling: float
    """Transform size over the number of samples transformed, i.e. bins per
    Nyquist cell."""
    window: str
    """Taper applied before the transform."""
    n_samples: int
    """Samples transformed: slots, comb tones, or array elements."""

    @property
    def spacing(self) -> float:
        """Bin spacing, signed: negative on a descending axis."""
        return float(self.bins[1] - self.bins[0])


@dataclass(eq=False)
class RadarCubeAxes:
    """The axes of a radar cube or of a map formed from it, in its dimension order.

    The detector takes the per-axis bins, resolutions and oversampling as
    sequences in the map's dimension order; :attr:`bins`, :attr:`resolution`
    and :attr:`oversampling` are those sequences:

    .. code-block:: python

        detect_observations(
            power_map, cfar,
            axis_bins=axes.bins, axis_resolution=axes.resolution,
            axis_oversampling=axes.oversampling, n_integrated=n_rx_ant,
        )
    """

    axes: tuple[Axis, ...]
    """One entry per dimension of the cube, in its order."""

    def __getitem__(self, name: str) -> Axis:
        """The axis measuring ``name``, e.g. ``axes["range"]``."""
        for axis in self.axes:
            if axis.name == name:
                return axis
        raise KeyError(f"no {name!r} axis; the axes are {[axis.name for axis in self.axes]}")

    @property
    def bins(self) -> tuple[np.ndarray, ...]:
        return tuple(axis.bins for axis in self.axes)

    @property
    def resolution(self) -> tuple[float, ...]:
        return tuple(axis.resolution for axis in self.axes)

    @property
    def oversampling(self) -> tuple[float, ...]:
        return tuple(axis.oversampling for axis in self.axes)

    @classmethod
    def from_srs_rd_axes(cls, axes: Mapping[str, Any]) -> RadarCubeAxes:
        """The axes of a range-Doppler map, from the mapping
        :func:`aerial_isac.sensing.rangedoppler.compute_srs_rd_axes` returns.

        In the order :func:`compute_rd_cube` forms the map: Doppler, then
        delay.
        """
        return cls(
            axes=(
                Axis(
                    name="velocity",
                    convention=str(axes["velocity_mode"]),
                    bins=np.asarray(axes["velocity_bins"]),
                    resolution=float(axes["velocity_resolution"]),
                    resolution_rayleigh=float(axes["velocity_resolution_rayleigh"]),
                    oversampling=float(axes["velocity_oversampling"]),
                    window=str(axes["slow_time_window"]),
                    n_samples=int(axes["num_slots"]),
                ),
                Axis(
                    name="range",
                    convention=str(axes["range_mode"]),
                    bins=np.asarray(axes["range_bins"]),
                    resolution=float(axes["range_resolution"]),
                    resolution_rayleigh=float(axes["range_resolution_rayleigh"]),
                    oversampling=float(axes["range_oversampling"]),
                    window=str(axes["range_window"]),
                    n_samples=int(axes["num_tones"]),
                ),
            )
        )


def compute_rd_cube(h_csi, pre: PreprocessingConfig, *,
                    slot_rate_hz: float | None = None) -> np.ndarray | torch.Tensor:
    """Comb CSI -> complex range-Doppler cube ``[doppler, range, n_rx_ant]``.

    ``h_csi`` is ``[n_rx_ant, n_slots, M_sc]``, the layout both the ray-traced
    and the measured front-ends produce.

    The cube is complex because that is the primitive: a magnitude cube is a
    lossy view of it, one :func:`numpy.abs` away, while the phase cannot be
    recovered once dropped. Detection only needs the magnitude --
    :func:`combine_antennas` takes it from here -- but array processing needs
    the phase, since a steering vector is applied across the antennas at one
    range-Doppler cell. Returning the lossless form and letting the caller
    reduce keeps one function where a magnitude/complex pair would need two.

    Parameters
    ----------
    h_csi : array_like or torch.Tensor
        Comb CSI ``[n_rx_ant, n_slots, M_sc]``, complex.
    pre : PreprocessingConfig
        Clutter suppression, the two tapers and the two oversampling ratios.
    slot_rate_hz : float, optional
        Slow-time sampling rate, which puts :attr:`PreprocessingConfig.clutter_band_hz`
        on the slots; needed only when the band is wider than zero Doppler.

    Returns
    -------
    np.ndarray or torch.Tensor
        Complex range-Doppler cube ``[n_doppler, n_range, n_rx_ant]``, with
        ``n_doppler`` and ``n_range`` the FFT sizes ``pre`` resolves for this
        CSI's slot and tone counts. A tensor on ``h_csi``'s device when
        ``h_csi`` is one, which never leaves it.

    Raises
    ------
    ValueError
        If ``pre`` sets a band wider than zero Doppler and ``slot_rate_hz`` is
        not given.
    """
    clutter_band = pre.clutter_band_hz
    if clutter_band:
        if slot_rate_hz is None:
            raise ValueError("clutter_band_hz is in Hz, so compute_rd_cube needs slot_rate_hz")
        clutter_band = clutter_band / slot_rate_hz
    on_device = torch.is_tensor(h_csi)
    h_all = (h_csi if on_device else torch.as_tensor(np.asarray(h_csi))).to(torch.complex64)
    _n_rx_ant, n_slots, n_tones = h_all.shape
    rd_complex = range_doppler_pipeline_torch(
        h_all,
        pre.fft_size_delay(n_tones),
        pre.fft_size_doppler(n_slots),
        clutter=pre.clutter,
        svd_num_clutter=pre.svd_n_clutter,
        svd_fallback=pre.svd_fallback,
        clutter_band=clutter_band,
        slow_time_window=pre.slow_time_window,
        range_window=pre.range_window,
        return_complex=True,
        freq_centered=False,
    )
    cube = rd_complex.permute(1, 2, 0)
    if not on_device:
        cube = cube.detach().cpu().numpy()
    if pre.static_spatial_null_rank:
        xp, _like = _backend.array_namespace(cube)
        projector = static_spatial_null_projector(h_csi, pre.static_spatial_null_rank)
        cube = cube @ xp.astype(projector.T, cube.dtype)
    return cube


def static_spatial_null_projector(h_csi, rank: int) -> np.ndarray:
    """Projector removing the static channel's strongest spatial signatures.

    The static channel is the slow-time mean of the CSI; its spatial
    covariance over the band, ``S S^H`` with ``S`` the ``[n_rx_ant, M_sc]``
    mean, is dominated by its strongest returns -- the direct path first -- so
    its top ``rank`` eigenvectors are their signatures across the antennas,
    found without locating them in range.

    Parameters
    ----------
    h_csi : array_like or torch.Tensor
        Comb CSI ``[n_rx_ant, n_slots, M_sc]``.
    rank : int
        Signatures removed, fewer than the antennas.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``[n_rx_ant, n_rx_ant]`` complex projector ``I - U U^H``; a cell's
        antenna vector ``y`` becomes ``P y``. A tensor on ``h_csi``'s device
        when ``h_csi`` is one.

    Raises
    ------
    ValueError
        If ``rank`` is not an integer, would leave no antenna's worth of
        signal, or exceeds the tones, which bound how many signatures the
        static channel has.
    """
    # A config file can carry any JSON number here, and a float such as 1.0
    # would pass the range check only to fail as a slice index.
    if isinstance(rank, bool) or not isinstance(rank, int | np.integer):
        raise ValueError(f"static_spatial_null_rank must be an integer, got {rank!r}")
    xp, like = _backend.array_namespace(h_csi)
    static = xp.astype(xp.mean(xp.asarray(h_csi), axis=1), xp.complex128)
    n_ant, n_tones = static.shape
    max_rank = min(n_ant - 1, n_tones)
    if not 0 <= rank <= max_rank:
        raise ValueError(
            f"static_spatial_null_rank must be 0 to {max_rank} for {n_ant} antennas "
            f"and {n_tones} tones, got {rank}"
        )
    # The covariance's eigenvectors rather than the mean's SVD: the same
    # signatures, from a decomposition the size of the antenna count, which
    # on a GPU is a fifth of the SVD's latency.
    _values, vectors = xp.linalg.eigh(static @ xp.conj(static).T)
    u = vectors[:, n_ant - rank :]
    return xp.eye(n_ant, dtype=xp.complex128, device=like["device"]) - u @ xp.conj(u).T


def combine_antennas(radar_cube) -> np.ndarray:
    """Reduce an RD cube ``[doppler, range, ant]`` to one power map.

    Takes a complex cube as :func:`compute_rd_cube` returns it, or a magnitude
    cube, since ``|.|`` of a magnitude is itself.

    Sums ``|RD|^2`` over the antenna axis. Power is the only combination that
    makes sense ahead of a detector: it keeps the background in the Gamma
    family the CFAR threshold is derived for, which a magnitude average does
    not, and it needs no inter-antenna phase calibration, which a coherent sum
    does. The coherent and magnitude-average combines the dApp and
    ``examples/scripts/process_rd_video_sync.py`` offer are display-side reductions on
    a different code path.

    Summing ``A`` independent antennas leaves the background Gamma(``A``), not
    exponential -- exponential is the ``A = 1`` case. The detector has to be
    told, or it thresholds for the wrong distribution: pass ``A`` as
    :func:`detect_observations`' ``n_integrated``.

    Parameters
    ----------
    radar_cube : array_like or torch.Tensor
        Range-Doppler cube ``[n_doppler, n_range, n_rx_ant]``, complex as
        :func:`compute_rd_cube` returns it or already a magnitude.

    Returns
    -------
    np.ndarray or torch.Tensor
        Power map ``[n_doppler, n_range]``, the sum of ``|RD|^2`` over the
        antenna axis, of the cube's kind.
    """
    xp, _like = _backend.array_namespace(radar_cube)
    return xp.sum(xp.abs(xp.asarray(radar_cube)) ** 2, axis=-1)


def neural_mti_map(
    stage: NeuralMtiStage,
    power_map,
    axis_bins,
    *,
    ports,
    preprocessing,
    slot_rate_hz: float,
    link_id: str,
    time_s: float,
) -> tuple[Any, tuple]:
    """A CPI's combined power map through a NeuralMTI stage, for the detector.

    The step between :func:`combine_antennas` and the detector, the same in the
    ray-traced and the measured application. Besides the clutter-suppressed map
    the chain already has, the network reads the CPI's unsuppressed map, which
    this computes from the same CSI, and the link's earlier CPIs, which the
    stage keeps; it sees range bins from path length zero up to the span it was
    trained on, so the map and its range axis are cropped to that span.

    The antennas are combined as the chain does, by summed power. NeuralMTI
    v0.1.0 was trained on the mean of the antennas' magnitudes, which differs
    only by cell-dependent antenna gains; see the ``neural_mti`` README.

    It takes one map, not a batch as the detector after it does: the stage
    filters a CPI against the link's earlier ones, so the maps of a link pass
    through one at a time and in time order. A torch map stays on its device:
    the unsuppressed map is computed there from the ports, the stage runs on its
    own device, and the result comes back as a tensor where ``power_map`` was.

    Parameters
    ----------
    stage : aerial_isac.pipeline.neural_mti.stage.NeuralMtiStage
        The run's stage, holding each link's history: a link's CPIs must come
        in time order.
    power_map : array_like or torch.Tensor
        ``[n_doppler, n_range]``, one map: :func:`combine_antennas` of the
        suppressed cube (summed over the ports, if there are several).
    axis_bins : tuple of array_like
        The map's ``(Doppler, range)`` bins.
    ports : sequence of array_like or torch.Tensor
        The CPI's CSI ``[n_rx_ant, n_slots, n_tones]``, one per port.
    preprocessing : PreprocessingConfig
        What made ``power_map``; checked against the checkpoint
        (:meth:`~aerial_isac.pipeline.neural_mti.stage.NeuralMtiStage.check_chain`).
    slot_rate_hz : float
    link_id, time_s
        Which history the CPI joins, and when it starts.

    Returns
    -------
    power : np.ndarray or torch.Tensor
        ``[n_doppler, n_columns]``, the filtered map as power: float64 NumPy
        for an array ``power_map``, a float32 tensor on its device for a tensor.
    axis_bins : tuple of np.ndarray
        Its bins: the Doppler bins, and the first ``n_columns`` range bins.
    """
    first = ports[0]
    stage.check_chain(
        preprocessing=preprocessing,
        n_slots=int(first.shape[1]),
        n_tones=int(first.shape[2]),
        axis_bins=axis_bins,
    )
    raw_pre = replace(preprocessing, clutter="none", clutter_band_hz=None, static_spatial_null_rank=0)
    maps = [
        combine_antennas(compute_rd_cube(port, raw_pre, slot_rate_hz=slot_rate_hz)) for port in ports
    ]
    raw_map = maps[0]
    for m in maps[1:]:
        raw_map = raw_map + m
    doppler_bins, range_bins = axis_bins
    range_bins = np.asarray(range_bins)
    # The span the network was trained on starts at path length zero: pick it by
    # bin coordinate, since a centred axis (the measured application's) begins
    # at minus half its ambiguity, not at zero.
    first = int(np.searchsorted(range_bins, -0.5 * abs(range_bins[1] - range_bins[0])))
    n_columns = stage.cfg.n_range
    if first + n_columns > range_bins.size:
        raise ValueError(
            f"the range axis has {range_bins.size - first} bins from path length 0, "
            f"the checkpoint {n_columns}"
        )
    cols = slice(first, first + n_columns)
    power: Any
    if isinstance(power_map, torch.Tensor):
        if not isinstance(raw_map, torch.Tensor):
            raw_map = torch.as_tensor(np.asarray(raw_map), device=power_map.device)
        power = stage(link_id, torch.sqrt(power_map[:, cols]),
                      torch.sqrt(raw_map[:, cols]), time_s) ** 2
    else:
        suppressed = np.asarray(power_map)
        raw = _to_numpy(raw_map)
        filtered = stage(link_id, np.sqrt(suppressed[:, cols]), np.sqrt(raw[:, cols]), time_s)
        power = np.asarray(filtered, dtype=np.float64) ** 2
    return power, (np.asarray(doppler_bins), range_bins[cols])


def neural_mti_cfar(cfar: CfarConfig) -> CfarConfig:
    """``cfar`` for the map :func:`neural_mti_map` returns.

    Its range columns are a crop, not neighbouring FFT bins, so the detector
    must not wrap over the range edges."""
    wrap = [bool(w) for w in np.broadcast_to(np.asarray(cfar.wrap, dtype=bool), (2,))]
    return replace(cfar, wrap=[wrap[0], False])


def full_range_ambiguity(axis_bins) -> float:
    """The ambiguity interval of the full range axis, as :func:`neural_mti_map`
    is given it: cropping the map does not change the delay-alias period, so
    pass the observations this before the crop
    (``replace(obs, range_ambiguity_m=...)``)."""
    range_bins = np.asarray(axis_bins[1])
    return float((range_bins[1] - range_bins[0]) * range_bins.size)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _local_maximum_peaks(power_map, detections, size, wrap) -> np.ndarray:
    """The detections no larger detection within ``size`` bins exceeds, as
    ``[n_peaks, ndim]`` cell indices.

    Neighbours are read from the CFAR-masked map, so a cell that failed CFAR
    never suppresses one that passed, and every group keeps at least its
    largest detection.
    """
    xp, _like = _backend.array_namespace(power_map, detections)
    masked = xp.where(detections, power_map, -math.inf)
    return xp.stack(xp.nonzero(detections & local_maximum_mask(masked, size, wrap)), axis=-1)


def _to_numpy(values) -> np.ndarray:
    """``values`` on the host: a tensor is copied back from its device."""
    if array_api_compat.is_torch_array(values):
        return values.cpu().numpy()
    return np.asarray(values)


def _connected_component_peaks(power_map, detections, wrap) -> tuple[np.ndarray, np.ndarray]:
    """The connected components of ``detections`` as a label map, and the
    largest cell of each as ``[n_peaks, ndim]`` cell indices, in label order."""
    labels, n_components = connected_components(detections, wrap)
    # One pass over the map for all components, rather than one per
    # component: at a raised pfa there are thousands of them.
    peaks = ndimage.maximum_position(power_map, labels, range(1, n_components + 1))
    return labels, np.asarray(peaks, dtype=int).reshape(-1, detections.ndim)


def _crlb_std(rayleigh_cell: float, snr_linear, n_integrated: int = 1) -> np.ndarray:
    """Standard deviation of a peak location, from its SNR.

    The Cramer-Rao bound for the frequency of one tone in white noise,
    ``(sqrt(3) / pi) * rayleigh_cell / sqrt(2 * n_integrated * SNR)``, with
    ``rayleigh_cell`` the untapered aperture's resolution cell (one bin of an
    FFT that is not zero-padded) and ``SNR`` the peak cell over the local
    noise estimate. It is the accuracy a sub-bin refinement approaches at good
    SNR, and its only measured input is that SNR, which is why §3.5 can say
    the accuracy of a peak is set by its SNR and not by the cell spacing.

    Three things set it, each of which a coarser form gets wrong:

    * **The constant.** The radar rule of thumb ``resolution / sqrt(2 SNR)``
      leaves out ``sqrt(3) / pi`` and so overstates the bound by
      ``pi / sqrt(3)``, about 1.8.
    * **The antennas.** A map that sums the power of ``n_integrated``
      independent channels has the per-cell SNR of one -- signal and noise
      mean grow alike -- but locates the peak from ``n_integrated``
      independent noise realisations, so the variance falls by that count.
    * **The taper.** Its SNR loss is already in the measured SNR. What it
      costs the location beyond that is a factor ``c_w`` on the standard
      deviation which depends on the window and is **not** applied here: the
      bound is that of an untapered aperture, and a caller who wants the
      tapered spread multiplies by its window's ``c_w``. Using the
      window-broadened resolution cell instead would overstate the cost.

    At low SNR, near the detection threshold, the actual spread rises above
    the bound, as for any estimator.

    Note this is *not* read off :func:`aerial_isac.sensing.peak.parabolic_refine`'s
    curvature. Curvature measures the fitted main-lobe width, which at any
    usable SNR is the window's width and therefore already known; what it adds
    over the closed form above is the fit's noise, not information.
    """
    snr_linear = np.maximum(np.asarray(snr_linear, dtype=float), 1e-30)
    return (np.sqrt(3.0) / np.pi) * float(rayleigh_cell) / np.sqrt(2.0 * int(n_integrated) * snr_linear)


def _axis_metadata(axis_bins, axis_resolution) -> dict:
    """The axis fields :class:`ObservationSet` carries.

    The ambiguity interval of a cyclic axis is its full span, so it is derived
    from the bins rather than asked for separately.
    """
    velocity_bins, range_bins = axis_bins
    velocity_resolution_mps, range_resolution_m = axis_resolution
    return {
        "range_ambiguity_m": float((range_bins[1] - range_bins[0]) * range_bins.size),
        "velocity_ambiguity_mps": float(abs(velocity_bins[1] - velocity_bins[0]) * velocity_bins.size),
        "range_resolution_m": float(range_resolution_m),
        "velocity_resolution_mps": float(velocity_resolution_mps),
    }


def _observations_from(
    refined, powers, noise_at_peak, axis_bins, axis_oversampling, *, n_integrated: int, refine: bool
) -> list[Observation]:
    """One map's peaks as physical observations, built on the host from their
    refined ``[n_peaks, 2]`` ``(doppler, range)`` cells, powers and local
    noise; ``refine`` off means the cells were left at their centres."""
    velocity_bins, range_bins = axis_bins
    velocity_oversampling, range_oversampling = axis_oversampling
    range_spacing = float(range_bins[1] - range_bins[0])
    velocity_spacing = float(velocity_bins[1] - velocity_bins[0])

    # Both axes are uniform, so a fractional bin index maps linearly - and
    # keeps its meaning past the ends of a cyclic axis, unlike interpolation
    # clamped to the sampled bins.
    velocities = velocity_bins[0] + refined[:, 0] * velocity_spacing
    ranges = range_bins[0] + refined[:, 1] * range_spacing

    noise = np.maximum(np.asarray(noise_at_peak, dtype=float), 1e-30)
    snr_linear = powers / noise
    # A Nyquist (Rayleigh) cell spans `oversampling` bins of the map.
    range_std = _crlb_std(abs(range_spacing) * range_oversampling, snr_linear, n_integrated)
    velocity_std = _crlb_std(abs(velocity_spacing) * velocity_oversampling, snr_linear, n_integrated)
    if not refine:
        # A position left at its cell's centre is also quantised: uniformly
        # within half a bin, a standard deviation of bin / sqrt(12), which no
        # SNR removes.
        range_std = np.hypot(range_std, abs(range_spacing) / np.sqrt(12.0))
        velocity_std = np.hypot(velocity_std, abs(velocity_spacing) / np.sqrt(12.0))

    return [
        Observation(
            range_m=float(r),
            velocity_mps=float(v),
            power=float(p),
            snr=float(s),
            range_std_m=float(rs),
            velocity_std_mps=float(vs),
        )
        for r, v, p, s, rs, vs in zip(
            ranges, velocities, powers, snr_linear, range_std, velocity_std, strict=True
        )
    ]


def _nyquist_cells_to_bins(width, axis_oversampling) -> np.ndarray:
    """Per-axis widths in Nyquist resolution cells -> whole bins of the map.

    A Nyquist cell spans ``axis_oversampling`` bins, so the width in bins is
    the product, rounded up so the window never covers less than asked; the
    product is rounded first so float error does not add a bin.
    """
    width = np.broadcast_to(np.asarray(width, dtype=float), (2,))
    oversampling = np.broadcast_to(np.asarray(axis_oversampling, dtype=float), (2,))
    return np.array(
        [math.ceil(round(w * o, 9)) for w, o in zip(width, oversampling, strict=True)], dtype=int
    )


def _extent_to_bins(extent, axis_bin_spacing) -> np.ndarray:
    """Per-axis extents in the axes' units -> whole bins of the map.

    Rounded up, as :func:`_nyquist_cells_to_bins` rounds, so the window never
    covers less than asked.
    """
    extent = np.broadcast_to(np.asarray(extent, dtype=float), (2,))
    spacing = np.abs(np.broadcast_to(np.asarray(axis_bin_spacing, dtype=float), (2,)))
    return np.array(
        [math.ceil(round(e / s, 9)) for e, s in zip(extent, spacing, strict=True)], dtype=int
    )


def axis_bin_spacing(axis_bins: Sequence[npt.ArrayLike]) -> tuple[float, ...]:
    """The bin spacing of each axis, in its units, from its uniformly spaced
    bins: what turns :class:`CfarConfig`'s extents into bins of a map."""
    return tuple(abs(float(np.asarray(bins)[1] - np.asarray(bins)[0])) for bins in axis_bins)


def guard_bins(cfg: CfarConfig, *, axis_oversampling, axis_bin_spacing) -> np.ndarray:
    """The guard per side in bins of a map: the wider of
    :attr:`CfarConfig.guard_width` and :attr:`CfarConfig.guard_extent`."""
    return np.maximum(
        _nyquist_cells_to_bins(cfg.guard_width, axis_oversampling),
        _extent_to_bins(cfg.guard_extent, axis_bin_spacing),
    )


@dataclass
class CfarStage:
    """Everything CFAR computes on one map: the threshold and the cells it
    flags.

    Returned whole by :func:`cfar_stage` for a caller that needs to see the
    stage rather than only its result; :func:`group_detections` reduces its
    :attr:`detections` to peak cells.
    """

    guard_cells: np.ndarray
    """The guard in bins of this map, per side, as ``[Doppler, range]``:
    :func:`guard_bins`."""
    training_cells: np.ndarray
    """The configured training extent beyond the guard in bins of this map,
    per side, as ``[Doppler, range]``."""
    threshold_factor: float
    """Threshold over the local noise estimate, as a linear power ratio."""
    threshold: np.ndarray
    """Threshold per cell, shaped like the map: ``noise * threshold_factor``."""
    noise: np.ndarray
    """Local noise-plus-clutter estimate per cell, as a mean: the training mean
    for ``"ca"``; for ``"os"`` the order statistic over
    :func:`aerial_isac.sensing.peak.os_noise_scale`, which estimates the same mean in a
    homogeneous background. ``"os"`` gives it exactly only near the threshold;
    :meth:`noise_at` gives it exactly anywhere."""
    detections: np.ndarray
    """Boolean mask of the flagged cells."""
    exact_noise: Callable[[np.ndarray], np.ndarray] | None = None
    """The exact :attr:`noise` at ``(M, 2)`` cells, where :attr:`noise` is not
    exact everywhere; ``None`` where it is."""

    def noise_at(self, cells) -> np.ndarray:
        """The exact noise estimate at ``(M, noise.ndim)`` cells, such as the
        peaks an SNR is measured at, a batch's indices first; a tensor
        on :attr:`noise`'s device when it is one, ``cells`` too."""
        xp, _like = _backend.array_namespace(self.noise, cells)
        ndim = self.noise.ndim
        cells = xp.reshape(xp.asarray(cells, dtype=xp.int64), (-1, ndim))
        if self.exact_noise is not None:
            return self.exact_noise(cells)
        return self.noise[tuple(cells[:, i] for i in range(ndim))]


def cfar_stage(
    power_map,
    cfg: CfarConfig,
    *,
    axis_oversampling: Sequence[float],
    axis_bin_spacing: Sequence[float],
    n_integrated: int = 1,
) -> CfarStage:
    """CFAR on a range-Doppler power map, by :attr:`CfarConfig.method`.

    The first step of :func:`detect_observations`, exposed so it can be
    inspected: it thresholds every cell against its training window.
    :func:`group_detections` is the second. It does not map any cell to
    physical units; the axes' oversampling and bin spacing only turn the
    windows, configured in Nyquist cells and in the axes' units, into bins.

    Parameters
    ----------
    power_map : array_like or torch.Tensor
        Antenna-combined RD power, ``[n_doppler, n_range]``. Thresholded in
        float64 whichever its dtype, so a map detects the same in either
        kind; a tensor on its device, giving a :class:`CfarStage` of tensors.
        Maps with leading batch axes, ``[..., n_doppler, n_range]``, are
        thresholded map by map, with ``"ca"`` only.
    cfg : CfarConfig
        Method, window widths, ``pfa`` and wrap; the grouping fields are not
        read.
    axis_oversampling : sequence of float
        Bins per Nyquist cell per axis, as for :func:`detect_observations`.
    axis_bin_spacing : sequence of float
        Bin spacing per axis in its units, m/s and m: :func:`axis_bin_spacing`
        of the map's axes.
    n_integrated : int, default 1
        Independent power samples summed into each cell; see
        :func:`detect_observations`.
    """
    xp, _like = _backend.array_namespace(power_map)
    power_map = xp.asarray(power_map, dtype=xp.float64)
    wrap = [bool(w) for w in np.broadcast_to(np.asarray(cfg.wrap, dtype=bool), (2,))]
    guard = guard_bins(cfg, axis_oversampling=axis_oversampling, axis_bin_spacing=axis_bin_spacing)
    training = _extent_to_bins(cfg.training_extent, axis_bin_spacing)
    # The CFAR functions take widths as sequences of int, not arrays.
    guard_cells, training_cells = guard.tolist(), training.tolist()
    # The window is zero wide along a batch axis, so no cell sees another map.
    batch = [0] * (power_map.ndim - 2)
    if batch and cfg.method != "ca":
        raise ValueError(
            f"maps with batch axes are thresholded with method 'ca' only, got {cfg.method!r}"
        )

    # ca_cfar returns the local noise-plus-clutter estimate each SNR is
    # measured against, not the threshold, so the factor only sets the
    # threshold and must not be divided out again.
    exact_noise = None
    if cfg.method == "ca":
        threshold_factor = ca_cfar_threshold_factor(guard_cells, training_cells, cfg.pfa, n_integrated)
        detections, noise_map = ca_cfar(
            power_map,
            guard_cells=batch + guard_cells,
            training_cells=batch + training_cells,
            wrap=[False] * len(batch) + wrap,
            threshold_factor=threshold_factor,
        )
    elif cfg.method == "os":
        os_factor = os_cfar_threshold_factor(
            guard_cells, training_cells, cfg.pfa, cfg.os_rank, n_integrated
        )
        detections, order_statistic = os_cfar(
            power_map,
            guard_cells=guard_cells,
            training_cells=training_cells,
            wrap=wrap,
            rank=cfg.os_rank,
            threshold_factor=os_factor,
        )
        # Expressed against a mean-noise estimate, as CA's is, so an SNR means
        # the same whichever method measured it.
        scale = os_noise_scale(guard_cells, training_cells, cfg.os_rank, n_integrated)
        threshold_factor = os_factor * scale
        noise_map = order_statistic / scale

        def exact_noise(cells):
            order = os_order_statistic(
                power_map, cells, guard_cells, training_cells, wrap, rank=cfg.os_rank
            )
            return order / scale
    else:
        # CfarConfig checks method when it is built, not when it is assigned.
        raise ValueError(f"method must be one of {', '.join(CFAR_METHODS)}, got {cfg.method!r}")
    return CfarStage(
        guard_cells=guard,
        training_cells=training,
        threshold_factor=float(threshold_factor),
        threshold=noise_map * threshold_factor,
        noise=noise_map,
        detections=detections,
        exact_noise=exact_noise,
    )


@dataclass
class DetectionGroups:
    """The peak cells the flagged cells of one map are reduced to, one per
    group, as :func:`group_detections` finds them."""

    grouping_cells: np.ndarray
    """The configured grouping width in bins of this map, per side, as
    ``[Doppler, range]``; used only by ``"local_maximum"`` grouping."""
    labels: np.ndarray | None
    """Group label per cell under ``"connected_components"`` grouping, 0
    where nothing was flagged and ``1..n`` for the groups. ``None`` under
    ``"local_maximum"``, which keeps peaks without partitioning the flagged
    cells into groups."""
    peak_cells: np.ndarray
    """``[n_groups, ndim]`` index of each group's peak cell, its batch indices
    first for maps with batch axes. Under
    ``"connected_components"`` in the order of the labels, row ``k`` being
    group ``k + 1``; under ``"local_maximum"`` in row-major cell order."""

    @property
    def n_groups(self) -> int:
        return int(self.peak_cells.shape[0])


def group_detections(
    power_map, detections, cfg: CfarConfig, *, axis_bin_spacing: Sequence[float]
) -> DetectionGroups:
    """Reduce the flagged cells of a map to one peak cell per target.

    The second step of :func:`detect_observations`, after
    :func:`cfar_stage`: a target's main lobe crosses the threshold in several
    neighbouring cells, and each group of them becomes one peak, by
    :attr:`CfarConfig.grouping`.

    Parameters
    ----------
    power_map : array_like or torch.Tensor
        Antenna-combined RD power, ``[n_doppler, n_range]``, which the peaks
        are the largest cells of. On a tensor, the peaks are found on its
        device and :attr:`DetectionGroups.peak_cells` is a tensor there; only
        ``"local_maximum"`` takes one. Maps with leading batch axes,
        ``[..., n_doppler, n_range]``, are grouped map by map, with
        ``"local_maximum"`` only, and each peak cell starts with its map's
        batch indices.
    detections : array_like of bool or torch.Tensor
        The flagged cells, shaped like ``power_map``: :attr:`CfarStage.detections`.
    cfg : CfarConfig
        Grouping method, grouping extent and wrap.
    axis_bin_spacing : sequence of float
        Bin spacing per axis in its units, which turns the grouping extent
        into bins: :func:`axis_bin_spacing` of the map's axes.
    """
    xp, _like = _backend.array_namespace(power_map, detections)
    power_map = xp.asarray(power_map, dtype=xp.float64)
    detections = xp.asarray(detections, dtype=xp.bool)
    wrap = [bool(w) for w in np.broadcast_to(np.asarray(cfg.wrap, dtype=bool), (2,))]
    grouping = _extent_to_bins(cfg.grouping_extent, axis_bin_spacing)
    batch = [0] * (power_map.ndim - 2)
    if batch and cfg.grouping != "local_maximum":
        raise ValueError(
            f"maps with batch axes are grouped by 'local_maximum' only, got {cfg.grouping!r}"
        )
    if cfg.grouping == "local_maximum":
        labels = None
        size = np.concatenate([np.zeros(len(batch), dtype=grouping.dtype), grouping])
        peak_cells = _local_maximum_peaks(power_map, detections, size, [False] * len(batch) + wrap)
    elif cfg.grouping == "connected_components":
        labels, peak_cells = _connected_component_peaks(power_map, detections, wrap)
    else:
        # A value set by assignment after construction escapes __post_init__.
        raise ValueError(f"grouping must be one of {', '.join(GROUPING_METHODS)}, got {cfg.grouping!r}")
    return DetectionGroups(grouping_cells=grouping, labels=labels, peak_cells=peak_cells)


def _detect_cfar(
    power_maps,
    cfg: CfarConfig,
    *,
    axis_bins,
    axis_resolution,
    axis_oversampling,
    n_integrated: int = 1,
) -> np.ndarray:
    """CFAR detections -> grouped peaks -> observations, for every map of
    ``[..., n_doppler, n_range]``: an object array of the batch's shape."""
    xp, like = _backend.array_namespace(power_maps)
    power_maps = xp.asarray(power_maps, dtype=xp.float64)
    batch_shape = tuple(power_maps.shape[:-2])
    n_batch = len(batch_shape)
    spacing = axis_bin_spacing(axis_bins)
    stage = cfar_stage(
        power_maps,
        cfg,
        axis_oversampling=axis_oversampling,
        axis_bin_spacing=spacing,
        n_integrated=n_integrated,
    )
    groups = group_detections(power_maps, stage.detections, cfg, axis_bin_spacing=spacing)
    peaks = xp.reshape(xp.asarray(groups.peak_cells, dtype=xp.int64), (-1, power_maps.ndim))

    # Per peak: its map's index, its refined (doppler, range) cell, its power
    # and its local noise, gathered on the maps' device so that one copy reads
    # every map's peaks back.
    if peaks.shape[0]:
        # Every axis of an RD map is a DFT output and therefore cyclic, which
        # is the edge policy parabolic_refine applies: a peak on the seam
        # refines against its true neighbour rather than a repeat of itself.
        # The parabola is fitted to log power, where a tapered main lobe is
        # close to parabolic: on linear power the fit is biased by up to 3.6%
        # of a resolution cell at 1.25x oversampling with a Hann taper, on log
        # power by 0.45%, which is what lets the detector's FFTs be
        # oversampled only modestly.
        if cfg.sub_bin_refinement:
            log_power = xp.log(xp.clip(power_maps, min=xp.finfo(xp.float64).tiny))
            refined, _curvature = parabolic_refine(log_power, peaks, ndim=2)
        else:
            refined = xp.astype(peaks[:, n_batch:], xp.float64)
        powers = power_maps[tuple(peaks[:, axis] for axis in range(power_maps.ndim))]
        values = xp.concat(
            [
                xp.astype(peaks[:, :n_batch], xp.float64),
                refined,
                xp.reshape(powers, (-1, 1)),
                xp.reshape(stage.noise_at(peaks), (-1, 1)),
            ],
            axis=1,
        )
    else:
        values = xp.empty((0, n_batch + 4), dtype=xp.float64, device=like["device"])
    n_detected = xp.count_nonzero(stage.detections, axis=(-2, -1))
    found = _to_numpy(
        xp.concat([xp.reshape(values, (-1,)), xp.reshape(xp.astype(n_detected, xp.float64), (-1,))])
    )
    rows = found[: values.shape[0] * (n_batch + 4)].reshape(-1, n_batch + 4)
    n_detection_cells = found[rows.size :].astype(int).reshape(batch_shape)

    # Each map's rows, by the flat index of their map.
    if n_batch:
        flat = np.asarray(np.ravel_multi_index(rows[:, :n_batch].astype(int).T, batch_shape))
    else:
        flat = np.zeros(len(rows), dtype=int)
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(math.prod(batch_shape) + 1))
    out = np.empty(batch_shape, dtype=object)
    for m, cell in enumerate(np.ndindex(batch_shape)):
        mine = rows[order[bounds[m] : bounds[m + 1]], n_batch:]
        observations = _observations_from(
            mine[:, :2],
            mine[:, 2],
            mine[:, 3],
            axis_bins,
            axis_oversampling,
            n_integrated=n_integrated,
            refine=cfg.sub_bin_refinement,
        )
        out[cell] = _observation_set(
            observations,
            cfg,
            n_detection_cells=int(n_detection_cells[cell]),
            n_groups=len(mine),
            guard_cells=stage.guard_cells,
            training_cells=stage.training_cells,
            grouping_cells=groups.grouping_cells,
            map_shape=tuple(power_maps.shape[-2:]),
            axis_bins=axis_bins,
            axis_resolution=axis_resolution,
        )
    return out


def _observation_set(
    observations: list[Observation],
    cfg: CfarConfig,
    *,
    n_detection_cells: int,
    n_groups: int,
    guard_cells,
    training_cells,
    grouping_cells,
    map_shape: tuple[int, ...],
    axis_bins,
    axis_resolution,
) -> ObservationSet:
    """One map's observations as an :class:`ObservationSet`, strongest first,
    with what its CFAR and grouping did."""
    observations.sort(key=lambda o: -o.snr)

    return ObservationSet(
        observations=observations,
        detector=type(cfg).__name__,
        detector_info={
            "method": cfg.method,
            **({"os_rank": float(cfg.os_rank)} if cfg.method == "os" else {}),
            "n_detection_cells": n_detection_cells,
            "n_groups": n_groups,
            # Both forms: the widths as configured, and the bins they became
            # on this map, which is what the threshold was derived for.
            "guard_width": [float(g) for g in np.broadcast_to(cfg.guard_width, (2,))],
            "guard_extent": [float(g) for g in np.broadcast_to(cfg.guard_extent, (2,))],
            "training_extent": [float(t) for t in np.broadcast_to(cfg.training_extent, (2,))],
            "guard_cells": [int(g) for g in guard_cells],
            "training_cells": [int(t) for t in training_cells],
            "pfa": float(cfg.pfa),
            "wrap": [bool(w) for w in np.broadcast_to(np.asarray(cfg.wrap, dtype=bool), (2,))],
            "grouping": cfg.grouping,
            "grouping_extent": [float(g) for g in np.broadcast_to(cfg.grouping_extent, (2,))],
            "grouping_cells": [int(g) for g in grouping_cells],
            "expected_false_alarm_cells": float(cfg.pfa * math.prod(map_shape)),
        },
        **_axis_metadata(axis_bins, axis_resolution),
    )


def detect_observations(
    power_maps,
    detector: CfarConfig,
    *,
    axis_bins: Sequence[npt.ArrayLike],
    axis_resolution: Sequence[float],
    axis_oversampling: Sequence[float],
    n_integrated: int = 1,
) -> np.ndarray:
    """Range-Doppler power maps -> the observations in each.

    Every step runs on the whole batch: CFAR and the peak search with a
    window no deeper than one map, so a cell sees only its own map's
    neighbourhood, and the peaks of every map are read back to the host in
    one copy.

    Parameters
    ----------
    power_maps : array_like or torch.Tensor
        Antenna-combined RD **power**, shape ``[..., n_doppler, n_range]``:
        any number of leading batch axes, none for a single map. A tensor is
        detected on its device, and only its peaks are copied back;
        ``"local_maximum"`` grouping takes one, ``"connected_components"``
        does not.
    detector : CfarConfig
        Which detection method to run, and its knobs. The method is selected
        by this argument's type. One applies to every map of the batch, as do
        the axes and ``n_integrated`` below: maps that need another detector
        configuration, other axes or another ``n_integrated`` take a call of
        their own.
    axis_bins : sequence of array_like
        One uniformly-spaced bin array per map axis, the last two axes of
        ``power_maps``, in their order: ``axis_bins[0]`` labels axis ``-2`` and
        ``axis_bins[1]`` axis ``-1``; the batch axes have none. So today that is
        ``(velocity_bins, range_bins)`` as
        :func:`aerial_isac.sensing.rangedoppler.compute_srs_rd_axes` returns them. Their
        spacing and span are read from them, so nothing can disagree with the
        map they label. The arrays need not share a length -- the delay axis
        is usually the longer -- so this is a sequence of arrays rather than
        one rectangular array. The range axis must be the bistatic path
        length, ``range_mode="bistatic"`` to that helper, and the Doppler
        axis the range rate, ``velocity_mode="range_rate"``, since those are
        what an :class:`Observation` reports. An axis may descend, as that
        range-rate axis does.
    axis_resolution : sequence of float
        Window-broadened resolution cell per axis, in the same order. *Not*
        the bin spacing: zero padding and the window both separate the two,
        by a factor of 2 to 4 at the operating points here, and neither is
        recoverable from ``axis_bins``. Carried onto the result, where a
        tracker needs them to size its gate.
    axis_oversampling : sequence of float
        FFT size over the number of samples transformed, per axis in the same
        order -- the bins per Nyquist resolution cell, which is what turns
        the CFAR guard width into bins of this map, and the bin spacing into
        the Nyquist cell the reported uncertainty is scaled by. The CFAR
        extents are turned into bins by the bin spacing of ``axis_bins``.
        ``velocity_oversampling`` and ``range_oversampling`` in
        :func:`aerial_isac.sensing.rangedoppler.compute_srs_rd_axes`' output.
    n_integrated : int, default 1
        Independent power samples summed into each cell of a map.
        :func:`combine_antennas` sums ``|RD|^2`` over the receive antennas, so
        this is that antenna count; the default describes a single-channel map.
        It also scales the reported uncertainty: a peak located from that many
        independent channels is that many times less variable.

    Returns
    -------
    np.ndarray of ObservationSet
        An object array of the batch's shape, 0-d for a single map
        (``.item()`` gives its set). Each set is sorted by SNR, strongest
        first. **Unrestricted**: every observation found is returned,
        including any past the unambiguous range or outside any velocity of
        interest. Cut the list down with :meth:`ObservationSet.restrict` at
        the call site.

    Raises
    ------
    TypeError
        If ``detector`` is not a recognised detection-method config.
    ValueError
        If there are batch axes and ``detector`` is not CA-CFAR with
        ``"local_maximum"`` grouping, the only detection that runs on a batch.

    Notes
    -----
    ``n_integrated`` sets the background distribution the CFAR threshold is
    derived for: Gamma of that order rather than exponential. Getting it wrong
    costs sensitivity rather than false alarms, since integration concentrates
    the background and an uncorrected threshold therefore sits too high -- at
    four antennas the exponential form thresholds 4.2 dB above what the
    requested ``pfa`` asks for. See :func:`aerial_isac.sensing.peak.ca_cfar_threshold_factor`.

    It has to be passed rather than read off ``power_maps``, whose antenna axis
    is gone by the time it arrives: the combining is the caller's, so the count
    travels beside the map it describes and nothing checks that the two agree.
    """
    axis_bins = tuple(np.asarray(bins) for bins in axis_bins)
    axis_resolution = tuple(float(cell) for cell in axis_resolution)
    axis_oversampling = tuple(float(ratio) for ratio in axis_oversampling)
    if isinstance(detector, CfarConfig):
        return _detect_cfar(
            power_maps,
            detector,
            axis_bins=axis_bins,
            axis_resolution=axis_resolution,
            axis_oversampling=axis_oversampling,
            n_integrated=n_integrated,
        )
    raise TypeError(f"detector must be a CfarConfig, got {type(detector).__name__}")


def detect_in_window(
    power_maps,
    detector: CfarConfig,
    *,
    axis_bins: Sequence[npt.ArrayLike],
    axis_resolution: Sequence[float],
    axis_oversampling: Sequence[float],
    n_integrated: int,
    range_window_m: tuple[float, float],
    time: npt.ArrayLike,
    link_id: npt.ArrayLike,
) -> np.ndarray:
    """CPIs' observations as an application reports them.

    :func:`detect_observations` on each whole map of ``[..., n_doppler,
    n_range]``, stamped with its CPI's time and link, which only the
    application knows, then restricted to the reported window of path
    lengths, ``range_window_m``. ``time`` and ``link_id`` are shaped as the
    batch or broadcast to it. The detector is ungated by design; the window is
    the application's reporting choice. Every observation inside it is kept:
    how many to use is the consumer's to decide. The measured and the
    ray-traced applications both report through this, so a window means the
    same in both.

    Returns
    -------
    np.ndarray of tuple
        An object array of the batch's shape, 0-d for a single map, of
        ``(observations, n_found)``: the :class:`ObservationSet` that survives
        the window, and the count of observations over the whole map before
        it.
    """
    found = detect_observations(
        power_maps,
        detector,
        axis_bins=axis_bins,
        axis_resolution=axis_resolution,
        axis_oversampling=axis_oversampling,
        n_integrated=n_integrated,
    )
    times = np.broadcast_to(np.asarray(time, dtype=float), found.shape)
    link_ids = np.broadcast_to(np.asarray(link_id, dtype=object), found.shape)
    out = np.empty(found.shape, dtype=object)
    for cell in np.ndindex(found.shape):
        out[cell] = _in_window(
            found[cell], range_window_m=range_window_m, time=times[cell], link_id=link_ids[cell]
        )
    return out


def _in_window(
    obs: ObservationSet, *, range_window_m: tuple[float, float], time: float, link_id: str
) -> tuple[ObservationSet, int]:
    """One map's observations stamped with its ``time`` and ``link_id`` and
    restricted to ``range_window_m``, in place, with the count before the
    window: an element of :func:`detect_in_window`'s result."""
    obs.time = float(time)
    obs.link_id = link_id
    n_found = len(obs)
    obs.restrict(range_min_m=float(range_window_m[0]), range_max_m=float(range_window_m[1]))
    return obs, n_found


# ---------------------------------------------------------------------------
# Single strongest peak
# ---------------------------------------------------------------------------


def parabolic_refine_bounded(spectrum, peak_index) -> np.ndarray:
    """:func:`~aerial_isac.sensing.peak.parabolic_refine` on a spectrum whose
    axes are not cyclic.

    ``parabolic_refine`` treats every axis as cyclic, which a map cut to a
    search window, or an angle spectrum, is not. Here a peak on the first or
    last cell of an axis keeps its coarse index along that axis rather than
    being fitted through the cell on the opposite edge; the other axes are
    refined as usual. An axis of one or two cells, as a narrow search window
    leaves, has only edge cells, so it keeps its coarse index too.

    Parameters
    ----------
    spectrum : np.ndarray
        Real-valued magnitude or power.
    peak_index : array_like of int
        Coarse peak index, one entry per axis of ``spectrum``.

    Returns
    -------
    np.ndarray
        Fractional peak index, one entry per axis, within ``[0, n - 1]``.
    """
    spectrum = np.asarray(spectrum)
    peak_index = np.asarray(peak_index)
    refined = peak_index.astype(np.float64)
    # parabolic_refine needs three cells on every axis it is given, so it is
    # given only those: the spectrum through the peak, cut along the others.
    long_axes = [axis for axis, length in enumerate(spectrum.shape) if length >= 3]
    if long_axes:
        through_peak = tuple(
            slice(None) if axis in long_axes else int(peak_index[axis])
            for axis in range(spectrum.ndim)
        )
        refined[long_axes], _curvature = parabolic_refine(
            spectrum[through_peak], peak_index[long_axes]
        )
    edge = (peak_index == 0) | (peak_index == np.asarray(spectrum.shape) - 1)
    return np.where(edge, peak_index, refined)


def refine_rd_peak(rd_windowed, velocity_axis, range_axis):
    """The strongest cell of a windowed R-D map, refined between bins.

    Unlike :func:`detect_observations`, this sets no threshold and assumes one
    target: it takes the window's argmax, whatever its strength. The
    refinement is :func:`parabolic_refine_bounded`: a map cut to a search
    window is not cyclic, so a peak on its edge must not be fitted through the
    cell on the opposite edge.

    Parameters
    ----------
    rd_windowed : np.ndarray
        Magnitude map ``[num_doppler, num_range]``, cut to the search window.
    velocity_axis, range_axis : np.ndarray
        The window's bin centres along each axis, in m/s and m.

    Returns
    -------
    peak_idx : tuple of int
        ``(velocity, range)`` index of the strongest cell, in the window.
    refined : tuple of float
        ``(velocity_mps, range_m)`` of the parabolic fit through that cell and
        its neighbours, interpolated on the axes, so within the window.
    """
    vel_idx, range_idx = np.unravel_index(np.argmax(rd_windowed), rd_windowed.shape)
    vloc, rloc = parabolic_refine_bounded(rd_windowed, (vel_idx, range_idx))
    refined_vel = float(np.interp(vloc, np.arange(len(velocity_axis)), velocity_axis))
    refined_range = float(np.interp(rloc, np.arange(len(range_axis)), range_axis))
    return (int(vel_idx), int(range_idx)), (refined_vel, refined_range)
