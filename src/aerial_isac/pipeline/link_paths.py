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

"""A ray-traced link's channel, kept as its paths and sounded from them.

The half of :mod:`aerial_isac.pipeline.rt.run_rt_detection` that needs no ray tracer. That
application solves a link's paths at each snapshot of a run; what it keeps of
them is a :class:`LinkPaths` per snapshot -- each path's complex amplitude per
receive antenna, its delay and its Doppler shift, and the rays that involve a
target, which the ground truth is clustered from. Those are a few tens of
kilobytes, where the channel estimate of one CPI is megabytes, so a run keeps
the paths of every snapshot, writes them as a **path archive**
(:func:`save_path_archive`), and sounds one CPI at a time from them
(:func:`synthesize_comb_csi`). Detection, its figures and the ground truth can
then be rebuilt from an archive without Sionna RT.

Link budget
-----------
The channel estimate is in units of the receiver noise: its noise has unit
variance per comb tone, so ``|H|^2`` of a tone is that tone's SNR. Sionna RT's
path amplitudes are the gains for unit transmit power, so a tone's signal is
the path amplitudes scaled by the power on one of the reference signal's
resource elements -- the TX node's power spread evenly over the comb tones --
over the thermal noise in one subcarrier, ``k T F SCS``, with the RX node's
noise figure ``F`` (:func:`snr_per_tone`).

Range walk
----------
Each snapshot is solved once, at the middle of its CPI. Over the CPI a path's
phase turns at its Doppler shift, and its delay drifts at the rate that
Doppler implies, ``tau(t) = tau - f_D t / f_c``, so a target that moves by a
resolution cell within a CPI smears across range as it would on air. Sionna's
own CIR keeps the delays fixed over its time axis, which is what
``range_walk=False`` reproduces.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from aerial_isac.pipeline.detection import PreprocessingConfig, RadarCubeAxes
from aerial_isac.pipeline.evaluation import TruthReturn
from aerial_isac.pipeline.scenario_config import (
    LinkConfig,
    NetworkConfig,
    NodeConfig,
    NrConfig,
    SimulationConfig,
    WorldConfig,
)
from aerial_isac.sensing.const import BOLTZMANN, ROOM_TEMPERATURE_K
from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes
from aerial_isac.sensing.srs_pilot import build_srs_sequence

__all__ = [
    "LinkPaths",
    "PathArchive",
    "PlacedTarget",
    "RayTracedReturn",
    "TargetRays",
    "baseband_amplitude",
    "cluster_returns",
    "comb_tones",
    "config_digest",
    "cpi_cir",
    "cpi_sample_times",
    "find_node",
    "link_rd_axes",
    "link_rd_axes_mapping",
    "sound_cpi_direct",
    "link_ids",
    "load_path_archive",
    "save_path_archive",
    "snr_per_tone",
    "synthesize_comb_csi",
]

PATH_ARCHIVE_SCHEMA = "aerial-isac-path-archive/2"
"""Identifies a path archive's layout, so a reader can refuse one it cannot read.

Version 2 stores :attr:`LinkPaths.amplitude` in baseband; version 1 stored
Sionna's passband ``paths.a``, which :func:`load_path_archive` converts."""

_PASSBAND_PATH_ARCHIVE_SCHEMA = "aerial-isac-path-archive/1"
"""The schema of archives whose link amplitudes are passband, as Sionna's
``paths.a`` gives them; their target rays are baseband already."""


# ---------------------------------------------------------------------------
# What the paths say about the targets
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class PlacedTarget:
    """A target as placed in one link's scene, and how its paths name it."""

    name: str
    """As :attr:`TargetConfig.name`; also the target's name in the scene."""
    model: str
    """As :attr:`TargetConfig.model`."""
    position: np.ndarray
    """World-frame position of the target's centre [m]."""
    orientation: np.ndarray
    """``[yaw, pitch, roll]`` [rad], as :attr:`Pose.orientation`."""
    velocity: np.ndarray
    """World-frame velocity [m/s]."""
    radius_scale: float
    """As :attr:`TargetConfig.radius_scale`."""
    radius_m: float
    """The sphere's radius as the scene resolved it; 0 for a point, which is
    what makes the closed-form truth exact for it."""
    rcs_m2: float
    """As :attr:`TargetConfig.rcs_m2`."""
    object_id: int
    """Its ``scene.objects[name].object_id``, which ``paths.objects`` records
    for a ray bouncing off a sphere."""
    sensing_index: int | None
    """For a sensing target (any model but the sphere), its index among the
    scene's sensing targets, which
    ``paths.objects`` records instead of an object id for the scattering
    (``InteractionType.SENSING``) interaction; ``None`` for a sphere."""


@dataclass
class RayTracedReturn(TruthReturn):
    """One return in the ray-traced channel that involves a target."""

    kind: str = "direct"
    """``"direct"`` when its strongest ray scattered off one target and
    nothing else, ``"multipath"`` otherwise."""
    power: float = 0.0
    """Power of the coherent sum of its rays, in the units of
    ``|paths.a|^2``; comparable between returns, not with a map's units."""
    n_rays: int = 1
    """Rays grouped into the return."""
    range_spread_m: float = 0.0
    """How far apart in path length its rays are, which bounds how exactly any
    detector could match it."""


@dataclass
class TargetRays:
    """The rays of a link's ray-traced channel that involve a target, as plain
    arrays: what :func:`cluster_returns` makes ground truth of at whichever
    resolution the detection has, once the ray tracer's own objects are gone."""

    range_m: np.ndarray
    """Each ray's path length [m], ``(n,)``."""
    velocity_mps: np.ndarray
    """Its range rate [m/s], ``-f_D * lambda``, ``(n,)``."""
    amplitude: np.ndarray
    """Its complex baseband amplitude per antenna pair
    (:func:`baseband_amplitude`), ``(n_pairs, n)``."""
    label: list[str]
    """What it bounced off: the targets by name, and how many reflections."""
    kind: list[str]
    """``"direct"`` when it bounced off one target and nothing else,
    ``"multipath"`` otherwise."""


def baseband_amplitude(passband: np.ndarray, delay_s: np.ndarray, carrier_hz: float) -> np.ndarray:
    """Sionna RT's passband path coefficients ``paths.a`` in baseband, as
    ``paths.cir`` forms them: each path times ``exp(-2j pi f_c tau)``.

    ``passband`` is ``(..., n)`` over the ``n`` paths of ``delay_s``. The
    phase is formed in double precision: ``f_c tau`` runs to thousands of
    cycles, which single precision resolves to a few milliradians only.
    Invalid paths have zero amplitude, so their delay does not matter.
    """
    delay = np.asarray(delay_s, dtype=np.float64)
    return np.asarray(passband) * np.exp(-2j * np.pi * float(carrier_hz) * delay)


def cluster_returns(
    rays: TargetRays, *, range_resolution_m: float, velocity_resolution_mps: float
) -> list[RayTracedReturn]:
    """The returns ``rays`` form within the resolution cell given, as
    :func:`aerial_isac.pipeline.rt.run_rt_detection.ray_traced_ground_truth` describes;
    direct returns first, then by path length."""
    ranges, velocities, amplitude = rays.range_m, rays.velocity_mps, rays.amplitude
    power = (np.abs(amplitude) ** 2).sum(axis=0)
    if ranges.size == 0:
        return []

    # Strongest-first agglomeration: each remaining peak claims every ray
    # inside one resolution cell of it. Seeding from the strongest ray is what
    # makes the cluster centre the return the detector would actually find,
    # rather than a centroid dragged off by a weak neighbour.
    rows: list[dict] = []
    unclaimed = sorted(range(ranges.size), key=lambda i: -power[i])
    while unclaimed:
        seed = unclaimed[0]
        members = [
            i
            for i in unclaimed
            if abs(ranges[i] - ranges[seed]) <= range_resolution_m
            and abs(velocities[i] - velocities[seed]) <= velocity_resolution_mps
        ]
        unclaimed = [i for i in unclaimed if i not in set(members)]
        member_power = power[members]
        weight = member_power / member_power.sum()
        rows.append(
            {
                "name": rays.label[seed],
                "kind": rays.kind[seed],
                "range_m": float(np.dot(weight, ranges[members])),
                "velocity_mps": float(np.dot(weight, velocities[members])),
                "power": float(member_power.sum()),
                "members": list(members),
                "n_rays": len(members),
                "range_spread_m": float(ranges[members].max() - ranges[members].min()),
            }
        )

    # Agglomerating around a seed ray compares against that ray, but a cluster
    # reports its power-weighted mean, and two means can end up inside one cell
    # even though their seeds were not. Left alone that splits one return into
    # two rows and scores the weaker as a miss the detector could not avoid, so
    # merge on the means until they stop moving.
    merged = True
    while merged:
        merged = False
        rows.sort(key=lambda row: -row["power"])
        for i, row in enumerate(rows):
            for other in rows[:i]:
                if (
                    abs(row["range_m"] - other["range_m"]) <= range_resolution_m
                    and abs(row["velocity_mps"] - other["velocity_mps"]) <= velocity_resolution_mps
                ):
                    total = other["power"] + row["power"]
                    for key in ("range_m", "velocity_mps"):
                        other[key] = (other[key] * other["power"] + row[key] * row["power"]) / total
                    other["power"] = total
                    other["members"] += row["members"]
                    other["n_rays"] += row["n_rays"]
                    # The span of all the members: the larger of the two
                    # spreads misses the gap between the clusters.
                    member_ranges = ranges[other["members"]]
                    other["range_spread_m"] = float(member_ranges.max() - member_ranges.min())
                    rows.remove(row)
                    merged = True
                    break
            if merged:
                break

    # Until here ``power`` is the rays' summed power, which is what weights the
    # cluster means; from here on it is the power of their coherent sum.
    for row in rows:
        row["power"] = float((np.abs(amplitude[:, row.pop("members")].sum(axis=1)) ** 2).sum())

    # Direct returns first, then by path length.
    rows.sort(key=lambda row: (row["kind"] != "direct", row["range_m"]))
    # Several clusters can share a mechanism -- two reflections off the same
    # wall are one label and two returns -- and the report and the matcher key
    # on the name, so make the repeats distinct.
    seen: dict[str, int] = {}
    for row in rows:
        seen[row["name"]] = seen.get(row["name"], 0) + 1
    numbered: dict[str, int] = {}
    for row in rows:
        if 1 < seen[row["name"]]:
            numbered[row["name"]] = numbered.get(row["name"], 0) + 1
            row["name"] = f"{row['name']} #{numbered[row['name']]}"
    return [RayTracedReturn(**row) for row in rows]


# ---------------------------------------------------------------------------
# A link's paths at one instant
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class LinkPaths:
    """A link's solved paths at one instant: all a CPI around it is sounded
    from, and all its ground truth is clustered from."""

    time_s: float
    """The instant solved [s], on the trajectories' time scale: the middle of
    the snapshot's CPI."""
    amplitude: np.ndarray
    """Each path's complex baseband amplitude per receive antenna,
    ``(n_rx_ant, n)``, complex64, for unit transmit power: Sionna RT's
    passband ``paths.a`` times the carrier phase ``exp(-2j pi f_c tau)``
    (:func:`baseband_amplitude`), as ``paths.cir`` gives it at
    :attr:`time_s`."""
    delay_s: np.ndarray
    """Each path's delay [s], ``(n,)``."""
    doppler_hz: np.ndarray
    """Each path's Doppler shift [Hz], ``(n,)``."""
    rays: TargetRays
    """The paths that involve a target, for the ground truth."""
    targets: list[PlacedTarget]
    """The targets as placed at :attr:`time_s`."""

    @property
    def n_rx_ant(self) -> int:
        return int(self.amplitude.shape[0])


# ---------------------------------------------------------------------------
# Sounding a CPI from the paths
# ---------------------------------------------------------------------------


def snr_per_tone(tx: NodeConfig, rx: NodeConfig, n_tones: int, subcarrier_spacing_hz: float) -> float:
    """The SNR of a comb tone through a path of unit power gain, linear.

    ``tx``'s power spread evenly over the ``n_tones`` resource elements the
    reference signal occupies, over the thermal noise of ``rx``'s receiver in
    one subcarrier, ``k T F SCS``. The channel estimate a link's path
    amplitudes give is the amplitudes times the square root of this, with
    noise of unit variance.
    """
    power_per_tone_w = tx.tx_power_w / int(n_tones)
    noise_w = BOLTZMANN * ROOM_TEMPERATURE_K * rx.noise_figure * float(subcarrier_spacing_hz)
    return power_per_tone_w / noise_w


def comb_tones(link: LinkConfig, nr: NrConfig) -> tuple[np.ndarray, np.ndarray]:
    """The SRS pilot of ``link`` and the baseband frequency of each tone it occupies.

    The same pilot :class:`aerial_isac.pipeline.rt.nr_models.SRSModel` injects, from
    :func:`aerial_isac.sensing.srs_pilot.build_srs_sequence` on the carrier's grid of
    ``12 * n_prb`` subcarriers; a grid index ``i`` sits at
    ``(i - n // 2) * SCS``, as in Sionna's resource grid.

    Returns
    -------
    pilot : np.ndarray
        The pilot symbols, ``(n_tones,)`` complex64.
    frequency_hz : np.ndarray
        Each tone's offset from the carrier [Hz], ``(n_tones,)``.
    """
    grid = 12 * int(nr.n_prb)
    srs = link.srs
    pilot, tones = build_srs_sequence(
        config_idx=srs.config_idx,
        sequence_id=srs.sequence_id,
        comb_size=srs.comb_size,
        comb_offset=srs.comb_offset,
        cyclic_shift=srs.cyclic_shift,
        band_start_sc=srs.band_start_sc,
        grid_sc=grid,
    )
    return pilot, (tones - grid // 2) * float(nr.subcarrier_spacing_hz)


def cpi_sample_times(link: LinkConfig, nr: NrConfig) -> np.ndarray:
    """When each slot of a CPI samples the channel [s], from the CPI's middle.

    A slot samples it on the OFDM symbol carrying the SRS, ``srs.sym_idx`` of
    ``nr.symbols_per_slot``, so slot ``s`` is at
    ``(s + sym_idx / symbols_per_slot) / slot_rate`` from the CPI's start.
    """
    slot_rate_hz = float(nr.slot_rate_hz)
    slots = np.arange(int(link.n_slots), dtype=np.float64)
    start = (slots + link.srs.sym_idx / int(nr.symbols_per_slot)) / slot_rate_hz
    return start - link.n_slots / slot_rate_hz / 2.0


MOVING_CHUNK_ELEMENTS = 1 << 25
"""Elements of the ``(paths, slots, tones)`` phase tensor
:func:`synthesize_comb_csi` forms at once for the moving paths: 256 MB in
complex64."""


def synthesize_comb_csi(
    paths: LinkPaths,
    *,
    sample_times_s: np.ndarray,
    tone_frequency_hz: np.ndarray,
    carrier_hz: float,
    snr: float,
    noise_seeds: Sequence[int] | None,
    device: str | torch.device = "cpu",
    range_walk: bool = True,
) -> torch.Tensor:
    """One CPI of comb CSI, as an LS estimate of the SRS would give it.

    ``H[a, s, k] = sqrt(snr) * sum_p A[a, p] exp(2j pi f_D,p t_s)
    exp(-2j pi f_k tau_p(t_s)) + n[a, s, k]``, with ``n`` of unit variance:
    the channel at each sample time and tone, in units of the noise. A
    unit-modulus pilot despread by least squares leaves exactly that.

    Paths without Doppler -- the static scene, most of them -- are the same at
    every sample and are summed once; only the moving ones are summed per
    sample, a chunk of paths at a time.

    Parameters
    ----------
    paths : LinkPaths
    sample_times_s : np.ndarray
        When each slot samples the channel [s], from :attr:`LinkPaths.time_s`;
        :func:`cpi_sample_times`.
    tone_frequency_hz : np.ndarray
        Each comb tone's offset from the carrier [Hz]; :func:`comb_tones`.
    carrier_hz : float
        The link's carrier, which the delay drift is referred to.
    snr : float
        :func:`snr_per_tone`.
    noise_seeds : sequence of int, or None
        Seed of each slot's noise, one per sample; ``None`` for none, which
        is the noiseless channel scaled by ``sqrt(snr)``. Seeded per slot so
        that a slot two overlapping CPIs share carries the same noise in
        both, as one channel estimate does on air.
    device : str or torch.device
        Where to form the CSI; the result stays there.
    range_walk : bool
        Let each path's delay drift with its Doppler over the CPI. ``False``
        holds it, as Sionna's CIR does.

    Returns
    -------
    torch.Tensor
        ``(n_rx_ant, n_slots, n_tones)``, complex64, on ``device``.
    """
    device = torch.device(device)
    real = torch.float64
    amplitude = torch.as_tensor(paths.amplitude, device=device).to(torch.complex128)
    tau = torch.as_tensor(paths.delay_s, device=device, dtype=real)
    doppler = torch.as_tensor(paths.doppler_hz, device=device, dtype=real)
    t = torch.as_tensor(np.asarray(sample_times_s), device=device, dtype=real)
    f = torch.as_tensor(np.asarray(tone_frequency_hz), device=device, dtype=real)
    n_rx_ant, n_slots, n_tones = amplitude.shape[0], t.numel(), f.numel()

    # Zero-amplitude entries are padding of the solver's path list.
    live = amplitude.abs().sum(dim=0) > 0
    moving = live & (doppler != 0)
    static = live & ~moving

    two_pi_j = 2j * np.pi
    # Static: one frequency response, broadcast over slow time.
    response = amplitude[:, static] @ torch.exp(-two_pi_j * tau[static, None] * f[None, :])
    csi = response[:, None, :].expand(n_rx_ant, n_slots, n_tones).clone()

    index = torch.nonzero(moving).flatten()
    chunk = max(1, MOVING_CHUNK_ELEMENTS // max(1, n_slots * n_tones))
    for start in range(0, index.numel(), chunk):
        p = index[start : start + chunk]
        delay = tau[p, None] - (doppler[p, None] * t[None, :] / float(carrier_hz) if range_walk else 0.0)
        # [p, s, k]: Doppler rotation per sample, delay phase per sample and tone.
        phase = doppler[p, None, None] * t[None, :, None] - delay[:, :, None] * f[None, None, :]
        csi += torch.einsum("ap,psk->ask", amplitude[:, p], torch.exp(two_pi_j * phase))

    csi = (csi * float(np.sqrt(snr))).to(torch.complex64)
    if noise_seeds is not None:
        if len(noise_seeds) != n_slots:
            raise ValueError(f"{len(noise_seeds)} noise seeds for {n_slots} slots")
        noise = torch.empty((2, n_rx_ant, n_slots, n_tones), device=device, dtype=torch.float32)
        generator = torch.Generator(device=device)
        for slot, seed in enumerate(noise_seeds):
            generator.manual_seed(int(seed))
            noise[:, :, slot] = torch.randn(
                (2, n_rx_ant, n_tones), generator=generator, device=device, dtype=torch.float32
            )
        csi += torch.complex(noise[0], noise[1]) / np.sqrt(2.0)
    return csi


def find_node(nodes: Sequence[NodeConfig], name: str, role: str) -> NodeConfig:
    """Look up a node by name, or raise naming the ones that exist."""
    for node in nodes:
        if node.name == name:
            return node
    available = ", ".join(n.name for n in nodes)
    raise ValueError(f"{role}={name!r} is not a configured node; available: {available}")


def sound_cpi_direct(
    network: NetworkConfig,
    sim: SimulationConfig,
    link: LinkConfig,
    paths: LinkPaths,
    *,
    realisation: int = 0,
    noise: bool = True,
    device: str = "cpu",
):
    """One CPI of ``link``'s comb CSI around ``paths``, at the link budget, by
    :func:`synthesize_comb_csi`; what
    :func:`aerial_isac.pipeline.rt.run_rt_detection.sound_cpi` forms for
    ``channel="direct"``, and :mod:`aerial_isac.pipeline.plot_channel` again from a path
    archive.

    The noise is drawn per slot, each slot from its own seed, derived from
    ``sim.seed``, the link, the realisation and the slot's index on the slot
    grid from time zero (:meth:`SimulationConfig.stage_seed`): two CPIs that
    overlap carry the same noise in the slots they share, as a channel
    estimate that falls in two snapshots does on air, and a CPI formed again
    is the one detected on. The signal of a shared slot is not quite the same
    in both, each CPI's being extrapolated from the paths at its own middle.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``[n_rx_ant, n_slots, n_comb_tones]`` complex64: a numpy array for
        ``device="cpu"``, a tensor on ``device`` otherwise.
    """
    nr = network.nr
    tx_node = find_node(network.nodes, link.tx, "link.tx")
    rx_node = find_node(network.nodes, link.rx, "link.rx")
    _pilot, tone_hz = comb_tones(link, nr)
    snr = snr_per_tone(tx_node, rx_node, tone_hz.size, nr.subcarrier_spacing_hz)
    slot_rate_hz = float(nr.slot_rate_hz)
    first_slot = int(round((paths.time_s - link.n_slots / slot_rate_hz / 2) * slot_rate_hz))
    noise_key = ("link", link.tx, link.rx, "noise", int(realisation))
    # A string, since a slot before time zero has a negative index.
    noise_seeds = [sim.stage_seed(*noise_key, f"slot {first_slot + s}") for s in range(link.n_slots)]
    csi = synthesize_comb_csi(
        paths,
        sample_times_s=cpi_sample_times(link, nr),
        tone_frequency_hz=tone_hz,
        carrier_hz=link.carrier_frequency_hz,
        snr=snr,
        noise_seeds=noise_seeds if noise else None,
        device=device,
    )
    return csi.cpu().numpy() if device == "cpu" else csi


def link_rd_axes(
    network: NetworkConfig, link: LinkConfig, pre: PreprocessingConfig, n_tones: int
) -> RadarCubeAxes:
    """The axes of ``link``'s range-Doppler map as ``pre`` forms it.

    In this application's conventions: the range axis is the path length the
    delay measures, and the velocity axis that length's rate of change, which
    is what an :class:`~aerial_isac.pipeline.detection.Observation` reports. ``n_tones``
    is the comb CSI's tone count, its last axis.
    """
    return RadarCubeAxes.from_srs_rd_axes(link_rd_axes_mapping(network, link, pre, n_tones))


def link_rd_axes_mapping(
    network: NetworkConfig, link: LinkConfig, pre: PreprocessingConfig, n_tones: int
) -> dict:
    """:func:`link_rd_axes` as the mapping of
    :func:`aerial_isac.sensing.rangedoppler.compute_srs_rd_axes`, which the results
    record is still written from."""
    nr = network.nr
    return compute_srs_rd_axes(
        pre.fft_size_delay(int(n_tones)),
        pre.fft_size_doppler(link.n_slots),
        nr.subcarrier_spacing_hz,
        link.srs.comb_size,
        float(nr.slot_rate_hz),
        link.wavelength_m,
        range_mode="bistatic",
        num_tones=int(n_tones),
        num_slots=link.n_slots,
        range_window=pre.range_window,
        slow_time_window=pre.slow_time_window,
        velocity_mode="range_rate",
    )


def cpi_cir(paths: LinkPaths, sample_times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The paths as the time-varying CIR Sionna's OFDM channel takes, for the
    reference PHY chain: ``a[1, n_rx_ant, 1, 1, n, n_times]`` turning at each
    path's Doppler over ``sample_times_s``, and ``tau[1, 1, n]``, held, as
    Sionna's ``paths.cir`` gives them."""
    rotation = np.exp(2j * np.pi * paths.doppler_hz[:, None] * np.asarray(sample_times_s)[None, :])
    a = (paths.amplitude[:, :, None] * rotation[None]).astype(np.complex64)
    return a[None, :, None, None], paths.delay_s.astype(np.float32)[None, None]


# ---------------------------------------------------------------------------
# Path archive
# ---------------------------------------------------------------------------


def config_digest(network: NetworkConfig, world: WorldConfig, sim: SimulationConfig) -> str:
    """A digest of the three configs a run's paths depend on, so an archive
    names what it was traced from."""
    import hashlib

    content = json.dumps(
        [network.to_dict(), world.to_dict(), sim.to_dict()], sort_keys=True, default=_json_default
    )
    return hashlib.sha256(content.encode()).hexdigest()


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


@dataclass(eq=False)
class PathArchive:
    """Every link's paths at every snapshot of a run, and the configs it was
    traced from: what a run can be repeated from without the ray tracer."""

    network: NetworkConfig
    world: WorldConfig
    sim: SimulationConfig
    links: dict[str, list[LinkPaths]]
    """Per link, by ``"tx->rx"``, its paths at each snapshot in time order,
    each solved at the middle of its CPI."""


def save_path_archive(path, archive: PathArchive) -> None:
    """Write ``archive`` as one ``.npz``: the arrays of each link's snapshots,
    and a JSON header with the configs, the snapshot times and the ray labels."""
    arrays: dict[str, np.ndarray] = {}
    header: dict[str, Any] = {
        "schema": PATH_ARCHIVE_SCHEMA,
        "config_digest": config_digest(archive.network, archive.world, archive.sim),
        "network": archive.network.to_dict(),
        "world": archive.world.to_dict(),
        "simulation_config": archive.sim.to_dict(),
        "links": {},
    }
    for i, (link_id, snapshots) in enumerate(archive.links.items()):
        entries = []
        for k, snap in enumerate(snapshots):
            key = f"{i}_{k}"
            arrays[f"{key}_amplitude"] = snap.amplitude
            arrays[f"{key}_delay_s"] = snap.delay_s
            arrays[f"{key}_doppler_hz"] = snap.doppler_hz
            arrays[f"{key}_rays_range_m"] = snap.rays.range_m
            arrays[f"{key}_rays_velocity_mps"] = snap.rays.velocity_mps
            arrays[f"{key}_rays_amplitude"] = snap.rays.amplitude
            entries.append(
                {
                    "key": key,
                    "time_s": snap.time_s,
                    "labels": snap.rays.label,
                    "kinds": snap.rays.kind,
                    "targets": [asdict(t) for t in snap.targets],
                }
            )
        header["links"][link_id] = entries
    arrays["header"] = np.frombuffer(json.dumps(header, default=_json_default).encode(), dtype=np.uint8)
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)  # ty: ignore[invalid-argument-type]  # the stubs take a key for allow_pickle


def load_path_archive(path) -> PathArchive:
    """Read what :func:`save_path_archive` wrote, of this schema or the
    previous one, whose passband link amplitudes it converts to baseband."""
    with np.load(path) as data:
        header = json.loads(bytes(data["header"]).decode())
        schema = header.get("schema")
        if schema not in (PATH_ARCHIVE_SCHEMA, _PASSBAND_PATH_ARCHIVE_SCHEMA):
            raise ValueError(
                f"{path}: not a path archive this version reads "
                f"(schema {schema!r}, expected {PATH_ARCHIVE_SCHEMA!r})"
            )
        network = NetworkConfig.from_dict(header["network"])
        carriers_hz = {
            f"{link.tx}->{link.rx}": float(link.carrier_frequency_hz) for link in network.links
        }

        def amplitude(link_id: str, key: str) -> np.ndarray:
            stored = data[f"{key}_amplitude"]
            if schema == PATH_ARCHIVE_SCHEMA:
                return stored
            delay_s = data[f"{key}_delay_s"]
            return baseband_amplitude(stored, delay_s, carriers_hz[link_id]).astype(np.complex64)

        links: dict[str, list[LinkPaths]] = {}
        for link_id, entries in header["links"].items():
            links[link_id] = [
                LinkPaths(
                    time_s=float(entry["time_s"]),
                    amplitude=amplitude(link_id, entry["key"]),
                    delay_s=data[f"{entry['key']}_delay_s"],
                    doppler_hz=data[f"{entry['key']}_doppler_hz"],
                    rays=TargetRays(
                        range_m=data[f"{entry['key']}_rays_range_m"],
                        velocity_mps=data[f"{entry['key']}_rays_velocity_mps"],
                        amplitude=data[f"{entry['key']}_rays_amplitude"],
                        label=list(entry["labels"]),
                        kind=list(entry["kinds"]),
                    ),
                    targets=[_placed_target(t) for t in entry["targets"]],
                )
                for entry in entries
            ]
    return PathArchive(
        network=network,
        world=WorldConfig.from_dict(header["world"]),
        sim=SimulationConfig.from_dict(header["simulation_config"]),
        links=links,
    )


def _placed_target(record: Mapping[str, Any]) -> PlacedTarget:
    """A :class:`PlacedTarget` from the archive header's record of it."""
    sensing_index = record["sensing_index"]
    return PlacedTarget(
        name=str(record["name"]),
        model=str(record["model"]),
        position=np.asarray(record["position"], dtype=float),
        orientation=np.asarray(record["orientation"], dtype=float),
        velocity=np.asarray(record["velocity"], dtype=float),
        radius_scale=float(record["radius_scale"]),
        radius_m=float(record["radius_m"]),
        rcs_m2=float(record["rcs_m2"]),
        object_id=int(record["object_id"]),
        sensing_index=None if sensing_index is None else int(sensing_index),
    )


def link_ids(network: NetworkConfig) -> list[str]:
    """``"tx->rx"`` of each of the network's links, in its order."""
    return [f"{link.tx}->{link.rx}" for link in network.links]
