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

"""Format-independent types for a measured SRS capture.

* :class:`UeStream`: one UE's pilot configuration and the records it appears in.
* :class:`SrsMeasurements`: the receiver's per-record measurements on that pilot.
* :class:`SrsCapture`: the protocol a capture reader implements, for random
  access to a capture by UE.
* :func:`open_capture`: a capture opened with the reader its format needs.
* :func:`utc_from_tai`: a capture timestamp as UTC.
* :func:`describe`: what a capture holds, before anything is processed, and
  :func:`main`, the ``aerial-isac capture-info`` command that prints it.

What a capture holds is read only from what it records about its records, not
their IQ: when it starts and ends, and per UE the identities
:mod:`aerial_isac.pipeline.run_measured_detection` takes as ``--imsi``, the span and rate
of its records, how often they gap, and where its pilot sits. Times are given
both as UTC and as seconds from the capture's first record, the scale
``--time-s``, ``--start-s`` and ``--end-s`` use::

  aerial-isac capture-info capture1.trace capture2.trace
"""

import argparse
import datetime
import os
import pathlib
from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np

__all__ = [
    "TAI_MINUS_UTC_S",
    "SrsCapture",
    "SrsMeasurements",
    "UeStream",
    "open_capture",
    "utc_from_tai",
]

TAI_MINUS_UTC_S = 37
"""How far TAI runs ahead of UTC [s]: the leap seconds since 1972, 37 since
2017-01-01 and unchanged as of 2026. A capture's timestamps are TAI, the slot
headers' time, so read as UTC they would be this much late."""


def utc_from_tai(timestamp_ns: float) -> datetime.datetime:
    """The UTC time of a TAI timestamp in epoch nanoseconds, such as a record's
    :attr:`SrsCapture.timestamp_ns`. Valid from 2017-01-01, the last leap
    second."""
    return datetime.datetime.fromtimestamp(timestamp_ns * 1e-9 - TAI_MINUS_UTC_S, datetime.UTC)


@dataclass(frozen=True)
class SrsMeasurements:
    """What the receiver measured on one UE's pilot, per record.

    One value per record of :attr:`UeStream.record_index`, in that order, so
    any of these can be indexed with the same slice used to cut a CPI out of
    the slow-time buffer.

    Separate from :class:`UeStream` because the split is real: a ``UeStream``
    field describes where the pilot *is* and is constant for the run, while
    these change slot to slot and are the receiver's view of it.
    """

    toa_us: np.ndarray
    """Estimated time of arrival [us]. The timing-advance ramp the RU applies
    is visible here, and :func:`aerial_isac.sensing.corrections.apply_ta_correction` takes
    this array to undo it before the delay transform."""

    wideband_snr_db: np.ndarray
    """Per-record wideband SNR of the pilot [dB], as the RU reports it."""

    signal_energy: np.ndarray
    """Pilot energy in the RU's own units. Its ratio to :attr:`noise_energy` is
    :attr:`wideband_snr_db` up to the RU's own scaling, so prefer that unless
    the absolute levels matter."""

    noise_energy: np.ndarray
    """Noise energy in the RU's own units, measured on the same pilot. See
    :attr:`signal_energy` for how the pair relates to
    :attr:`wideband_snr_db`."""

    cs_corr_ratio_db: np.ndarray
    """Cyclic-shift correlation ratio [dB]: how cleanly this UE's cyclic shift
    separated from the others sharing its sequence. A low value means the
    despread is contaminated by a co-scheduled UE."""

    sc_corr: np.ndarray
    """Subcarrier-to-subcarrier correlation, complex, near ``1 + 0j`` for a
    flat channel.

    ``np.angle(sc_corr)`` is a delay estimate and ``np.abs(sc_corr)`` a
    coherence measure. Formats store it as two floats; a reader joins them,
    because the split is how a file holds it, not what it means."""

    def __len__(self) -> int:
        return int(self.toa_us.size)


@dataclass(frozen=True)
class UeStream:
    """One UE's pilot configuration and the records it transmitted in.

    A *stream* rather than a *UE*: it is the set of slots in a capture that
    carry this identity's SRS, which is what a slow-time buffer is built from.
    """

    imsi: str | None
    """Permanent subscriber identity; ``None`` when the capture was made
    without an IMSI map. Prefer it over :attr:`rnti` for
    tracking one physical device: RNTIs are reassigned when a UE re-attaches,
    so one RNTI can name two devices within a single run."""

    rnti: int
    """Radio identity of the stream's first record, which the UE map's ``rnti``
    column writes in hexadecimal."""

    record_index: np.ndarray
    """Records of the capture this UE appears in, ascending. Slow time is sampled
    at these records, which are periodic at ``t_srs`` slots apart while the UE
    is scheduled and gapped wherever it was not."""

    comb_size: int
    """Subcarrier comb factor. Tone spacing is ``SCS * comb_size``, which sets
    the delay aperture and hence range resolution and alias period."""

    comb_offset: int
    """Which comb branch this UE occupies. With a shared :attr:`sequence_id`
    this is, together with :attr:`symbol_index`, what separates co-scheduled
    UEs."""

    cyclic_shift: int
    """Cyclic shift of the Zadoff-Chu sequence. UEs sharing a
    :attr:`sequence_id` and :attr:`comb_offset` are separated by this alone,
    and :attr:`SrsMeasurements.cs_corr_ratio_db` reports how well it worked."""

    sequence_id: int
    """Identifies the base Zadoff-Chu sequence. Two UEs with
    different sequence ids are separable regardless of comb and shift."""

    config_idx: int
    """SRS configuration index ``C_SRS``, the row of the 3GPP SRS bandwidth
    configuration table that sets the sounded bandwidth."""

    symbol_index: int
    """Index into the IQ grid's symbol axis, **relative** to the cell's SRS
    start symbol: ``start_sym - srs_cell_start_sym``. The grid holds only the
    cell's SRS symbols, so the absolute :attr:`start_symbol` runs past it."""

    start_symbol: int
    """Absolute start symbol within the NR slot, kept for reporting."""

    t_srs: int = 1
    """SRS periodicity in slots. Slow time is sampled every ``t_srs`` slots
    while the UE is scheduled, so it sets the Doppler sampling rate and hence
    the unambiguous velocity span."""

    t_offset: int = 0
    """Slot offset within the ``t_srs`` period."""

    n_ant_ports: int = 1
    """SRS antenna ports the UE was configured with, in its first record."""

    max_ant_ports: int = 1
    """The most SRS antenna ports the UE was configured with in any record.

    Not a placement field -- the first port's pilot does not depend on it -- so
    a UE may change it within a capture, as one moving from one port to two a
    second into a run does. What a second port leaves in the first port's
    despread CSI depends on whether it was ever there, so a caller removing it
    reads this rather than :attr:`n_ant_ports`."""

    n_syms: int = 1
    """SRS symbols per transmission. This reader despreads one; more than one
    is not yet combined."""

    n_repetitions: int = 1
    """Repetitions of the SRS symbol, likewise not yet combined."""

    resource_type: int = 0
    """Aperiodic, semi-persistent or periodic, as the RU codes it. Periodic is
    what gives the regular slow-time sampling :attr:`t_srs` describes."""

    usage: int = 0
    """Beam management, codebook, non-codebook or antenna switching, as the RU
    codes it."""

    frequency_position: int = 0
    """``n_RRC`` of TS 38.211 section 6.4.1.4.3, which picks the sub-band when
    :attr:`bandwidth_idx` is non-zero. At ``B_SRS = 0`` there is one sub-band,
    so it does not move the pilot; kept for reporting."""

    frequency_shift: int = 0
    """``n_shift`` of TS 38.211 section 6.4.1.4.3: the SRS band starts
    ``12 * n_shift`` subcarriers above common resource block 0. Not resolved
    into :attr:`band_start_sc`, because nothing records where the grid's
    subcarrier 0 sits against that grid -- see :attr:`band_start_sc`."""

    frequency_hopping: int = 0
    """Frequency-hopping bandwidth ``b_hop`` of TS 38.211 section 6.4.1.4.3.
    The band hops only when ``b_hop < B_SRS``, so with :attr:`bandwidth_idx`
    at 0 -- the only value :meth:`SrsCapture.read_csi` accepts -- it cannot hop
    whatever this holds."""

    group_or_sequence_hopping: int = 0
    """0 for neither, 1 for group hopping, 2 for sequence hopping of the base
    Zadoff-Chu sequence. Non-zero means :attr:`sequence_id`
    alone does not determine the pilot, and :meth:`SrsCapture.read_csi` refuses
    it."""

    bandwidth_idx: int = 0
    """``B_SRS``, the row of the 3GPP SRS bandwidth configuration table that
    sets the sounded bandwidth. Non-zero sounds a sub-band of
    ``m_SRS,B_SRS`` PRBs, possibly hopping; :meth:`SrsCapture.read_csi` builds
    the full-band ``m_SRS,0`` pilot only and refuses it."""

    band_start_sc: int | None = None
    """First subcarrier of the SRS band, as an index into the grid's subcarrier
    axis. ``None`` unless set with :func:`dataclasses.replace`.

    Left unresolved because the mapping is unverified: ``12 * frequency_shift``
    is the offset from common resource block 0, and it is the grid index only
    if the grid's subcarrier 0 is that block. Every capture seen so far has
    :attr:`frequency_shift` 0, so nothing has confirmed it.
    :meth:`SrsCapture.read_csi` therefore reads ``None`` as 0 when
    :attr:`frequency_shift` is 0, and raises otherwise rather than despread the
    wrong subcarriers."""

    measurements: SrsMeasurements | None = None
    """What the receiver measured on this pilot, per record. ``None`` only when
    a :class:`UeStream` is built by hand rather than read from a capture."""

    @property
    def n_records(self) -> int:
        return int(self.record_index.size)

    def __repr__(self) -> str:
        who = self.imsi if self.imsi is not None else f"rnti={self.rnti}"
        return (
            f"UeStream({who}, records={self.n_records}, "
            f"sym={self.symbol_index}, comb={self.comb_offset}"
            f"/{self.comb_size})"
        )


class SrsCapture(Protocol):
    """A measured capture opened for random access by UE.

    The records are the capture's slots, numbered from 0 in time order; a UE's
    :attr:`UeStream.record_index` indexes them.
    """

    path: str
    """The file the capture was opened from."""

    timestamp_ns: np.ndarray
    """Capture time per record, TAI epoch nanoseconds, int64 ``[n_records]``;
    :func:`utc_from_tai` gives it as UTC."""

    def ues(self, require_constant_config: bool = True) -> list[UeStream]:
        """Every distinct UE in the capture, identified by IMSI where known.

        Raises if a UE's pilot placement changes mid-run, unless
        ``require_constant_config`` is ``False``.
        """
        ...

    def ue(self, identity: str | int) -> UeStream:
        """The one UE whose IMSI or RNTI matches ``identity``; ``KeyError`` if none."""
        ...

    def read_csi(
        self, ue: UeStream, *, start: int = 0, stop: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Despread records ``start:stop`` of ``ue``'s own records.

        Returns the comb CSI ``[n_rx_ant, n_slots, M_sc]``, complex64, and the
        record each slow-time sample came from, int64 ``[n_slots]``.
        """
        ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc) -> None: ...


def open_capture(path) -> SrsCapture:
    """Open a measured capture with the reader its file format needs.

    Everything after this call uses only what :class:`SrsCapture`
    lists, so this is the one place the format is chosen: a new format is a new
    reader and a branch here.

    Parameters
    ----------
    path : str or os.PathLike
        The capture. The format is told by the suffix: ``.trace`` is an E3
        replay trace, read with the UE map beside it.

    Raises
    ------
    ValueError
        If no reader handles the suffix.
    """
    # Imported here: the readers import this module for its types.
    from aerial_isac.pipeline.e3_trace import SrsTrace

    suffix = pathlib.Path(path).suffix
    if suffix == ".trace":
        return SrsTrace(path)
    raise ValueError(
        f"no reader for {suffix or 'suffix-less'!r} captures such as {str(path)!r}; "
        f"known: '.trace'"
    )


# ---------------------------------------------------------------------------
# What a capture holds: the capture-info command
# ---------------------------------------------------------------------------

GAP_FACTOR = 1.5
"""A step between a UE's records longer than this many median periods counts
as a gap: a scheduling gap or a dropped record, which no CPI may cross."""


def _utc(timestamp_ns: float) -> str:
    return utc_from_tai(timestamp_ns).isoformat(sep=" ", timespec="milliseconds")


def describe(path) -> None:
    """Print what the capture at ``path`` holds."""
    with open_capture(path) as cap:
        timestamps_ns = cap.timestamp_ns
        streams = cap.ues()
    duration_s = (timestamps_ns[-1] - timestamps_ns[0]) * 1e-9

    print(f"{path}  ({os.path.getsize(path) / 1e9:.1f} GB, {timestamps_ns.size} records)")
    print(f"  {_utc(timestamps_ns[0])} to {_utc(timestamps_ns[-1])} UTC, {duration_s:.1f} s")
    print(
        f"\n  {'imsi':>16}{'rnti':>8}{'records':>9}{'first [s]':>11}{'span [s]':>10}"
        f"{'rate [Hz]':>11}{'gaps':>6}{'sym':>5}{'comb':>6}{'SNR [dB]':>10}"
    )
    for stream in streams:
        ts = timestamps_ns[stream.record_index]
        steps = np.diff(ts) * 1e-9
        period_s = float(np.median(steps)) if steps.size else float("nan")
        n_gaps = int(np.count_nonzero(GAP_FACTOR * period_s < steps))
        assert stream.measurements is not None  # read from a capture, which always has them
        snr_db = stream.measurements.wideband_snr_db
        snr = f"{np.nanmedian(snr_db):.1f}" if np.any(~np.isnan(snr_db)) else "-"
        print(
            f"  {stream.imsi or '-':>16}{stream.rnti:>8}{stream.n_records:>9}"
            f"{(ts[0] - timestamps_ns[0]) * 1e-9:>11.2f}{(ts[-1] - ts[0]) * 1e-9:>10.1f}"
            f"{1.0 / period_s:>11.1f}{n_gaps:>6}{stream.symbol_index:>5}"
            f"{f'{stream.comb_offset}/{stream.comb_size}':>6}{snr:>10}"
        )
    print(
        "\n  first: the UE's first record, seconds from the capture's, the scale "
        "run_measured_detection's times take.\n"
        "  gaps: steps longer than "
        f"{GAP_FACTOR:g} periods. SNR: median wideband SNR over the records."
    )


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("captures", nargs="+", help="measured captures, as run_measured_detection takes them")
    args = p.parse_args()
    for i, path in enumerate(args.captures):
        if i:
            print()
        describe(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
