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

"""The hardware the ray tracer does not have.

Sionna RT hands back a channel that is perfect in exactly the way that matters
here: a path touching nothing that moves has a coefficient constant to the last
bit, so its slow-time signature is the all-ones vector. Every static path shares
that one vector, so an entire ray-traced city block is a *single* rank-1 term and
``svd_num_clutter=1`` deletes all of it. There is then no residue and a clutter
remover has nothing to remove.

Real hardware is not perfect and its clutter is not rank-1: the OTA capture in
``runs/ota1`` has an effective rank of twelve. This module adds the impairments
that account for the difference.

Which impairments raise rank, and which cannot
----------------------------------------------
The suppressor takes the SVD of the slot-by-tone matrix ``H[s, m]``, one per
antenna, so "rank" means the number of dimensions *that* matrix occupies. Sorting
the candidate impairments by that criterion is not a detail, it is the whole
design, and the answer is less obvious than it looks.

**A per-slot phase cannot change the singular values. At all, and not only for a
rank-1 scene.** A carrier frequency offset, oscillator phase noise, any per-slot
phase: each multiplies row ``s`` of ``H[s, m]`` by a unit scalar ``p[s]``, which
is ``diag(p) H``. A diagonal unitary is a unitary, and unitaries leave singular
values *exactly* where they were -- so the whole spectrum is invariant, not just
the count of non-zero terms. It holds for a rank-12 capture as surely as for a
rank-1 ray trace, and it holds whether the phase is shared across antennas or
drawn independently per antenna, since the SVD is taken one antenna at a time.
No amount of phase noise lifts a single decibel of clutter above the rank-1 term.

Two corollaries worth having in writing. First, the shipped inter-slot phase
compensation estimates one scalar per slot, so *it* cannot change the spectrum
either: the rank measured before and after that correction is identical, and a
badly estimated correction is no worse for rank than a good one. Second, the
window-median timing correction applies the same tone ramp to every slot, which
is ``H diag(q)`` -- unitary on the other side, and equally invariant. The entire
correction stage is spectrum-preserving.

This is worth stating bluntly because the intuition runs the other way -- more
noise ought to mean more rank -- and because the correction chain's own comments
describe drift as changing "the RD floor", which is easy to read as spreading
rank. It does not. It moves the clutter ridge off zero Doppler and smears it,
which is a real nuisance and is why ``sensing/corrections.py`` exists, but the
ridge keeps the dimensions it had. :func:`verify_phase_rank_neutrality` asserts
all of this.

**A per-slot timing error does raise the rank,** because a delay is a phase that
*depends on the tone*: ``exp(-2j*pi*df*tau_s*m)``. Two indices, not separable,
so a delay that wanders from slot to slot spans many dimensions.

And it is uncorrected. The shipped chain sets ``timing_advance.mode: window_median``, which
:func:`sensing.corrections.window_median_ta` implements by subtracting one
constant from the whole window; variation *within* the window passes straight
through to the suppressor. So the physical mechanism is present in every real
capture, survives the correction by design, and is absent from the ray tracer.

**But timing jitter alone cannot reproduce a real capture's spectrum,** and this
is what the per-path knobs below are for. Jitter is one scalar per slot, so the
perturbed matrix is a rank-1 base plus the Taylor orders of a single parameter,
and its singular values fall away geometrically: a sweep against ``runs/ota1``
produced 0, -10, -24, -40 dB where the capture reads 0, -18, -26, -34, -37, -39.
A staircase against a gentle slope. Turning the knob harder buys more steps of
staircase, never the slope, because the number of degrees of freedom is one no
matter how large the parameter is.

The capture's gentle decay is the signature of *many* independent contributions,
and its origin is not the hardware: windows of ``runs/ota1`` in which the video
labels show nothing moving still read an effective rank of twelve, marginally
higher than the windows containing tracked pedestrians. So the rank is the static
scene not being static -- foliage, traffic, and everything else a ray tracer
freezes -- and it has to enter as one degree of freedom per scatterer.

That is what ``clutter_doppler_spread_hz`` and ``clutter_decorr_hz`` do, and why
they are applied to the per-path coefficients *before* the paths are summed,
which is the only place the individual scatterers still exist.

How much: the prediction
------------------------
For a small enough phase that ``exp(j*x) ~ 1 + j*x``, projecting out the leading
component leaves the part of the perturbation that varies *both* across slots and
across tones. Writing ``theta_s = 2*pi*df*tau_s`` for the delay's phase slope,
that residue is ``(theta_s - mean_s) * (m - mean_m)``, so

    sigma_2 / sigma_1  ~  std(theta)  *  sqrt((M^2 - 1) / 12)

over ``M`` tones. A random walk of per-slot step ``sigma_tau`` accumulates
variance ``sigma_tau^2 * W`` across a window of ``W`` slots, and a Brownian
path's mean-square deviation about its own average is a sixth of its terminal
variance, so ``std(theta) = 2*pi*df*sigma_tau*sqrt(W/6)``.

Both factors matter and the tone count dominates: at 816 comb tones of 60 kHz
each, half a nanosecond of per-slot jitter is already -18 dB of rank spread,
which is what the OTA capture shows. :func:`jitter_for_rank_spread` inverts the
formula so the calibration sweep starts next to the answer instead of bisecting
blind, and :func:`verify_rank_spread` checks that the formula is not a lie.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

__all__ = ["ImpairConfig", "slot_phase", "slot_delay", "path_phase",
           "apply", "apply_paths", "per_path_phase_rad", "predict_rank_spread",
           "jitter_for_rank_spread", "verify_rank_spread",
           "verify_phase_rank_neutrality", "verify_path_dynamics"]


@dataclass(frozen=True)
class ImpairConfig:
    """Local-oscillator and sampling impairments of one radio.

    Attributes
    ----------
    clutter_doppler_spread_hz : float
        Standard deviation of a per-scatterer constant Doppler, in Hz. Each
        static path gets its own draw, so the static scene stops being one
        slow-time vector and becomes as many as there are paths. **A rank knob,**
        and the one that can reproduce a real capture's gentle spectrum rather
        than a staircase. Interpretable: a path's Doppler is roughly ``2v/lambda``,
        so 20 Hz at 3.6 GHz is a scatterer drifting about 0.8 m/s. Rank starts to
        grow once the spread clears one Doppler bin, ``1 / window_span_s``.
    clutter_decorr_hz : float
        Diffusion rate of an independent phase random walk per static path, in
        Hz, defined so that after one second the accumulated phase has standard
        deviation ``2*pi*clutter_decorr_hz`` radians. The other rank knob, and
        the stochastic counterpart of the one above: a constant Doppler per path
        is structure a model could in principle learn to null, whereas a walk
        decorrelates and leaves residue no algorithm can predict.
    mover_gain_db : float
        Gain applied to the mover paths only, so a simulated target can be put
        at the same peak-over-noise as a recorded one without touching the link
        budget that sets the clutter-to-noise. Zero leaves the ray tracer's own
        amplitudes alone.
    ta_jitter_ns : float
        Standard deviation of the per-slot timing random walk, in nanoseconds.
        A rank knob, but a low-order one: see the module docstring for why it
        cannot match a capture's spectrum shape on its own.
    phase_random_walk_deg : float
        Standard deviation of the per-slot carrier phase increment, in degrees.
        Realism, not rank: it cannot change the rank. What it does is smear
        the clutter ridge in Doppler and give the shipped phase compensation
        something to correct.
    cfo_hz : float
        Constant carrier frequency offset, which shifts the whole clutter ridge
        off zero Doppler. Also rank-preserving.
    cfo_drift_hz_per_s : float
        Linear drift of that offset, chirping the ridge. Rank-preserving too, for
        the same reason: it is still one phase per slot.
    per_lap_realization : bool
        Draw a fresh realization for each noise lap of the same solve. True by
        design -- laps exist to give one geometry independent nuisance, and a
        frozen impairment would put identical residue in every lap, which the
        network could average away for reasons that have nothing to do with the
        real problem.

        It governs the per-slot knobs only. The per-path knobs are drawn once per
        solve whatever this says, because they enter before the paths are summed
        and re-drawing them would mean re-rendering all three streams for every
        lap -- and because scatterer motion belongs to the scene, which is the
        thing a lap holds fixed while the noise changes.
    """

    clutter_doppler_spread_hz: float = 0.0
    clutter_decorr_hz: float = 0.0
    mover_gain_db: float = 0.0
    ta_jitter_ns: float = 0.0
    phase_random_walk_deg: float = 0.0
    cfo_hz: float = 0.0
    cfo_drift_hz_per_s: float = 0.0
    per_lap_realization: bool = True

    @property
    def enabled(self) -> bool:
        """Is anything applied after the paths are summed?"""
        return bool(self.ta_jitter_ns or self.phase_random_walk_deg
                    or self.cfo_hz or self.cfo_drift_hz_per_s)

    @property
    def per_path_enabled(self) -> bool:
        """Is anything applied to the path coefficients before they are summed?"""
        return bool(self.clutter_doppler_spread_hz or self.clutter_decorr_hz
                    or self.mover_gain_db)

    @property
    def any_enabled(self) -> bool:
        return bool(self.enabled or self.per_path_enabled)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict | None) -> ImpairConfig:
        if not raw:
            return cls()
        known = set(cls.__dataclass_fields__)
        bad = set(raw) - known - {"_comment"}
        if bad:
            raise KeyError(f"unknown impairment keys {sorted(bad)}; "
                           f"have {sorted(known)}")
        return cls(**{k: v for k, v in raw.items() if k in known})


# ── the realizations ─────────────────────────────────────────────────────────

def slot_phase(n_slots: int, cfg: ImpairConfig, slot_rate_hz: float,
               rng: np.random.Generator) -> np.ndarray:
    """Unit-modulus per-slot carrier phase ``[n_slots]``, complex128.

    One oscillator, so one scalar per slot: common-mode across antennas and
    across tones. Per-antenna would model an array whose elements each had their
    own LO, which this radio does not have, and it would destroy the
    inter-antenna phase the coherent combine downstream depends on.

    The walk starts at zero. A window's absolute phase is unobservable -- it
    multiplies every slot alike and lands entirely in the leading singular
    component -- so anchoring it costs nothing and makes runs comparable.
    """
    n = int(n_slots)
    t = np.arange(n, dtype=np.float64) / float(slot_rate_hz)
    phi = 2.0 * np.pi * (cfg.cfo_hz * t
                         + 0.5 * cfg.cfo_drift_hz_per_s * t * t)
    if cfg.phase_random_walk_deg:
        step = np.deg2rad(float(cfg.phase_random_walk_deg))
        phi = phi + np.cumsum(rng.normal(0.0, step, size=n))
    phi -= phi[0]
    return np.exp(1j * phi)


def path_phase(n_paths: int, n_steps: int, cfg: ImpairConfig, dt_s: float,
               rng: np.random.Generator) -> np.ndarray | None:
    """Unit-modulus per-path slow-time phase ``[P, T]``, or None when disabled.

    One independent process per scatterer, which is the whole point: summed over
    paths this turns a static scene from a single slow-time vector into as many
    as there are illuminated scatterers, and the singular spectrum inherits its
    shape from how the path powers are distributed rather than from the Taylor
    orders of one parameter.

    Two components, both optional and additive in phase:

    * a constant Doppler per path, ``2*pi*f_p*t`` with ``f_p`` drawn at
      ``clutter_doppler_spread_hz``. Stationary, and a bounded perturbation: a
      path's contribution stays on one Doppler line.
    * a random walk per path, diffusing at ``clutter_decorr_hz``. Unbounded, and
      it decorrelates -- the residue it leaves is not predictable from the
      window's own history.

    ``t`` runs on the CIR's own time grid, so ``dt_s`` is the OFDM symbol period
    rather than the slot period; the despread picks one symbol per slot out of it
    and the slow-time sampling follows from that rather than being assumed here.

    The walk is anchored at ``t = 0`` for the same reason :func:`slot_phase`
    anchors its own: a constant phase per path is indistinguishable from that
    path's coefficient having a different argument, which the ray tracer already
    chose arbitrarily.
    """
    if not (cfg.clutter_doppler_spread_hz or cfg.clutter_decorr_hz):
        return None
    p, n = int(n_paths), int(n_steps)
    phi = np.zeros((p, n), dtype=np.float64)
    t = np.arange(n, dtype=np.float64) * float(dt_s)

    if cfg.clutter_doppler_spread_hz:
        f = rng.normal(0.0, float(cfg.clutter_doppler_spread_hz), size=(p, 1))
        phi += 2.0 * np.pi * f * t[None, :]

    if cfg.clutter_decorr_hz:
        # Var[phi(t)] = (2 pi rate)^2 t, so a step of sqrt(dt) per sample.
        step = 2.0 * np.pi * float(cfg.clutter_decorr_hz) * np.sqrt(float(dt_s))
        walk = np.cumsum(rng.normal(0.0, step, size=(p, n)), axis=1)
        phi += walk - walk[:, :1]

    return np.exp(1j * phi)


def slot_delay(n_slots: int, cfg: ImpairConfig,
               rng: np.random.Generator) -> np.ndarray | None:
    """Per-slot timing error in seconds ``[n_slots]``, or None when disabled.

    A random walk rather than white jitter, because the sampling instant is
    tracked by a loop: its error is correlated from one slot to the next. The
    distinction is not cosmetic. White jitter would be independent per slot and
    the residue it produced would average away over a window, whereas a walk
    stays where it drifts to, which is what makes it survive.
    """
    if not cfg.ta_jitter_ns:
        return None
    step = float(cfg.ta_jitter_ns) * 1e-9
    tau = np.cumsum(rng.normal(0.0, step, size=int(n_slots)))
    return tau - tau[0]


def apply(csi_sam: np.ndarray, phase: np.ndarray | None,
          delay: np.ndarray | None = None,
          freq_bin_hz: float | None = None) -> np.ndarray:
    """Impair one stream: ``[S, A, M]`` complex in, same shape out.

    ``phase`` multiplies every antenna and tone of a slot alike. ``delay`` adds
    the tone ramp ``exp(-2j*pi*k*df*tau_s)``, signed so that
    :func:`sensing.torch_ops.apply_ta_correction_torch` -- which applies
    ``exp(+j 2pi k df ta)`` -- undoes it when handed the same numbers, which is
    what makes it meaningful to report the injected delay as the run's measured
    ``slot_toa_us`` and let the shipped chain do what it can with it.

    Both factors are unit modulus, and that is what licenses applying this
    *after* noise has been added rather than re-rendering the solve: circularly
    symmetric complex Gaussian noise is invariant in distribution under a
    deterministic phase rotation, so impair-then-noise and noise-then-impair have
    the same law. Exact, not an approximation.
    """
    x = np.asarray(csi_sam)
    if x.ndim != 3:
        raise ValueError(f"expected [S, A, M], got {x.shape}")
    n_slots = x.shape[0]
    out = x.astype(np.complex128, copy=True)

    if phase is not None:
        ph = np.asarray(phase, np.complex128).reshape(-1)
        if ph.size != n_slots:
            raise ValueError(f"phase has {ph.size} slots, stream has {n_slots}")
        out *= ph[:, None, None]

    if delay is not None:
        if freq_bin_hz is None:
            raise ValueError("a delay needs freq_bin_hz to become a tone ramp")
        tau = np.asarray(delay, np.float64).reshape(-1)
        if tau.size != n_slots:
            raise ValueError(f"delay has {tau.size} slots, stream has {n_slots}")
        k = np.arange(x.shape[-1], dtype=np.float64)
        out *= np.exp(-2j * np.pi * float(freq_bin_hz)
                      * tau[:, None] * k)[:, None, :]
    return out.astype(np.complex64)


def apply_paths(a, cfg: ImpairConfig, *, mover_mask=None, dt_s: float,
                rng: np.random.Generator, inplace: bool = False):
    """Impair path coefficients: ``[..., P, T]`` in, same shape, dtype and device.

    The per-path counterpart of :func:`apply`, and it has to run *before* the
    paths are summed, which is the only reason it takes Sionna's array layout
    rather than the ``[S, A, M]`` the rest of this module speaks.

    ``mover_mask`` is a per-path boolean marking the paths that touch something
    already moving. The scatterer dynamics go to the static paths only -- a
    pedestrian does not need help drifting -- and ``mover_gain_db`` goes to the
    movers only. Pass the mask computed on the *unimpaired* coefficients: a
    static path given a Doppler looks exactly like a mover path to any
    Doppler-based classifier, so classifying afterwards would
    quietly move the scene into the movers-only stream and destroy the very
    reference the training target is made of.

    ``inplace=True`` multiplies into ``a`` itself instead of making a copy; for a
    CPI with many paths ``a`` is gigabytes and the copy is what runs a GPU out of
    memory. Only for callers that do not use the unimpaired ``a`` afterwards.

    Applying this to one array and deriving all three streams from it by masking
    is what keeps ``full = clean + clutter`` exact, which the post-sum path can
    only approximate by applying the same factor three times.
    """
    import torch  # local: this module is otherwise numpy-only

    a = torch.as_tensor(a)
    n_paths, n_steps = int(a.shape[-2]), int(a.shape[-1])
    if mover_mask is None:
        mover = torch.zeros(n_paths, dtype=torch.bool, device=a.device)
    else:
        mover = torch.as_tensor(mover_mask).to(a.device).reshape(-1).bool()
        if mover.numel() != n_paths:
            raise ValueError(f"mask has {mover.numel()} paths, "
                             f"coefficients have {n_paths}")
    static = ~mover

    out = a
    n_static = int(static.sum())
    pp = path_phase(n_static, n_steps, cfg, dt_s, rng) if n_static else None
    if pp is not None:
        factor = torch.ones((n_paths, n_steps), dtype=a.dtype, device=a.device)
        factor[static] = torch.as_tensor(pp).to(dtype=a.dtype, device=a.device)
        out = out.mul_(factor) if inplace else out * factor
    if cfg.mover_gain_db and int(mover.sum()):
        g = torch.ones((n_paths, 1), dtype=a.dtype, device=a.device)
        g[mover] = 10.0 ** (float(cfg.mover_gain_db) / 20.0)
        out = out.mul_(g) if inplace else out * g
    return out


def per_path_phase_rad(cfg: ImpairConfig, window_span_s: float) -> dict:
    """How far each knob turns a scatterer's phase across one window, in radians.

    The knobs are in hertz and the two hertz do not mean the same thing, which is
    exactly the trap this exists to close. ``clutter_doppler_spread_hz`` is a
    frequency, so its phase excursion is ``2*pi*f*T`` and grows *linearly* in the
    window; ``clutter_decorr_hz`` is a diffusion rate, so its excursion is
    ``2*pi*rate*sqrt(T)`` and grows as the square root. Comparing either number
    to a Doppler bin is right for one and badly wrong for the other -- 0.55 Hz of
    diffusion looks like a twentieth of a bin and in fact turns a scatterer
    through a radian.

    Radians is the common currency because it is what the rank responds to. Below
    a quarter of a radian a window cannot tell the scatterers apart and their sum
    stays rank-1; around one radian the measured effective rank is ten.
    """
    t = float(window_span_s)
    return {
        "spread_rad": float(2.0 * np.pi * cfg.clutter_doppler_spread_hz * t),
        "walk_rad": float(2.0 * np.pi * cfg.clutter_decorr_hz * np.sqrt(t)),
    }


# ── the prediction, and its inverse ──────────────────────────────────────────

def _tone_rms(n_tones: int) -> float:
    """Rms of the tone index about its own mean, ``sqrt((M^2 - 1) / 12)``."""
    m = float(int(n_tones))
    return float(np.sqrt(max(m * m - 1.0, 0.0) / 12.0))


def predict_rank_spread(cfg: ImpairConfig, window_size: int, n_tones: int,
                        freq_bin_hz: float) -> float:
    """Expected ``sigma_2 / sigma_1`` in dB, from the timing jitter alone.

    The small-angle formula from the module docstring. The phase knobs are
    absent on purpose and their absence is the model's main claim: a common-mode
    phase is an outer-product factor and cannot appear in a rank prediction.
    """
    if cfg.ta_jitter_ns <= 0.0:
        return float("-inf")
    sigma_tau = float(cfg.ta_jitter_ns) * 1e-9
    std_theta = (2.0 * np.pi * float(freq_bin_hz) * sigma_tau
                 * np.sqrt(int(window_size) / 6.0))
    return float(20.0 * np.log10(std_theta * _tone_rms(n_tones)))


def jitter_for_rank_spread(target_db: float, window_size: int, n_tones: int,
                           freq_bin_hz: float) -> float:
    """The ``ta_jitter_ns`` predicted to reach ``target_db``.

    :func:`predict_rank_spread` inverted, which is the direction the calibration
    sweep wants: it knows the OTA capture's spread and needs the knob that gets
    there.
    """
    want = 10.0 ** (float(target_db) / 20.0) / _tone_rms(n_tones)
    sigma_tau = want / (2.0 * np.pi * float(freq_bin_hz)
                        * np.sqrt(int(window_size) / 6.0))
    return float(sigma_tau * 1e9)


# ── self-check ───────────────────────────────────────────────────────────────

def verify_phase_rank_neutrality(*, window_size: int = 40, n_tones: int = 256,
                                 n_ant: int = 4, freq_bin_hz: float = 60e3,
                                 rank: int = 12, trials: int = 8,
                                 tol: float = 1e-9, verbose: bool = True
                                 ) -> dict:
    """Assert no per-slot phase moves a singular value, on high-rank input.

    :func:`verify_rank_spread` makes the weaker claim on a rank-1 scene, where
    "still rank-1" could be read as an artefact of starting there. The claim the
    calibration rests on is the general one, so the input here is deliberately
    rank-``rank`` -- the OTA capture's rank, not the ray tracer's -- and the
    assertion is on the whole spectrum rather than on a count.

    Four checks:

    ``common_mode_phase``
        A per-slot phase shared by every antenna and tone leaves every singular
        value where it was. Why no phase model, however elaborate, can supply
        residual clutter for a suppressor to learn on.

    ``per_antenna_phase``
        The same when each antenna gets its own independent phase. Worth its own
        check because per-antenna structure is the obvious next thing to reach
        for once common-mode is ruled out, and it is equally powerless: the SVD
        is taken per antenna, so a phase constant across one antenna's slots is
        still a diagonal unitary on that antenna's matrix.

    ``window_median_ta``
        One tone ramp applied to every slot -- what ``timing_advance.mode: window_median``
        does -- is also invariant. Together with the check above this says the
        shipped correction stage cannot change the rank it hands the suppressor.

    ``per_slot_delay_moves_it``
        A delay that differs from slot to slot *does* move the spectrum. Present
        so that a bug making the comparison insensitive fails the suite instead
        of passing three checks for free.
    """
    rng = np.random.default_rng(0)
    w, m, r = int(window_size), int(n_tones), int(rank)

    def spectrum(h: np.ndarray) -> np.ndarray:
        """Singular values per antenna, ``[A, min(W, M)]``, on ``[S, A, M]``."""
        return np.linalg.svd(np.transpose(h, (1, 0, 2)), compute_uv=False)

    def rel_shift(a: np.ndarray, b: np.ndarray) -> float:
        """Largest singular-value move, as a fraction of that antenna's sigma_1."""
        return float(np.max(np.abs(a - b) / np.maximum(a[:, :1], 1e-300)))

    # Rank-r input: r independent slow-time profiles, not one repeated slot.
    mix = (rng.normal(size=(w, r)) + 1j * rng.normal(size=(w, r)))
    resp = (rng.normal(size=(r, n_ant, m)) + 1j * rng.normal(size=(r, n_ant, m)))
    base = np.einsum("wr,ram->wam", mix, resp).astype(np.complex128)
    s0 = spectrum(base)
    eff = int((s0[0] > s0[0, 0] * 1e-6).sum())

    common, per_ant, ta, delay = [], [], [], []
    for i in range(int(trials)):
        g = np.random.default_rng(2000 + i)
        ph = np.exp(1j * g.uniform(-np.pi, np.pi, w))
        common.append(rel_shift(s0, spectrum(base * ph[:, None, None])))

        ph_a = np.exp(1j * g.uniform(-np.pi, np.pi, (w, n_ant)))
        per_ant.append(rel_shift(s0, spectrum(base * ph_a[:, :, None])))

        # One delay for the whole window, the correction's own granularity.
        k = np.arange(m, dtype=np.float64)
        one = float(g.normal(0.0, 20e-9))
        ramp = np.exp(-2j * np.pi * float(freq_bin_hz) * one * k)
        ta.append(rel_shift(s0, spectrum(base * ramp[None, None, :])))

        tau = np.cumsum(g.normal(0.0, 2e-9, size=w))
        walk = np.exp(-2j * np.pi * float(freq_bin_hz) * tau[:, None] * k)
        delay.append(rel_shift(s0, spectrum(base * walk[:, None, :])))

    got = {"common_mode_phase": float(np.max(common)),
           "per_antenna_phase": float(np.max(per_ant)),
           "window_median_ta": float(np.max(ta)),
           "per_slot_delay": float(np.max(delay))}
    out = {"effective_rank_in": eff, "shift": got, "tol": float(tol),
           "checks": {
               "common_mode_phase": bool(got["common_mode_phase"] <= tol),
               "per_antenna_phase": bool(got["per_antenna_phase"] <= tol),
               "window_median_ta": bool(got["window_median_ta"] <= tol),
               "per_slot_delay_moves_it": bool(got["per_slot_delay"] > 1e-3),
           }}
    out["ok"] = all(out["checks"].values())
    if verbose:
        print(f"phase rank-neutrality: rank-{eff} input, W={w} slots, "
              f"M={m} tones, {n_ant} antennas")
        print("  largest singular-value move, as a fraction of sigma_1:")
        for name, v in got.items():
            verdict = "invariant" if v <= tol else "moves the spectrum"
            print(f"    {name:22s} {v:10.2e}   {verdict}")
        print(f"  {'OK' if out['ok'] else 'FAILED'}  {out['checks']}")
    return out


def verify_path_dynamics(*, n_paths: int = 64, window_size: int = 40,
                         n_tones: int = 128, n_ant: int = 4,
                         freq_bin_hz: float = 60e3, slot_rate_hz: float = 400.0,
                         spread_hz: float = 25.0, jitter_ns: float = 2.0,
                         max_drop_db: float = 10.0, min_rank: int = 6,
                         verbose: bool = True) -> dict:
    """Assert per-path dynamics give a gentle spectrum where jitter gives a stair.

    Runs a miniature of the real pipeline -- ``P`` paths at their own delays, each
    with its own slow-time phase, summed into ``H[s, a, m]`` -- because the claim
    being checked is about what survives the *sum*, and a check on the per-path
    array before summation could not see it.

    Four checks:

    ``rank1_before``
        The unimpaired sum of static paths is rank-1, however many paths went
        into it. The premise of the whole module: path count is not rank.

    ``rank_rises``
        Per-path dynamics take the effective rank to at least ``min_rank``.

    ``decay_is_gentle``
        The mean fall per singular value over the leading indices stays under
        ``max_drop_db``, and is smaller than timing jitter's. This is the
        property that matters and the reason these knobs exist: matching a
        capture needs the *shape* of the decay, and one scalar per slot can only
        produce steps of about 25 dB whatever its size.

    ``mover_gain_isolated``
        ``mover_gain_db`` moves the mover paths and leaves the static ones alone.

    ``power_ratio`` is reported and deliberately *not* checked. Unlike
    :func:`apply`, this is not a unitary on the summed matrix: giving each path an
    independent phase changes how the paths interfere, so the total moves. That is
    physics, not a defect -- but it does mean the clutter-to-noise ratio shifts
    when these knobs are turned, so ``ebno_db`` has to be set jointly with the
    spread rather than after it.
    """
    rng = np.random.default_rng(0)
    p, w, m = int(n_paths), int(window_size), int(n_tones)
    dt = 1.0 / float(slot_rate_hz)
    k = np.arange(m, dtype=np.float64)

    # An exponential power profile, the usual shape of a real one, so the
    # spectrum's decay is inherited from something defensible rather than from
    # paths of equal strength.
    gain = np.exp(-rng.exponential(1.0, size=p))
    tau = rng.uniform(0.0, 3e-7, size=p)
    arg = rng.uniform(-np.pi, np.pi, size=(p, n_ant))
    # [P, A, M]: each path's frequency response, per antenna.
    resp = (gain[:, None, None] * np.exp(1j * arg)[:, :, None]
            * np.exp(-2j * np.pi * freq_bin_hz * tau[:, None, None] * k))

    def summed(pp: np.ndarray | None) -> np.ndarray:
        """Sum paths into ``[S, A, M]``, with optional per-path slow-time phase."""
        if pp is None:
            return np.broadcast_to(resp.sum(axis=0)[None], (w, n_ant, m)).copy()
        return np.einsum("pt,pam->tam", pp, resp)

    def spec_db(h: np.ndarray) -> np.ndarray:
        s = np.linalg.svd(np.transpose(h, (1, 0, 2)), compute_uv=False)
        s = s / np.maximum(s[:, :1], 1e-300)
        return 20.0 * np.log10(np.maximum(np.median(s, axis=0), 1e-300))

    base = summed(None)
    before = spec_db(base)

    cfg_pp = ImpairConfig(clutter_doppler_spread_hz=spread_hz)
    pp = path_phase(p, w, cfg_pp, dt, np.random.default_rng(1))
    after = spec_db(summed(pp))

    # Same base, perturbed by one scalar per slot instead, for the contrast.
    cfg_j = ImpairConfig(ta_jitter_ns=jitter_ns)
    tau_s = slot_delay(w, cfg_j, np.random.default_rng(1))
    jit = spec_db(apply(base, None, tau_s, freq_bin_hz))

    def drop(db: np.ndarray, n: int = 5) -> float:
        """Mean fall per index over the leading ``n`` singular values."""
        d = db[:n + 1]
        return float(-np.mean(np.diff(d)))

    def eff(db: np.ndarray) -> int:
        plateau = float(np.median(db[db.size // 2:]))
        return int((db > plateau + 3.0).sum())

    g_cfg = ImpairConfig(mover_gain_db=6.0)
    a_paths = np.stack([resp[:, 0, :]] * 2, axis=0)      # [2, P, M] as [..., P, T]
    mask = np.zeros(p, bool)
    mask[:4] = True
    scaled = np.asarray(apply_paths(a_paths, g_cfg, mover_mask=mask,
                                    dt_s=dt, rng=np.random.default_rng(0)))
    ratio = np.abs(scaled) / np.maximum(np.abs(a_paths), 1e-30)
    mover_ok = (np.allclose(ratio[:, mask], 10 ** (6.0 / 20.0), rtol=1e-5)
                and np.allclose(ratio[:, ~mask], 1.0, rtol=1e-5))

    out = {
        "spectrum_before_db": [float(v) for v in before[:8]],
        "spectrum_per_path_db": [float(v) for v in after[:8]],
        "spectrum_jitter_db": [float(v) for v in jit[:8]],
        "drop_per_index_per_path_db": drop(after),
        "drop_per_index_jitter_db": drop(jit),
        "effective_rank_per_path": eff(after),
        "power_ratio": float((np.abs(summed(pp)) ** 2).sum()
                             / (np.abs(base) ** 2).sum()),
        "checks": {
            "rank1_before": bool(before[1] < -100.0),
            "rank_rises": bool(eff(after) >= int(min_rank)),
            "decay_is_gentle": bool(drop(after) <= max_drop_db
                                    and drop(after) < drop(jit)),
            "mover_gain_isolated": bool(mover_ok),
        },
    }
    out["ok"] = all(out["checks"].values())
    if verbose:
        print(f"path dynamics: {p} paths, W={w} slots at "
              f"{slot_rate_hz:.0f} Hz, M={m} tones, {n_ant} antennas")
        print(f"  Doppler bin {1.0 / (w * dt):.1f} Hz, "
              f"spread {spread_hz:.1f} Hz")
        for lbl, v in (("static (ray tracer)", before),
                       (f"per-path spread {spread_hz:.0f} Hz", after),
                       (f"per-slot jitter {jitter_ns:.1f} ns", jit)):
            print(f"    {lbl:28s}", " ".join(f"{x:7.1f}" for x in v[:8]))
        print(f"  mean fall per index: per-path "
              f"{out['drop_per_index_per_path_db']:.1f} dB, jitter "
              f"{out['drop_per_index_jitter_db']:.1f} dB")
        print(f"  effective rank {out['effective_rank_per_path']}, "
              f"power ratio {out['power_ratio']:.4f}")
        print(f"  {'OK' if out['ok'] else 'FAILED'}  {out['checks']}")
    return out


def verify_rank_spread(*, window_size: int = 40, n_tones: int = 816,
                       n_ant: int = 4, freq_bin_hz: float = 60e3,
                       jitter_ns: float = 0.5, walk_deg: float = 2.0,
                       cfo_hz: float = 5.0, slot_rate_hz: float = 400.0,
                       trials: int = 16, tol_db: float = 2.0,
                       verbose: bool = True) -> dict:
    """Assert the model does what the docstring claims, on synthetic rank-1 input.

    Five checks, in the style of
    :func:`aerial_isac.pipeline.neural_mti.rdchain.assert_fft_order_equivalence`:

    ``rank1_before``
        The synthetic static scene really is rank-1 before impairment. Without
        it the rest could pass on input that was never the thing being modelled.

    ``power``
        Total power is unchanged, both factors being unit modulus. This is the
        check that licenses applying the impairment after noise rather than
        re-rendering the solve.

    ``phase_is_rank1``
        A phase random walk, however large, leaves the matrix rank-1. The
        module's central and least intuitive claim, and the one whose failure
        would send a calibration sweep after a knob that does nothing.

    ``cfo_is_rank1``
        The same for a constant frequency offset.

    ``jitter_predicted``
        Timing jitter raises ``sigma_2/sigma_1`` from nothing to within
        ``tol_db`` of :func:`predict_rank_spread`. A formula nobody checks is a
        comment.
    """
    rng = np.random.default_rng(0)
    w, m = int(window_size), int(n_tones)

    def ratios(h: np.ndarray) -> np.ndarray:
        """``sigma_2/sigma_1`` per antenna, linear, on ``[S, A, M]``."""
        s = np.linalg.svd(np.transpose(h, (1, 0, 2)), compute_uv=False)
        return np.maximum(s[:, 1], 1e-300) / np.maximum(s[:, 0], 1e-300)

    def db(x) -> float:
        return float(20.0 * np.log10(max(float(x), 1e-300)))

    # A static scene: one frequency response per antenna, identical in every
    # slot. What a ray tracer produces, and exactly rank-1.
    resp = rng.normal(size=(n_ant, m)) + 1j * rng.normal(size=(n_ant, m))
    base = np.broadcast_to(resp[None], (w, n_ant, m)).astype(np.complex64)

    before = db(np.median(ratios(base)))
    jit, phw, cfo, powers = [], [], [], []
    for i in range(int(trials)):
        r = np.random.default_rng(1000 + i)
        cj = ImpairConfig(ta_jitter_ns=jitter_ns)
        h = apply(base, None, slot_delay(w, cj, r), freq_bin_hz)
        jit.append(ratios(h))
        powers.append(float((np.abs(h) ** 2).sum() / (np.abs(base) ** 2).sum()))

        cp = ImpairConfig(phase_random_walk_deg=walk_deg)
        phw.append(ratios(apply(base, slot_phase(w, cp, slot_rate_hz, r))))
        cc = ImpairConfig(cfo_hz=cfo_hz)
        cfo.append(ratios(apply(base, slot_phase(w, cc, slot_rate_hz, r))))

    jit = np.concatenate(jit)
    # The rms, not the median, is what the formula predicts: it is the ensemble
    # mean of a quadratic form in a Brownian path, and a single window's
    # realization of that is skewed well below its own mean. The median is
    # reported beside it because it is what a single run will actually read,
    # and the gap between the two -- a couple of decibels -- is the reason to
    # fit the spread on a median over many windows rather than on one.
    rms = db(np.sqrt((jit ** 2).mean()))
    med = db(np.median(jit))
    want = predict_rank_spread(ImpairConfig(ta_jitter_ns=jitter_ns),
                               w, m, freq_bin_hz)
    out = {
        "rank1_before_db": before,
        "jitter_spread_rms_db": rms,
        "jitter_spread_median_db": med,
        "predicted_db": want,
        "phase_walk_spread_db": db(np.median(np.concatenate(phw))),
        "cfo_spread_db": db(np.median(np.concatenate(cfo))),
        "power_ratio": float(np.median(powers)),
        "checks": {
            "rank1_before": bool(before < -100.0),
            "power": bool(abs(float(np.median(powers)) - 1.0) < 1e-6),
            "phase_is_rank1": bool(db(np.median(np.concatenate(phw))) < -100.0),
            "cfo_is_rank1": bool(db(np.median(np.concatenate(cfo))) < -100.0),
            "jitter_predicted": bool(abs(rms - want) <= tol_db),
        },
    }
    out["ok"] = all(out["checks"].values())
    if verbose:
        print(f"impair self-check: W={w} slots, M={m} tones of "
              f"{freq_bin_hz / 1e3:.0f} kHz, {n_ant} antennas")
        print("  sigma2/sigma1 of the static scene, by impairment:")
        print(f"    none (ray tracer)         {before:8.1f} dB   rank-1")
        print(f"    phase walk {walk_deg:4.1f} deg/slot  "
              f"{out['phase_walk_spread_db']:8.1f} dB   still rank-1")
        print(f"    CFO {cfo_hz:4.1f} Hz              "
              f"{out['cfo_spread_db']:8.1f} dB   still rank-1")
        print(f"    TA jitter {jitter_ns:5.2f} ns/slot  {rms:8.1f} dB   "
              f"predicted {want:.1f} dB  (median window {med:.1f})")
        print(f"  power ratio {out['power_ratio']:.9f}")
        print(f"  {'OK' if out['ok'] else 'FAILED'}  {out['checks']}")
    return out
