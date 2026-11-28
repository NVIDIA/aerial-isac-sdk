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
"""Plan the runs :mod:`aerial_isac.pipeline.neural_mti.export_training_data` traces and exports.

Two scenes (``--scene``), each written as ``runs.json`` plus per-run configs:

* ``neural-mti-training``: the San Francisco eight-site scene NeuralMTI v0.1.0 was
  trained in (``examples/simulation/neural-mti-training``: sites, targets and runs, and in
  ``scene/`` Sionna RT's ``san_francisco`` on flat ground, its ``scene.xml`` built on first
  use by :func:`~aerial_isac.pipeline.rt.flat_scene.sf_8site_xml`), one site per run:
  ``<tag>/network.json`` (the site's UE -> O-RU link, 40-slot CPIs), ``<tag>/world.json``
  (the scene and the run's targets on their trajectories) and ``<tag>/sim.json`` (dense ray tracing
  with diffuse reflection). What scatters is chosen here (``--target-model``):
  ``sphere`` (v0.1.0's metallic sphere, a run's gain applied as a radius scale),
  ``tr38901`` (``cone`` runs as ``tr38901.uav-small-size``, ``ped`` runs as
  ``tr38901.human.model-2``) or any ``tr38901.*`` name. ``--runs`` (default:
  ``runs.json``, v0.1.0's training set) says which targets form each run::

    python -m aerial_isac.pipeline.neural_mti.plan_runs --scene neural-mti-training --out <ds>/plan \
        --target-model sphere

* ``parking-lot`` (default): random TR 38.901 targets in the small parking-lot scene
  (4 UEs -> 1 BS), one ``WorldConfig`` per run (the parking lot's obstacles plus 1-2
  ``tr38901.*`` targets on a ``SplineTrajectory``)::

    python -m aerial_isac.pipeline.neural_mti.plan_runs --out <ds>/plan --runs-per-type 8 --seed 0

The rest of this docstring is about the parking-lot scene.

Every target is moved by a small kinematic follower (bounded turn rate and
acceleration) through random waypoints, sampled every 0.25 s with its velocity
and yaw given explicitly, so the Hermite spline dev-isac interpolates with
agrees with the motion and a TR 38.901 target faces where it goes.

Per type (run tags ``r{NNN}_{type}_{n}t``):

* ``human`` (``tr38901.human.model-2``, z 0.875 m): 0.3-2 m/s inside the
  surveillance region, stops of 1-3 s and turns; 30 % of runs walk a leg along
  or across a UE-BS line (near-zero bistatic range rate on that link), 15 %
  include a slow dwell at 0.2-0.5 m/s.
* ``uavS`` / ``uavL`` (``tr38901.uav-small-size`` / ``-large-size``): 1-10 m/s
  at 3-20 m, hovers, straight passes over (and beyond) the region, some legs
  above a UE-BS line.
* ``veh`` (``tr38901.vehicle-single-sp``, z 0.8 m): 2-10 m/s passes through
  or along the area, entering and leaving it, kept clear of the parked cars.

A target is redrawn when it *follows* one of the evaluation trajectories (the
parking lot's walk, two-people and UAV worlds) for more than 2 s: moving within
1 m of it and along it (heading within 30 deg of its tangent, either way). The
literal "within 1 m for 2 s" is unsatisfiable here -- those paths are
east-west lanes covering most of the region, and crossing one takes 2 s -- see
:func:`test_path_overlap_s`.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aerial_isac.pipeline.rt.flat_scene import read_ply, sf_8site_xml, shape_meshes

EXAMPLES_SIMULATION = Path(__file__).resolve().parents[4] / "examples" / "simulation"
PARKING_LOT_CONFIG = EXAMPLES_SIMULATION / "parking-lot"
"""The parking-lot scenario's configs (network, worlds, tracking regions, neural-mti-sim)."""
TRAINING_CONFIG = EXAMPLES_SIMULATION / "neural-mti-training"
"""``sites.json`` (scene, sites, radios, signal, ray tracing), ``targets.json`` (each
target's waypoints and speeds) and ``runs.json`` (which targets, at which gains,
form each run of NeuralMTI v0.1.0's training set)."""
NETWORK_JSON = "network.json"
SCENE_WORLD_JSON = "walk-world.json"      # obstacles of the parking-lot scene
REGION_JSON = "tracking.json"
TEST_WORLDS = ("walk-world.json", "two-people-world.json", "uav-world.json")

TYPES = {
    "human": "tr38901.human.model-2",
    "uavS": "tr38901.uav-small-size",
    "uavL": "tr38901.uav-large-size",
    "veh": "tr38901.vehicle-single-sp",
}
SAMPLE_DT_S = 0.25
SIM_DT_S = 0.025
DURATION_S = 20.0
TX_POWER_DBM = (13.0, 23.0)
NEAR_DC_MPS = 0.25


# ── the scene ────────────────────────────────────────────────────────────────

@dataclass
class Site:
    region: np.ndarray            # (4, 2) surveillance polygon (axis-aligned box here)
    ues: dict                     # name -> (3,)
    bs: np.ndarray                # (3,)
    cars: list                    # [(x, y)] parked-car centres
    obstacles: list               # dev-isac obstacle records, verbatim
    test_paths: list              # [(name, (n, 3) densely sampled positions)]

    @property
    def box(self) -> tuple[float, float, float, float]:
        x, y = self.region[:, 0], self.region[:, 1]
        return float(x.min()), float(x.max()), float(y.min()), float(y.max())

    def links(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        return [(n, p, self.bs) for n, p in self.ues.items()]


def _sample_test_path(traj: dict, dt: float = 0.05) -> np.ndarray:
    from scipy.interpolate import CubicHermiteSpline

    t = np.asarray(traj["time_s"], float)
    p = np.asarray(traj["position"], float)
    if t.size == 1:
        return p
    v = (np.asarray(traj["velocity"], float) if "velocity" in traj
         else np.gradient(p, t, axis=0))
    tt = np.arange(t[0], t[-1] + 1e-9, dt)
    return CubicHermiteSpline(t, p, v, axis=0)(tt)


def load_site(config_dir: str | Path = PARKING_LOT_CONFIG) -> Site:
    c = Path(config_dir)
    net = json.loads((c / NETWORK_JSON).read_text())
    nodes = {n["name"]: np.asarray(n["pose"]["position"], float) for n in net["nodes"]}
    rx = {lk["rx"] for lk in net["links"]}
    (bs_name,) = rx
    ues = {lk["tx"]: nodes[lk["tx"]] for lk in net["links"]}
    world = json.loads((c / SCENE_WORLD_JSON).read_text())
    cars = [tuple(o["pose"]["position"][:2]) for o in world["obstacles"]
            if o["name"].startswith("car")]
    region = np.asarray(json.loads((c / REGION_JSON).read_text())["surveillance_region_xy_m"], float)
    tests = []
    for f in TEST_WORLDS:
        for t in json.loads((c / f).read_text())["targets"]:
            tests.append((f"{f}:{t['name']}", _sample_test_path(t["trajectory"])))
    return Site(region=region, ues=ues, bs=nodes[bs_name], cars=cars,
                obstacles=world["obstacles"], test_paths=tests)


# ── kinematics ───────────────────────────────────────────────────────────────

@dataclass
class Limits:
    turn_rate: float      # rad/s
    accel: float          # m/s^2
    climb: float = 0.0    # m/s


LIMITS = {"human": Limits(math.radians(180), 1.5),
          "uav": Limits(math.radians(120), 4.0, climb=3.0),
          "veh": Limits(math.radians(60), 3.0)}


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def simulate(start: np.ndarray, heading: float, plan: list, lim: Limits, *,
             duration: float = DURATION_S, dt: float = SIM_DT_S,
             sample_dt: float = SAMPLE_DT_S, extend=None, v0: float = 0.0) -> dict:
    """Follow ``plan`` -- ``("goto", xyz, speed)``, ``("stop", s)`` -- for ``duration``.

    ``extend(state) -> list`` supplies more segments when the plan runs out.
    Returns samples every ``sample_dt``: time, position, velocity, yaw (unwrapped).
    """
    pos = np.asarray(start, float).copy()
    h, v, vz = float(heading), float(v0), 0.0
    plan = list(plan)
    seg, seg_t = None, 0.0
    n_out = int(round(duration / sample_dt)) + 1
    every = int(round(sample_dt / dt))
    out_t, out_p, out_v, out_h = [], [], [], []
    k = 0
    while len(out_t) < n_out:
        if k % every == 0:
            out_t.append(k * dt)
            out_p.append(pos.copy())
            out_v.append(np.array([v * math.cos(h), v * math.sin(h), vz]))
            out_h.append(h)
            if len(out_t) == n_out:
                break
        if seg is None:
            if not plan and extend is not None:
                plan.extend(extend({"pos": pos.copy(), "heading": h, "t": k * dt}))
            seg = plan.pop(0) if plan else ("stop", 1e9)
            seg_t = 0.0
            if seg[0] == "slow":
                # ("slow", duration, speed, box): carry on ahead at a walking pace
                _, dur, spd, (bx0, bx1, by0, by1) = seg
                q = pos + spd * dur * np.array([math.cos(h), math.sin(h), 0.0])
                q[0], q[1] = np.clip(q[0], bx0, bx1), np.clip(q[1], by0, by1)
                if np.hypot(*(q[:2] - pos[:2])) < 0.5 * spd * dur:     # boxed in: turn back
                    q = pos - spd * dur * np.array([math.cos(h), math.sin(h), 0.0])
                    q[0], q[1] = np.clip(q[0], bx0, bx1), np.clip(q[1], by0, by1)
                seg = ("goto", q, spd)
            if seg[0] == "goto" and not plan and extend is not None:
                # Look one segment ahead, so the follower only slows for a real stop.
                plan.extend(extend({"pos": np.asarray(seg[1], float).copy(), "heading": h,
                                    "t": k * dt}))
        if seg[0] == "stop":
            v = max(0.0, v - lim.accel * dt)
            vz = float(np.clip(0.0, vz - lim.accel * 0.5 * dt, vz + lim.accel * 0.5 * dt))
            if v == 0.0:
                seg_t += dt
            if seg_t >= seg[1]:
                seg = None
        else:
            _, wp, spd = seg
            wp = np.asarray(wp, float)
            d = wp[:2] - pos[:2]
            dist = float(np.hypot(*d))
            err = _wrap(math.atan2(d[1], d[0]) - h)
            h += float(np.clip(err, -lim.turn_rate * dt, lim.turn_rate * dt))
            nxt_stop = not plan or plan[0][0] in ("stop", "slow")
            want = spd * max(0.25, math.cos(min(abs(err), math.pi / 2)))
            if nxt_stop:
                want = min(want, math.sqrt(2 * lim.accel * max(dist - 0.1, 0.0)) + 0.05)
            v = float(np.clip(want, v - lim.accel * dt, v + lim.accel * dt))
            if lim.climb:
                t_left = dist / max(v, 0.3)
                want_z = float(np.clip((wp[2] - pos[2]) / max(t_left, dt), -lim.climb, lim.climb))
                vz = float(np.clip(want_z, vz - lim.accel * 0.5 * dt, vz + lim.accel * 0.5 * dt))
            if dist < max(0.15, 1.5 * v * dt) or (seg_t > 60.0):
                seg = None
            seg_t += dt
        pos[0] += v * math.cos(h) * dt
        pos[1] += v * math.sin(h) * dt
        pos[2] += vz * dt
        k += 1
    return {"time_s": np.asarray(out_t), "position": np.asarray(out_p),
            "velocity": np.asarray(out_v), "yaw": np.unwrap(np.asarray(out_h))}


# ── per-type plans ───────────────────────────────────────────────────────────

LINE_WEIGHTS = (0.15, 0.35, 0.15, 0.35)   # favour the short ue_1 / ue_3 baselines


def _line_leg(site: Site, rng, box, z: float, *, along: bool | None = None,
              length=(3.0, 8.0), weights=None) -> tuple[list, dict]:
    """Waypoints (pre, start, end) of a leg along or across a random UE-BS line."""
    x0, x1, y0, y1 = box
    names = list(site.ues)
    w = None if weights is None else np.asarray(weights, float) / np.sum(weights)
    for _ in range(200):
        name = names[rng.choice(len(names), p=w)]
        ue = site.ues[name]
        d = site.bs[:2] - ue[:2]
        d = d / np.linalg.norm(d)
        u = rng.uniform(0.15, 0.85)
        p = ue[:2] + u * (site.bs[:2] - ue[:2])
        al = bool(rng.random() < 0.5) if along is None else along
        e = d if al else np.array([-d[1], d[0]])
        e = e * (1 if rng.random() < 0.5 else -1)
        half = rng.uniform(*length) / 2
        pts = [p - (half + 1.5) * e, p - half * e, p + half * e]
        if all(x0 <= q[0] <= x1 and y0 <= q[1] <= y1 for q in pts):
            return ([np.array([q[0], q[1], z]) for q in pts],
                    {"link_ue": name, "along": al, "u": float(u)})
    return [], {}


def _rand_pt(rng, box, z) -> np.ndarray:
    x0, x1, y0, y1 = box
    return np.array([rng.uniform(x0, x1), rng.uniform(y0, y1), z])


def plan_human(site: Site, rng) -> tuple[dict, dict]:
    x0, x1, y0, y1 = site.box
    box = (x0 + 1.0, x1 - 1.0, y0 + 1.0, y1 - 1.0)
    z = 0.875
    meta: dict[str, Any] = {"line_leg": bool(rng.random() < 0.30),
                            "slow_dwell": bool(rng.random() < 0.15)}
    start = _rand_pt(rng, box, z)
    plan: list[tuple] = []
    if meta["line_leg"]:
        legs, info = _line_leg(site, rng, box, z)
        meta.update(info)
        spd = rng.uniform(0.4, 1.4)
        plan += [("goto", q, spd) for q in legs]
    if meta["slow_dwell"]:
        plan.insert(int(rng.integers(0, len(plan) + 1)),
                    ("slow", rng.uniform(2.0, 5.0), rng.uniform(0.2, 0.5), box))

    def extend(state):
        p = state["pos"]
        q = _rand_pt(rng, box, z)
        for _ in range(20):                       # legs of 3-15 m
            if 3.0 <= np.hypot(*(q[:2] - p[:2])) <= 15.0:
                break
            q = _rand_pt(rng, box, z)
        seg = [("goto", q, rng.uniform(0.3, 2.0))]
        if rng.random() < 0.4:
            seg.append(("stop", rng.uniform(1.0, 3.0)))
        return seg
    tr = simulate(start, rng.uniform(-math.pi, math.pi), plan, LIMITS["human"], extend=extend)
    return tr, meta


def plan_uav(site: Site, rng) -> tuple[dict, dict]:
    x0, x1, y0, y1 = site.box
    box = (x0 - 2.0, x1 + 1.0, y0 - 2.0, y1 + 2.0)       # may fly beyond the region
    meta: dict[str, Any] = {"line_leg": bool(rng.random() < 0.5)}
    alt = lambda: rng.uniform(3.0, 20.0)                  # noqa: E731
    start = _rand_pt(rng, box, alt())
    plan = []
    if meta["line_leg"]:
        z = alt()
        legs, info = _line_leg(site, rng, box, z, length=(6.0, 14.0), weights=LINE_WEIGHTS)
        meta.update(info)
        plan += [("goto", q, rng.uniform(1.0, 6.0)) for q in legs]

    def extend(state):
        if rng.random() < 0.2:
            legs, info = _line_leg(site, rng, box, alt(), length=(6.0, 14.0),
                                   weights=LINE_WEIGHTS)
            if legs:
                meta.setdefault("legs", []).append(info)
                return [("goto", q, rng.uniform(1.0, 6.0)) for q in legs]
        r = rng.random()
        if r < 0.25:
            return [("stop", rng.uniform(1.0, 4.0))]             # hover
        if r < 0.65:                                              # straight pass across
            p = state["pos"]
            far = _rand_pt(rng, box, alt())
            for _ in range(20):
                if np.hypot(*(far[:2] - p[:2])) > 15.0:
                    break
                far = _rand_pt(rng, box, alt())
            return [("goto", far, rng.uniform(4.0, 10.0))]
        return [("goto", _rand_pt(rng, box, alt()), rng.uniform(1.0, 10.0))]
    tr = simulate(start, rng.uniform(-math.pi, math.pi), plan, LIMITS["uav"], extend=extend,
                  v0=float(rng.uniform(0.0, 6.0)))
    return tr, meta


def _veh_ok(site: Site, p: np.ndarray) -> bool:
    if any(math.hypot(p[0] - cx, p[1] - cy) < 3.5 for cx, cy in site.cars):
        return False
    return all(math.hypot(*(p[:2] - q[:2])) > 2.5 for q in [site.bs, *site.ues.values()])


def plan_vehicle(site: Site, rng) -> tuple[dict, dict]:
    x0, x1, y0, y1 = site.box
    z = 0.8
    ext = (x0 - 10.0, x1 + 8.0, y0 - 5.0, y1 + 8.0)       # roads around the area
    meta: dict[str, Any] = {"line_leg": False}

    def edge_pt():
        side = rng.integers(4)
        if side == 0:
            return np.array([ext[0], rng.uniform(y0, y1), z])
        if side == 1:
            return np.array([ext[1], rng.uniform(y0, y1), z])
        if side == 2:
            return np.array([rng.uniform(x0, x1), ext[2], z])
        return np.array([rng.uniform(x0, x1), ext[3], z])

    def through(p):
        """A waypoint inside the region, then out the far side."""
        mid = _rand_pt(rng, (x0 + 2, x1 - 2, y0 + 1, y1 - 1), z)
        far = 2 * mid - p
        far[0] = np.clip(far[0], ext[0], ext[1])
        far[1] = np.clip(far[1], ext[2], ext[3])
        return [mid, far]

    def extend(state):
        p = state["pos"]
        if rng.random() < 0.3:
            meta["line_leg"] = True
            legs, info = _line_leg(site, rng, (x0, x1, y0, y1), z, length=(6.0, 16.0),
                                   weights=LINE_WEIGHTS)
            if legs:
                meta.setdefault("legs", []).append(info)
                return [("goto", q, rng.uniform(2.0, 6.0)) for q in legs]
        seg: list[tuple] = [("goto", q, rng.uniform(2.0, 10.0)) for q in through(p)]
        if rng.random() < 0.2:
            seg.insert(1, ("stop", rng.uniform(1.0, 3.0)))
        return seg
    for _ in range(100):
        start = edge_pt()
        if _veh_ok(site, start):
            break
    aim = _rand_pt(rng, (x0 + 2, x1 - 2, y0 + 1, y1 - 1), z)
    h0 = math.atan2(aim[1] - start[1], aim[0] - start[0])
    spd = rng.uniform(2.0, 10.0)
    tr = simulate(start, h0, [("goto", aim, spd)], LIMITS["veh"], extend=extend, v0=spd)
    return tr, meta


PLANNERS = {"human": plan_human, "uavS": plan_uav, "uavL": plan_uav, "veh": plan_vehicle}


# ── checks ───────────────────────────────────────────────────────────────────

def test_path_overlap_s(site: Site, tr: dict, *, radius_m: float = 1.0,
                        max_angle_deg: float | None = 30.0, dt: float = 0.05) -> float:
    """Longest continuous time [s] the trajectory *follows* one evaluation trajectory.

    Following: moving (> 0.1 m/s) within ``radius_m`` (3-D) of that trajectory's
    densely sampled path, along it (heading within ``max_angle_deg`` of its
    tangent at the closest point, either direction). ``max_angle_deg=None`` drops
    the heading condition, which is the literal "within 1 m": the evaluation
    paths are east-west lanes covering ~30 % of the region each, so that
    rejects every human run (crossing a 2 m wide tube takes 2 s at 1 m/s).
    """
    from scipy.interpolate import CubicHermiteSpline

    t = tr["time_s"]
    tt = np.arange(t[0], t[-1] + 1e-9, dt)
    s = CubicHermiteSpline(t, tr["position"], tr["velocity"], axis=0)
    p, v = s(tt), s(tt, 1)
    vn = np.linalg.norm(v, axis=1)
    u = v / (vn[:, None] + 1e-12)
    best = 0
    for _, q in site.test_paths:
        d2 = ((p[:, None, :] - q[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(axis=1)
        near = (d2[np.arange(len(p)), j] <= radius_m ** 2) & (vn > 0.1)
        if max_angle_deg is not None and len(q) > 1:
            tg = np.gradient(q, axis=0)
            tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
            near &= np.abs((u * tg[j]).sum(axis=1)) > math.cos(math.radians(max_angle_deg))
        run = 0
        for x in near:
            run = run + 1 if x else 0
            best = max(best, run)
    return best * dt


def vehicle_clear(site: Site, tr: dict) -> bool:
    return all(_veh_ok(site, p) for p in tr["position"])


def bistatic_range_rate(site: Site, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """``(T, n_links)`` rate of change of the UE->target->BS path length [m/s]."""
    out = []
    for _, ue, bs in site.links():
        u1 = pos - ue
        u2 = pos - bs
        u1 /= np.linalg.norm(u1, axis=1, keepdims=True)
        u2 /= np.linalg.norm(u2, axis=1, keepdims=True)
        out.append(((u1 + u2) * vel).sum(axis=1))
    return np.stack(out, axis=1)


def near_dc_share(site: Site, trs: list[dict], *, thr: float = NEAR_DC_MPS,
                  window_s: float = 0.125, cpi_s: float = 0.1,
                  duration: float = DURATION_S) -> dict:
    """Per link, the share of (window, target) pairs with ``|bistatic range rate| < thr``,
    also excluding targets at rest (speed < 0.05 m/s)."""
    from scipy.interpolate import CubicHermiteSpline

    tw = np.arange(0.0, duration - cpi_s + 1e-9, window_s) + cpi_s / 2
    rr, spd = [], []
    for tr in trs:
        s = CubicHermiteSpline(tr["time_s"], tr["position"], tr["velocity"], axis=0)
        p, v = s(tw), s(tw, 1)
        rr.append(bistatic_range_rate(site, p, v))
        spd.append(np.linalg.norm(v, axis=1))
    rr, spd = np.concatenate(rr), np.concatenate(spd)
    near = np.abs(rr) < thr
    moving = spd >= 0.05
    return {"all": near.mean(axis=0).tolist(),
            "moving": (near & moving[:, None]).sum(0) / max(moving.sum(), 1),
            "n": int(len(spd)), "n_moving": int(moving.sum())}


# ── world JSON ───────────────────────────────────────────────────────────────

def trajectory_json(tr: dict) -> dict:
    yaw = np.degrees(tr["yaw"])
    return {"time_s": [round(float(x), 6) for x in tr["time_s"]],
            "position": np.round(tr["position"], 5).tolist(),
            "velocity": np.round(tr["velocity"], 5).tolist(),
            "yaw_pitch_roll_deg": [[round(float(a), 4), 0.0, 0.0] for a in yaw]}


def world_json(site: Site, targets: list[tuple[str, str, dict]]) -> dict:
    return {"scene": "empty", "obstacles": site.obstacles,
            "targets": [{"name": n, "model": m, "trajectory": trajectory_json(tr)}
                        for n, m, tr in targets]}


def make_run(site: Site, ttype: str, seed: int, *, max_tries: int = 2000) -> dict:
    """One run of ``ttype``: 1-2 targets, redrawn until clear of the test paths."""
    rng = np.random.default_rng([int(seed), 0x7D3])
    n_tgt = 2 if rng.random() < 0.4 else 1
    tx_power = float(rng.uniform(*TX_POWER_DBM))
    targets, metas, rejected = [], [], 0
    for j in range(n_tgt):
        for _ in range(max_tries):
            tr, meta = PLANNERS[ttype](site, rng)
            ok = test_path_overlap_s(site, tr) <= 2.0
            if ttype == "veh":
                ok = ok and vehicle_clear(site, tr)
            if ok:
                break
            rejected += 1
        else:
            raise RuntimeError(f"{ttype} seed {seed}: no clear trajectory in {max_tries} tries")
        targets.append((f"{ttype}_{j}", TYPES[ttype], tr))
        metas.append(meta)
    return {"type": ttype, "seed": int(seed), "n_targets": n_tgt, "tx_power_dbm": tx_power,
            "targets": targets, "meta": metas, "rejected": rejected}


def generate(out: str | Path, *, types=tuple(TYPES), runs_per_type: int = 8, seed: int = 0,
             first_index: int = 0, config_dir: str | Path = PARKING_LOT_CONFIG,
             verbose: bool = True) -> dict:
    """Write ``out/<tag>/world.json`` per run and ``out/runs.json``; returns the plan.

    Run ``i`` of type number ``ti`` is tagged ``r{first_index + 100*ti + i:03d}``
    and seeded from ``(seed, ti, i)``, so a larger set extends a smaller one: the
    same ``seed`` reproduces the same runs under the same tags."""
    site = load_site(config_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "runs.json"
    plan: dict[str, Any] = json.loads(plan_path.read_text()) if plan_path.exists() else {"runs": []}
    have = {r["run_tag"] for r in plan["runs"]}
    if runs_per_type > 100:
        raise ValueError("at most 100 runs per type (tags r{type*100 + i})")
    coverage = {}
    for ttype in types:
        trs_type = []
        ti = list(TYPES).index(ttype)
        for i in range(runs_per_type):
            run_seed = int(np.random.SeedSequence([seed, ti, i]).generate_state(1)[0])
            r = make_run(site, ttype, run_seed)
            tag = f"r{first_index + 100 * ti + i:03d}_{ttype}_{r['n_targets']}t"
            trs_type += [tr for _, _, tr in r["targets"]]
            if tag in have:
                continue
            d = out / tag
            d.mkdir(exist_ok=True)
            (d / "world.json").write_text(json.dumps(world_json(site, r["targets"])))
            plan["runs"].append({"run_tag": tag, "type": ttype, "model": TYPES[ttype],
                                 "seed": r["seed"], "n_targets": r["n_targets"],
                                 "tx_power_dbm": r["tx_power_dbm"], "world": f"{tag}/world.json",
                                 "meta": r["meta"], "rejected_draws": r["rejected"]})
        cov = near_dc_share(site, trs_type)
        coverage[ttype] = {"all": [round(x, 3) for x in cov["all"]],
                           "moving": [round(float(x), 3) for x in cov["moving"]],
                           "n": cov["n"], "n_moving": cov["n_moving"]}
        if verbose:
            print(f"{ttype}: {runs_per_type} runs; |bistatic range rate| < {NEAR_DC_MPS} m/s "
                  f"per link (ue_0..3): all {coverage[ttype]['all']}, "
                  f"moving {coverage[ttype]['moving']}")
    plan["near_dc_geometric"] = coverage
    plan["seed"] = seed
    plan_path.write_text(json.dumps(plan, indent=1))
    return plan


# ── the San Francisco eight-site scene ─────────────────────────────────────────────────────

TRAINING_RUNS = "runs.json"
CPI_SLOTS = 40
SNAPSHOT_INTERVAL_S = 0.125
TRAJ_DT_S = 0.05
EMPTY_RUN_S = 8.0
TARGET_MODELS = ("sphere", "tr38901")
TR38901_BY_KIND = {"cone": "tr38901.uav-small-size", "ped": "tr38901.human.model-2"}
KIND_OF_PREFIX = {"gen": "cone", "ped": "ped"}
SPEED_OF_LIGHT_MPS = 299792458.0


def load_sf8(config_dir: str | Path = TRAINING_CONFIG) -> dict:
    """``sites.json`` of the SF 8-site scene, with ``scene_file`` resolved (and the
    scene's XML built from the installed Sionna RT if missing or stale) and the
    targets of ``targets.json`` by name under ``targets``."""
    d = Path(config_dir)
    sf = json.loads((d / "sites.json").read_text())
    sf["scene_file"] = str(sf_8site_xml((d / sf["scene"]).parent))
    sf["targets"] = {t["name"]: t for t in json.loads((d / "targets.json").read_text())["targets"]}
    sf["dir"] = str(d)
    return sf


def site_nodes(sf: dict, site: dict) -> list[dict]:
    """The site's radios in the scene frame: ``name``, ``role``, ``device``,
    ``position``, ``yaw_deg``. A node's ``offset_m`` is in the site frame (rotated by
    the site's yaw); ``height_agl_m``, when given, replaces its height (flat ground)."""
    yaw = math.radians(site["yaw_deg"])
    c, s = math.cos(yaw), math.sin(yaw)
    ref = np.asarray(site["position_m"], float)
    out = []
    for n in sf["deployment"]["nodes"]:
        ox, oy, oz = (float(v) for v in n.get("offset_m", (0.0, 0.0, 0.0)))
        p = ref + np.array([c * ox - s * oy, s * ox + c * oy, oz])
        if n.get("height_agl_m") is not None:
            p[2] = float(n["height_agl_m"])
        out.append({"name": n["name"], "role": n["role"], "device": n["device"],
                    "position": [round(float(v), 4) for v in p],
                    "yaw_deg": float((site["yaw_deg"] + float(n.get("yaw_deg", 0.0))) % 360.0)})
    return out


def _array(spec: dict, wavelength_m: float) -> dict:
    sv, sh = (float(v) for v in spec.get("spacing_wl", (0.5, 0.5)))
    out = {"n_rows": int(spec.get("rows", 1)), "n_cols": int(spec.get("cols", 1)),
           "vertical_spacing_m": sv * wavelength_m, "horizontal_spacing_m": sh * wavelength_m,
           "pattern": spec.get("pattern", "hw_dipole")}
    if spec.get("polarization"):
        out["polarization"] = spec["polarization"]
    return out


def sf8_network_json(sf: dict, site: dict, *, tx_power_dbm: float) -> dict:
    """``NetworkConfig`` of one site: its UE -> O-RU link, 40-slot CPIs."""
    carrier = float(sf["carrier_frequency_hz"])
    wl = SPEED_OF_LIGHT_MPS / carrier
    nodes, txs, rxs = [], [], []
    for n in site_nodes(sf, site):
        node = {"name": f"{site['name']}_{n['name']}",
                "pose": {"position": n["position"], "yaw_pitch_roll_deg": [n["yaw_deg"], 0.0, 0.0]},
                "array": _array(sf["deployment"]["arrays"][n["device"]], wl)}
        if n["role"] == "tx":
            node["tx_power_dbm"] = float(tx_power_dbm)
            txs.append(node["name"])
        else:
            rxs.append(node["name"])
        nodes.append(node)
    links = [{"tx": t, "rx": r, "carrier_frequency_ghz": carrier / 1e9, "n_slots": CPI_SLOTS,
              "srs": dict(sf["srs"])} for t in txs for r in rxs]
    return {"nodes": nodes, "links": links, "nr": dict(sf["nr"])}


def sf8_sim_json(sf: dict, *, seed: int, start_s: float | None = None,
                 end_s: float | None = None) -> dict:
    """``SimulationConfig``: the scene's ray-tracing budget and mechanisms."""
    rt = sf["ray_tracing"]
    ray = {"n_samples": int(rt.get("num_samples", 1_000_000)), "max_depth": int(rt.get("max_depth", 3))}
    for k in ("los", "specular_reflection", "diffuse_reflection", "diffraction", "refraction"):
        if k in rt:
            ray[k] = bool(rt[k])
    out = {"seed": int(seed), "snapshot_interval_s": SNAPSHOT_INTERVAL_S, "ray_tracing": ray}
    if start_s is not None:
        out["start_s"] = float(start_s)
    if end_s is not None:
        out["end_s"] = float(end_s)
    return out


def target_trajectory(t: dict, *, dt: float = TRAJ_DT_S) -> dict:
    """A target (waypoints, a speed per leg, a start offset) as a sampled
    ``SplineTrajectory``: constant velocity along each leg, heading as yaw."""
    wp = np.asarray(t["waypoints_m"], float)
    speeds = [float(v) for v in t["speeds_mps"]]
    t0 = float((t.get("schedule") or {}).get("t_offset_s", 0.0))
    times, pos, vel = [], [], []
    tcur = t0
    for k in range(len(wp) - 1):
        d = wp[k + 1] - wp[k]
        length = float(np.linalg.norm(d))
        if length == 0 or speeds[k] <= 0:
            continue
        u = d / length
        dur = length / speeds[k]
        n = max(int(math.ceil(dur / dt)), 1)
        last = k == len(wp) - 2
        for i in range(n + (1 if last else 0)):
            s = min(i * dt, dur)
            times.append(tcur + s)
            pos.append(wp[k] + u * speeds[k] * s)
            vel.append(u * speeds[k])
        tcur += dur
    if len(times) < 2:
        raise ValueError(f"target {t.get('name')}: fewer than two trajectory samples")
    v = np.asarray(vel)
    yaw = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    return {"time_s": [round(float(x), 6) for x in times],
            "position": np.round(np.asarray(pos), 5).tolist(),
            "velocity": np.round(v, 5).tolist(),
            "yaw_pitch_roll_deg": [[round(float(a), 4), 0.0, 0.0] for a in yaw]}


def kind_of(target_name: str) -> str:
    """``cone`` (``gen_*``: boresight cone, 3-8.4 m/s) or ``ped`` (0.5-2 m/s) of a target."""
    return KIND_OF_PREFIX.get(target_name.split("_")[0], "cone")


def target_model(kind: str, mode: str) -> str:
    """The ``TargetConfig.model`` of a target of ``kind`` under ``mode``."""
    if mode == "sphere":
        return "sphere"
    if mode == "tr38901":
        return TR38901_BY_KIND[kind]
    if mode.startswith("tr38901."):
        return mode
    raise ValueError(f"target model must be one of {TARGET_MODELS} or a tr38901.* name, got {mode!r}")


def sf8_world_json(sf: dict, targets: list[tuple[dict, float]], *, mode: str) -> dict:
    """``WorldConfig``: the scene file and ``targets`` (target, gain dB). A sphere's
    gain is a radius scale, ``10 ** (gain_db / 20)``; a TR 38.901 model fixes its own
    RCS, so its gain is recorded in the plan only."""
    out = []
    for t, gain_db in targets:
        model = target_model(kind_of(t["name"]), mode)
        e = {"name": t["name"], "model": model, "trajectory": target_trajectory(t)}
        if model == "sphere":
            e["radius_scale"] = round(float(t.get("scale", 1.0)) * 10 ** (float(gain_db) / 20.0), 6)
        out.append(e)
    return {"scene": sf["scene_file"], "targets": out}


def sf8_runs(sf: dict, runs_file: str | Path, *, kinds=None) -> list[dict]:
    """The runs of ``runs_file`` (``runs[].targets = [[name, gain_db], ...]``), tagged
    ``<site>_<kind>_<NNN>_<n>t`` in file order per site and kind."""
    site_index = {s["name"]: i for i, s in enumerate(sf["sites"])}
    runs, counters = [], {}
    for r in json.loads(Path(runs_file).read_text())["runs"]:
        names = [n for n, _ in r["targets"]]
        missing = [n for n in names if n not in sf["targets"]]
        if missing:
            raise KeyError(f"{r.get('source_tag')}: targets {missing[:3]} not in targets.json")
        k = kind_of(names[0]) if names else "empty"
        if kinds and k not in kinds and k != "empty":
            continue
        i = site_index[r["site"]]
        c = counters.setdefault((i, k), 0)
        counters[(i, k)] = c + 1
        runs.append({"site": i, "kind": k,
                     "targets": [(sf["targets"][n], float(g)) for n, g in r["targets"]],
                     "tag": f"{r['site']}_{k}_{c:03d}_{len(names)}t",
                     "source_tag": r.get("source_tag")})
    return runs


def _run_seed(base: int, tag: str) -> int:
    return int(np.random.SeedSequence([int(base), zlib.crc32(tag.encode())]).generate_state(1)[0])


def generate_sf8(out: str | Path, *, target_model_mode: str = "sphere",
                 runs_file: str | Path | None = None, sites=None, kinds=None,
                 max_runs_per_site: int | None = None, seed: int = 0,
                 config_dir: str | Path = TRAINING_CONFIG, verbose: bool = True) -> dict:
    """Plan runs of the SF 8-site scene, one site per run: write
    ``out/<tag>/{network,world,sim}.json`` and ``out/runs.json``; returns the plan.

    ``runs_file`` (default: v0.1.0's) says which targets form each run; ``sites``,
    ``kinds`` and ``max_runs_per_site`` take a subset of it. A plan is extended, not
    rewritten: runs already in ``runs.json`` are kept, and extending one made with a
    different target model is refused (its worlds hold the other model)."""
    sf = load_sf8(config_dir)
    target_model(kinds[0] if kinds else "cone", target_model_mode)   # validate early
    runs = sf8_runs(sf, runs_file or Path(config_dir) / TRAINING_RUNS, kinds=kinds)
    if sites:
        keep = {i for i, s in enumerate(sf["sites"]) if s["name"] in set(sites)}
        runs = [r for r in runs if r["site"] in keep]
    if max_runs_per_site is not None:
        per: dict[tuple[int, str], int] = {}
        kept = []
        for r in runs:
            key = (r["site"], r["kind"])
            if per.get(key, 0) < max_runs_per_site:
                kept.append(r)
                per[key] = per.get(key, 0) + 1
        runs = kept
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "runs.json"
    plan: dict[str, Any] = json.loads(plan_path.read_text()) if plan_path.exists() else {"runs": []}
    if plan["runs"] and plan.get("target_model", target_model_mode) != target_model_mode:
        raise ValueError(f"{plan_path} holds {plan['target_model']} targets; plan "
                         f"{target_model_mode} targets in another directory")
    have = {r["run_tag"] for r in plan["runs"]}
    added = 0
    for r in runs:
        tag = r["tag"]
        if tag in have:
            continue
        site = sf["sites"][r["site"]]
        rseed = _run_seed(seed, tag)
        rng = np.random.default_rng([rseed, 0x7478])
        tx_dbm = float(rng.uniform(*TX_POWER_DBM))
        d = out / tag
        d.mkdir(exist_ok=True)
        (d / "network.json").write_text(
            json.dumps(sf8_network_json(sf, site, tx_power_dbm=tx_dbm), indent=1))
        world = sf8_world_json(sf, r["targets"], mode=target_model_mode)
        (d / "world.json").write_text(json.dumps(world))
        empty = not r["targets"]
        (d / "sim.json").write_text(json.dumps(
            sf8_sim_json(sf, seed=rseed, start_s=0.0 if empty else None,
                         end_s=EMPTY_RUN_S if empty else None), indent=1))
        models = sorted({target_model(r["kind"], target_model_mode)} if r["targets"] else set())
        plan["runs"].append({
            "run_tag": tag, "type": r["kind"], "model": models[0] if models else "none",
            "target_model": target_model_mode, "site": site["name"], "seed": rseed,
            "n_targets": len(r["targets"]), "tx_power_dbm": tx_dbm,
            "world": f"{tag}/world.json", "network": f"{tag}/network.json", "sim": f"{tag}/sim.json",
            "meta": [{"name": t["name"], "gain_db": g, "speed_mps": float(t["speeds_mps"][0])}
                     for t, g in r["targets"]],
            "source_tag": r.get("source_tag")})
        added += 1
    plan.update({"seed": seed, "scene": "neural-mti-training", "scene_file": sf["scene_file"],
                 "target_model": target_model_mode, "tx_power_range_dbm": list(TX_POWER_DBM)})
    plan_path.write_text(json.dumps(plan, indent=1))
    if verbose:
        kinds_n: dict[str, int] = {}
        for r in plan["runs"]:
            kinds_n[r["type"]] = kinds_n.get(r["type"], 0) + 1
        print(f"{plan_path}: {len(plan['runs'])} runs ({added} new), by kind {kinds_n}; "
              f"targets as {target_model_mode}")
    return plan


def scene_faces(scene_file: str | Path, *, kinds=("roof", "wall"),
                near: tuple[float, float, float] | None = None) -> list[np.ndarray]:
    """The building faces of a scene as ``[k, 3]`` polygons in the scene frame, for plots.

    ``kinds``: which meshes, by the suffix of their PLY name (``<building>-roof.ply``,
    ``-wall.ply``; the ground plane is neither). ``near = (x, y, r)`` keeps only the
    meshes with a vertex within ``r`` metres of ``(x, y)``."""
    polys = []
    for path, shift in shape_meshes(scene_file):
        stem = path.stem
        if not any(stem.endswith(f"-{k}") or stem.endswith(f"_{k}") for k in kinds):
            continue
        xyz, faces = read_ply(path)
        xyz = xyz + shift
        if near is not None:
            x, y, r = near
            if np.min(np.hypot(xyz[:, 0] - x, xyz[:, 1] - y)) > r:
                continue
        polys += [xyz[f] for f in faces if len(f) >= 3]
    return polys


def building_footprints(scene_file: str | Path) -> list[np.ndarray]:
    """Every roof face of a scene, projected on the ground: ``[k, 2]`` polygons."""
    return [p[:, :2] for p in scene_faces(scene_file, kinds=("roof",))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="plan directory (runs.json, <tag>/*.json)")
    ap.add_argument("--scene", choices=("parking-lot", "neural-mti-training"), default="parking-lot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config-dir", default=None,
                    help=f"the scene's configs (default: {PARKING_LOT_CONFIG} for parking-lot, "
                         f"{TRAINING_CONFIG} for neural-mti-training)")
    per = ap.add_argument_group("parking-lot")
    per.add_argument("--types", default=",".join(TYPES))
    per.add_argument("--runs-per-type", type=int, default=8)
    per.add_argument("--first-index", type=int, default=0)
    training = ap.add_argument_group("neural-mti-training")
    training.add_argument("--target-model", default="sphere",
                          help="sphere (default), tr38901 (by kind of run), or a tr38901.* model name")
    training.add_argument("--runs", default=None,
                          help=f"run composition JSON (default: {TRAINING_RUNS} in the config dir, "
                               "v0.1.0's training set)")
    training.add_argument("--sites", default=None, help="comma-separated site names (default: all)")
    training.add_argument("--kinds", default=None, help="comma-separated: cone,ped (default: both)")
    training.add_argument("--max-runs-per-site", type=int, default=None,
                          help="per site and kind, for a quick subset")
    a = ap.parse_args(argv)
    if a.scene == "neural-mti-training":
        generate_sf8(a.out, target_model_mode=a.target_model, runs_file=a.runs,
                     sites=a.sites.split(",") if a.sites else None,
                     kinds=a.kinds.split(",") if a.kinds else None,
                     max_runs_per_site=a.max_runs_per_site, seed=a.seed,
                     config_dir=a.config_dir or TRAINING_CONFIG)
    else:
        generate(a.out, types=a.types.split(","), runs_per_type=a.runs_per_type, seed=a.seed,
                 first_index=a.first_index, config_dir=a.config_dir or PARKING_LOT_CONFIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
