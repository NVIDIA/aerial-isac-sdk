# SPDX-FileCopyrightText: 2022-2026 Liping Bai
# SPDX-FileCopyrightText: 2025 Mingchao Liang
# SPDX-License-Identifier: MIT
# Adapted from BaiLiping/BP_Filters. See ATTRIBUTION.rst.

"""NumPy inference for the compact, simulation-trained NEBPMOT graph network.

The graph operations follow DA_GNN in Peterbotliang/NEBPMOT.
https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/gnn.py

The weight names follow the PyTorch training module. No Python objects are
deserialized. Models contain only float32 arrays with a fixed set of shapes.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit

from .association import Association

WIDTH = 32
WEIGHTS = Path(__file__).with_name("weights_3d.npz")


def motion_features(
    means: np.ndarray,
    covariances: np.ndarray,
    confidence: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Previous position, velocity, current position, confidence and 6 × 6 covariance."""
    position, velocity = np.split(means, 2, axis=1)
    return np.column_stack(
        (
            (position - velocity * dt) / 150,
            velocity / 3,
            position / 150,
            confidence,
            covariances.reshape(len(means), 36) / 4,
        )
    )


def edge_features(miss: np.ndarray, hit: np.ndarray, bp: Association) -> np.ndarray:
    """Normalized hit factor and both directed BP messages. Bound large odds."""
    norm = miss + hit.sum(axis=1)
    phi = bp.to_measurement
    return np.stack((hit / norm[:, None], phi / (1 + phi), bp.to_track), axis=-1)


def _shapes() -> dict[str, tuple[int, ...]]:
    h = WIDTH
    shapes = {}

    def affine(name, inputs, outputs):
        shapes[name + ".weight"] = (outputs, inputs)
        shapes[name + ".bias"] = (outputs,)

    for name, inputs, hidden, outputs in (
        ("init_motion", 46, h // 2, h // 2),
        ("init_app", 4, h // 2, h // 2),
        ("edge_mlp", 2 * h + 2, h, h),
        ("node_mlp", h + 1, h, h),
        ("new_mlp", h // 2 + 1, h // 2, 1),
        ("edge_v", h + 1, h, 1),
    ):
        affine(name + ".fc1", inputs, hidden)
        affine(name + ".fc2", hidden, outputs)
        if outputs == 1:
            shapes[name + ".ln.weight"] = shapes[name + ".ln.bias"] = (hidden,)
    for suffix in ("ih", "hh"):
        shapes["node_gru.weight_" + suffix] = (3 * h, h)
        shapes["node_gru.bias_" + suffix] = (3 * h,)
    return shapes


class GraphNetwork:
    """Shared directed-edge encoder, recurrent node updates and two output heads."""

    def __init__(self, path: Path = WEIGHTS):
        shapes = _shapes()
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(shapes):
                raise ValueError("Unexpected NE_BP model parameters")
            self.params = {key: data[key] for key in shapes}
        for key, value in self.params.items():
            if value.shape != shapes[key] or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid NE_BP parameter {key}")

    def mlp(self, name: str, inputs: np.ndarray) -> np.ndarray:
        def affine(x, layer):
            key = name + "." + layer
            return x @ self.params[key + ".weight"].T + self.params[key + ".bias"]

        x = affine(inputs, "fc1")
        x = np.maximum(0.01 * x, x)
        if name in ("edge_v", "new_mlp"):
            x = (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
            x = x * self.params[name + ".ln.weight"] + self.params[name + ".ln.bias"]
            return affine(x, "fc2")[..., 0]
        x = affine(x, "fc2")
        return np.maximum(0.01 * x, x)

    def recur(self, node: np.ndarray, messages: np.ndarray, factor: np.ndarray) -> np.ndarray:
        x = self.mlp("node_mlp", np.column_stack((messages, factor)))
        p = self.params
        i = x @ p["node_gru.weight_ih"].T + p["node_gru.bias_ih"]
        h = node @ p["node_gru.weight_hh"].T + p["node_gru.bias_hh"]
        ir, iz, inn = np.split(i, 3, axis=-1)
        hr, hz, hn = np.split(h, 3, axis=-1)
        reset, update = expit(ir + hr), expit(iz + hz)
        return update * node + (1 - update) * np.tanh(inn + reset * hn)

    def forward(self, motion, appearance, edges, miss, xi, mask):
        """Return logit for a true detection and additive association logits."""
        n, m = mask.shape
        motion, appearance, edges, miss, xi = (
            np.asarray(a, dtype=np.float32) for a in (motion, appearance, edges, miss, xi)
        )
        app = self.mlp("init_app", appearance)
        node = np.column_stack((self.mlp("init_motion", motion), app))
        quality = self.mlp("new_mlp", np.column_stack((app[n:], motion[n:, 9])))
        i, j = np.nonzero(mask)
        logits = np.zeros((n, m), dtype=np.float32)
        if i.size:
            factors = edges[i, j]
            for iteration in range(3):
                a, b = node[i], node[n + j]
                forward = self.mlp("edge_mlp", np.column_stack((a, a - b, factors[:, :2])))
                backward = self.mlp("edge_mlp", np.column_stack((b, b - a, factors[:, [0, 2]])))
                if iteration < 2:
                    incoming = np.zeros_like(node)
                    np.add.at(incoming, i, backward)
                    np.add.at(incoming, n + j, forward)
                    node = self.recur(node, incoming, np.r_[miss, xi])
            logits[i, j] = self.mlp("edge_v", np.column_stack((forward + backward, factors[:, 0])))
        return quality, logits
