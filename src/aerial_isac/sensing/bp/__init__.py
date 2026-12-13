# SPDX-FileCopyrightText: 2022-2026 Liping Bai
# SPDX-License-Identifier: MIT
# Adapted from BaiLiping/BP_Filters. See ATTRIBUTION.rst.

"""Point-target belief propagation with Gaussian or particle states."""

from dataclasses import dataclass

import numpy as np

FILTERS = ("bp-ekf", "bp-pf", "ne_bp")
DEFAULT_MAX_ITERATIONS = 10_000


@dataclass(frozen=True)
class Features:
    """Optional NE_BP detector features. A missing descriptor has a zero embedding input."""

    score: float = 1.0
    appearance: tuple[float, ...] = ()

    def __post_init__(self):
        if not 0 <= self.score <= 1:
            raise ValueError("Detection score must be in [0, 1]")
        descriptor = np.asarray(self.appearance)
        if descriptor.shape not in ((0,), (4,)) or not np.isfinite(descriptor).all():
            raise ValueError("Expected an empty appearance or four finite values")
        object.__setattr__(self, "appearance", tuple(self.appearance))
