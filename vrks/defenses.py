"""Defenses applied to the head-pose stream *before* an untrusted app sees it.

Each one is a function Session -> Session, so they can be stacked.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .sim import Session


def gaussian_noise(sigma_deg: float, seed: int = 0):
    """Add zero-mean noise (a differential-privacy-style perturbation)."""
    rng = np.random.default_rng(seed)

    def apply(s: Session) -> Session:
        return replace(s, pose=s.pose + rng.normal(0, sigma_deg, size=s.pose.shape))
    apply.__name__ = f"noise σ={sigma_deg}°"
    return apply


def quantize(step_deg: float):
    """Report orientation on a coarse grid. Small motions disappear, large ones survive."""
    def apply(s: Session) -> Session:
        return replace(s, pose=np.round(s.pose / step_deg) * step_deg)
    apply.__name__ = f"quantize {step_deg}°"
    return apply


def downsample(hz_out: float):
    """Limit the sensor rate exposed to background apps (sample-and-hold)."""
    def apply(s: Session) -> Session:
        hz_in = 1.0 / (s.t[1] - s.t[0])
        k = max(int(round(hz_in / hz_out)), 1)
        held = np.repeat(s.pose[::k], k, axis=0)[: len(s.pose)]
        return replace(s, pose=held)
    apply.__name__ = f"rate limit {hz_out:g} Hz"
    return apply


def compose(*fns):
    def apply(s: Session) -> Session:
        for f in fns:
            s = f(s)
        return s
    apply.__name__ = " + ".join(f.__name__ for f in fns)
    return apply
