"""Jitter removal: One Euro filter + short gap filling for keypoint tracks."""
from __future__ import annotations

import math

import numpy as np


class OneEuro:
    """Vectorised One Euro filter (Casiez et al. 2012). Works on arrays of any shape."""

    def __init__(self, freq: float, min_cutoff: float = 1.2, beta: float = 0.02, d_cutoff: float = 1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = None

    @staticmethod
    def _alpha(cutoff, freq):
        tau = 1.0 / (2 * math.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def reset(self):
        self.x_prev = None
        self.dx_prev = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        tau = 1.0 / (2 * math.pi * cutoff)
        a = 1.0 / (1.0 + tau * self.freq)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


def smooth_track(frames_kp: dict[int, np.ndarray], fps: float, scene_of: list[int],
                 min_score: float = 0.3, strength: float = 1.0,
                 max_gap: int = 6) -> dict[int, np.ndarray]:
    """frames_kp: frame_index -> (17,3) for ONE track. Returns smoothed copy with
    short gaps (<= max_gap frames, same scene) filled by interpolation.

    Each keypoint is filtered independently; a low-confidence point keeps its last
    good position for a few frames instead of jumping around.
    """
    if not frames_kp:
        return {}
    idxs = sorted(frames_kp)

    # 1) fill short gaps (whole-body linear interpolation)
    filled = dict(frames_kp)
    for a, b in zip(idxs, idxs[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap and scene_of[a] == scene_of[b]:
            ka, kb = frames_kp[a], frames_kp[b]
            for g in range(1, gap + 1):
                t = g / (gap + 1)
                k = ka * (1 - t) + kb * t
                k[:, 2] = np.minimum(ka[:, 2], kb[:, 2]) * 0.9
                filled[a + g] = k.astype(np.float32)

    # 2) per-keypoint hold + One Euro
    out = {}
    min_cut = 1.2 / max(strength, 1e-3)
    filt = OneEuro(fps, min_cutoff=min_cut, beta=0.03)
    last_good = None
    hold = np.zeros(17, np.int32)
    prev_frame = None
    for f in sorted(filled):
        k = filled[f].copy()
        if prev_frame is not None and (f - prev_frame > 1 or scene_of[f] != scene_of[prev_frame]):
            filt.reset()
            last_good = None
            hold[:] = 0
        prev_frame = f
        good = k[:, 2] >= min_score
        if last_good is not None:
            # weak point: keep last good position up to 8 frames
            weak = ~good & (hold < 8) & (last_good[:, 2] >= min_score)
            k[weak, :2] = last_good[weak, :2]
            k[weak, 2] = last_good[weak, 2] * 0.92
            hold = np.where(weak, hold + 1, 0)
        xy = filt(k[:, :2])
        k[:, :2] = xy
        out[f] = k
        last_good = k
    return out
