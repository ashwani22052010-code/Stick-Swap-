"""Background styles. The real people are removed from the background (approximate
mask from the skeleton) so only the stick/character version is visible."""
from __future__ import annotations

import cv2
import numpy as np

from .skeleton import ARMS, LEGS, Pose

MODES = ["white", "black", "paper", "sketch", "blur", "cartoon", "original"]


def person_mask(shape, poses: list[Pose], grow=1.0):
    m = np.zeros(shape[:2], np.uint8)
    for p in poses:
        w = int(max(6, p.scale * 0.6 * grow))
        pairs = ARMS + LEGS + [("neck", "pelvis"), ("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"),
                               ("neck", "head")]
        for a, b in pairs:
            pa, pb = p.get(a), p.get(b)
            if pa is not None and pb is not None:
                cv2.line(m, tuple(map(int, pa)), tuple(map(int, pb)), 255, w)
        sp_neck, sp_pel = p.get("neck"), p.get("pelvis")
        if sp_neck is not None and sp_pel is None:  # close-up: body goes off frame
            cv2.line(m, tuple(map(int, sp_neck)), tuple(map(int, sp_neck - p.up * p.scale * 2)), 255,
                     int(p.scale * 0.9))
        if p.get("head") is not None:
            cv2.circle(m, tuple(map(int, p.get("head"))), int(p.head_r * 1.6 * grow), 255, -1)
        for ws in ("l_wrist", "r_wrist", "l_ankle", "r_ankle"):
            if p.get(ws) is not None:
                cv2.circle(m, tuple(map(int, p.get(ws))), int(w * 0.9), 255, -1)
    return cv2.dilate(m, np.ones((9, 9), np.uint8))


def _remove_people(frame, mask):
    if not mask.any():
        return frame
    s = 0.25
    small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, ms, 5, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
    m3 = cv2.GaussianBlur(mask, (21, 21), 0)[:, :, None].astype(np.float32) / 255
    return (filled * m3 + frame * (1 - m3)).astype(np.uint8)


_paper_cache = {}


def _paper(h, w):
    key = (h, w)
    if key not in _paper_cache:
        rng = np.random.default_rng(7)
        base = np.full((h, w, 3), (232, 242, 247), np.float32)
        noise = cv2.GaussianBlur(rng.normal(0, 6, (h, w)).astype(np.float32), (0, 0), 1.2)
        _paper_cache[key] = np.clip(base + noise[:, :, None], 0, 255).astype(np.uint8)
    return _paper_cache[key]


def make_background(mode: str, frame: np.ndarray | None, poses: list[Pose], size):
    w, h = size
    if mode == "white" or (frame is None and mode not in ("black", "paper")):
        return np.full((h, w, 3), 255, np.uint8)
    if mode == "black":
        return np.zeros((h, w, 3), np.uint8)
    if mode == "paper":
        return _paper(h, w).copy()

    mask = person_mask(frame.shape, poses)
    if mode == "sketch":
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.bilateralFilter(g, 7, 40, 7)
        e = cv2.Canny(g, 60, 140)
        e[mask > 0] = 0
        e = cv2.dilate(e, np.ones((2, 2), np.uint8))
        bg = _paper(h, w).copy()
        bg[e > 0] = (150, 150, 150)
        return bg
    clean = _remove_people(frame, mask)
    if mode == "blur":
        b = cv2.GaussianBlur(clean, (0, 0), max(w, h) / 90)
        return cv2.addWeighted(b, 0.55, np.full_like(b, 255), 0.45, 0)
    if mode == "cartoon":
        s = 0.5
        small = cv2.resize(clean, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for _ in range(2):
            small = cv2.bilateralFilter(small, 9, 60, 9)
        z = small.reshape(-1, 3).astype(np.float32)
        q = (np.round(z / 40) * 40).clip(0, 255).astype(np.uint8).reshape(small.shape)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        edges = cv2.adaptiveThreshold(cv2.medianBlur(g, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 4)
        q = cv2.bitwise_and(q, q, mask=edges)
        q = cv2.addWeighted(q, 0.7, np.full_like(q, 255), 0.3, 0)
        return cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
    if mode == "original":
        return clean
    raise ValueError(f"background mode must be one of {MODES}")
