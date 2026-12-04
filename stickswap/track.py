"""Scene-cut detection and multi-person tracking with a light appearance re-ID,
so 'Person 1' stays 'Person 1' across the whole video (important for character switching)."""
from __future__ import annotations

import cv2
import numpy as np

from .skeleton import IDX, MIN_SCORE


class SceneDetector:
    """Flags a hard cut when the colour histogram changes sharply between frames."""

    def __init__(self, threshold: float = 0.55):
        self.threshold = threshold
        self.prev = None

    def __call__(self, frame_small: np.ndarray) -> bool:
        hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256])
        cv2.normalize(h, h)
        cut = False
        if self.prev is not None:
            corr = cv2.compareHist(self.prev, h, cv2.HISTCMP_CORREL)
            cut = corr < self.threshold
        self.prev = h
        return cut


def kp_box(kp: np.ndarray, min_score=MIN_SCORE):
    v = kp[:, 2] >= min_score
    if v.sum() < 2:
        return None
    pts = kp[v, :2]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    # pad: keypoints sit inside the body
    pw, ph = (x1 - x0) * 0.15 + 5, (y1 - y0) * 0.1 + 5
    return np.array([x0 - pw, y0 - ph, x1 + pw, y1 + ph], np.float32)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def torso_hist(frame: np.ndarray, kp: np.ndarray):
    """Clothing colour signature from the shoulder-hip area (or upper body box)."""
    pts = [kp[IDX[n], :2] for n in ("l_shoulder", "r_shoulder", "l_hip", "r_hip")
           if kp[IDX[n], 2] >= MIN_SCORE]
    if len(pts) < 2:
        return None
    pts = np.array(pts)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    if len(pts) == 2:  # only shoulders: take a box below them
        y1 = y0 + (x1 - x0) * 1.2
    h, w = frame.shape[:2]
    x0, x1 = int(max(0, x0)), int(min(w, x1))
    y0, y1 = int(max(0, y0)), int(min(h, y1))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


class Tracker:
    def __init__(self, max_missing: int = 15, reid_threshold: float = 0.75):
        self.tracks: dict[int, dict] = {}   # active
        self.gallery: dict[int, np.ndarray] = {}  # id -> appearance (all ever seen)
        self.next_id = 1
        self.max_missing = max_missing
        self.reid_threshold = reid_threshold

    def scene_cut(self):
        # positions mean nothing after a cut; keep only appearances for re-ID
        self.tracks.clear()

    def _new_id(self, hist):
        if hist is not None:
            best, best_id = -1.0, None
            active = set(self.tracks)
            for tid, g in self.gallery.items():
                if tid in active:
                    continue
                c = cv2.compareHist(g, hist, cv2.HISTCMP_CORREL)
                if c > best:
                    best, best_id = c, tid
            if best_id is not None and best >= self.reid_threshold:
                return best_id
        tid = self.next_id
        self.next_id += 1
        return tid

    def update(self, frame: np.ndarray, dets: list[np.ndarray]) -> list[tuple[int, np.ndarray]]:
        boxes = [kp_box(d) for d in dets]
        cand = []
        for ti, t in self.tracks.items():
            for di, b in enumerate(boxes):
                if b is None:
                    continue
                o = iou(t["box"], b)
                tc = (t["box"][:2] + t["box"][2:]) / 2
                dc = (b[:2] + b[2:]) / 2
                diag = np.linalg.norm(t["box"][2:] - t["box"][:2]) + 1e-6
                dist = np.linalg.norm(tc - dc) / diag
                if o > 0.05 or dist < 0.6:
                    cand.append((o - 0.5 * dist, ti, di))
        cand.sort(reverse=True)
        used_t, used_d, out = set(), set(), []
        for _, ti, di in cand:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            out.append((ti, di))

        result = []
        for ti, di in out:
            t = self.tracks[ti]
            t["box"], t["missing"] = boxes[di], 0
            result.append((ti, dets[di]))
            self._update_gallery(ti, frame, dets[di])
        for di, b in enumerate(boxes):
            if di in used_d or b is None:
                continue
            hist = torso_hist(frame, dets[di])
            tid = self._new_id(hist)
            self.tracks[tid] = {"box": b, "missing": 0}
            result.append((tid, dets[di]))
            self._update_gallery(tid, frame, dets[di], hist)
        for ti in list(self.tracks):
            if ti not in used_t and all(ti != r[0] for r in result):
                self.tracks[ti]["missing"] += 1
                if self.tracks[ti]["missing"] > self.max_missing:
                    del self.tracks[ti]
        return result

    def _update_gallery(self, tid, frame, kp, hist=None):
        if hist is None:
            hist = torso_hist(frame, kp)
        if hist is None:
            return
        g = self.gallery.get(tid)
        self.gallery[tid] = hist if g is None else (0.9 * g + 0.1 * hist).astype(np.float32)
