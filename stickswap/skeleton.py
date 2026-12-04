"""COCO-17 skeleton definitions and helpers to turn raw keypoints into a body 'pose'
that every character renderer understands."""
from __future__ import annotations

import numpy as np

KP_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
]
IDX = {n: i for i, n in enumerate(KP_NAMES)}

# Limb chains used by renderers (start, end) by name.
ARMS = [("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
        ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist")]
LEGS = [("l_hip", "l_knee"), ("l_knee", "l_ankle"),
        ("r_hip", "r_knee"), ("r_knee", "r_ankle")]

MIN_SCORE = 0.3


class Pose:
    """Named points (with validity) + derived points: neck, pelvis, head centre."""

    def __init__(self, kp: np.ndarray, min_score: float = MIN_SCORE):
        kp = np.asarray(kp, dtype=np.float32)
        self.kp = kp
        self.valid = kp[:, 2] >= min_score
        self.pts: dict[str, np.ndarray | None] = {}
        for n, i in IDX.items():
            self.pts[n] = kp[i, :2].copy() if self.valid[i] else None
        self._derive()

    def get(self, name):
        return self.pts.get(name)

    @staticmethod
    def _mid(a, b):
        if a is not None and b is not None:
            return (a + b) / 2
        return a if a is not None else b

    def _derive(self):
        p = self.pts
        ls, rs, lh, rh = p["l_shoulder"], p["r_shoulder"], p["l_hip"], p["r_hip"]
        neck = self._mid(ls, rs) if (ls is not None and rs is not None) else None
        pelvis = self._mid(lh, rh) if (lh is not None and rh is not None) else None

        sh_w = float(np.linalg.norm(ls - rs)) if (ls is not None and rs is not None) else 0.0
        torso = float(np.linalg.norm(neck - pelvis)) if (neck is not None and pelvis is not None) else 0.0

        # Face points
        ears = [e for e in (p["l_ear"], p["r_ear"]) if e is not None]
        eyes = [e for e in (p["l_eye"], p["r_eye"]) if e is not None]
        nose = p["nose"]
        face_pts = ears + eyes + ([nose] if nose is not None else [])

        # Body scale: prefer torso length, fall back to shoulder width / face size
        face_w = 0.0
        if len(ears) == 2:
            face_w = float(np.linalg.norm(ears[0] - ears[1]))
        elif len(eyes) == 2:
            face_w = float(np.linalg.norm(eyes[0] - eyes[1])) * 2.2
        scale = max(torso, sh_w * 1.25, face_w * 2.6)
        self.scale = scale  # roughly "torso length" in pixels
        self.head_r = max(0.24 * scale, 0.55 * face_w, 3.0)

        if face_pts:
            centre = np.mean(face_pts, axis=0)
            if ears:
                centre = np.mean(ears, axis=0)
            # move head centre slightly up from ear line
            if neck is not None:
                up = centre - neck
                n = np.linalg.norm(up)
                if n > 1e-3:
                    centre = centre + up / n * self.head_r * 0.1
            head = centre
        elif neck is not None:
            head = neck + np.array([0, -self.head_r * 1.3], np.float32)
        else:
            head = None

        if neck is None and head is not None and (ls is not None or rs is not None):
            neck = ls if ls is not None else rs
        p["neck"] = neck
        p["pelvis"] = pelvis
        p["head"] = head

        # Facing direction: -1 left, +1 right, 0 front, None = back of head
        self.facing = 0.0
        self.face_visible = nose is not None or bool(eyes)
        if head is not None and nose is not None:
            dx = (nose[0] - head[0]) / max(self.head_r, 1)
            self.facing = float(np.clip(dx * 1.6, -1, 1))

        # Direction "up" for the body (neck - pelvis), used for tilting the head
        if neck is not None and pelvis is not None:
            u = neck - pelvis
            self.up = u / (np.linalg.norm(u) + 1e-6)
        elif head is not None and neck is not None:
            u = head - neck
            self.up = u / (np.linalg.norm(u) + 1e-6)
        else:
            self.up = np.array([0, -1], np.float32)

    def is_drawable(self) -> bool:
        return self.pts["head"] is not None or self.pts["neck"] is not None

    def bbox(self):
        pts = self.kp[self.valid, :2]
        if len(pts) == 0:
            return None
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        return float(x0), float(y0), float(x1), float(y1)
