"""Characters: anything that can be drawn from a Pose.

Built-in procedural characters need no image files. Cutout characters are folders
under characters/packs/<name>/ with PNG body parts + character.json, so any new
character (cartoon, mascot, your own design) can be added without touching code.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from .skeleton import ARMS, LEGS, Pose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKS_DIR = os.path.join(ROOT, "characters", "packs")
AA = cv2.LINE_AA
SHIFT = 4  # sub-pixel precision for smoother lines
SF = 1 << SHIFT


def _p(pt):
    return (int(round(pt[0] * SF)), int(round(pt[1] * SF)))


def _line(img, a, b, color, th):
    cv2.line(img, _p(a), _p(b), color, max(1, int(round(th))), AA, SHIFT)


def _circle(img, c, r, color, th=-1):
    cv2.circle(img, _p(c), int(round(r * SF)), color, th if th < 0 else max(1, int(round(th))), AA, SHIFT)


def _hex(c):
    if isinstance(c, (list, tuple)):
        return tuple(int(v) for v in c)
    c = c.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return (b, g, r)


def _limbs(pose: Pose, pairs):
    for a, b in pairs:
        pa, pb = pose.get(a), pose.get(b)
        if pa is not None and pb is not None:
            yield pa, pb


def _spine(pose: Pose):
    """neck->pelvis; if hips not visible (close-up), extend down off the frame."""
    neck, pelvis = pose.get("neck"), pose.get("pelvis")
    if neck is None:
        return None
    if pelvis is None:
        pelvis = neck - pose.up * pose.scale
    return neck, pelvis


def _shoulder_links(pose: Pose):
    neck = pose.get("neck")
    for s in ("l_shoulder", "r_shoulder"):
        if neck is not None and pose.get(s) is not None:
            yield neck, pose.get(s)


def _hip_links(pose: Pose):
    pel = pose.get("pelvis")
    for h in ("l_hip", "r_hip"):
        if pel is not None and pose.get(h) is not None:
            yield pel, pose.get(h)


class Character:
    name = "base"

    def draw(self, img: np.ndarray, pose: Pose):
        raise NotImplementedError


class StickCharacter(Character):
    """Classic stick figure: round head, single-line limbs."""

    def __init__(self, name="stick", color="#111111", head_fill="#ffffff", thickness=0.055,
                 eyes=True, mouth=True, accessory=None, accent="#e63946"):
        self.name = name
        self.color, self.head_fill = _hex(color), _hex(head_fill) if head_fill else None
        self.t, self.eyes, self.mouth = thickness, eyes, mouth
        self.accessory, self.accent = accessory, _hex(accent)

    def draw(self, img, pose):
        th = max(2.0, pose.scale * self.t)
        segs = list(_limbs(pose, LEGS))
        sp = _spine(pose)
        if sp:
            segs.append(sp)
        # stick figures join arms at the neck, legs at the pelvis
        segs += list(_limbs(pose, ARMS)) + list(_shoulder_links(pose)) + list(_hip_links(pose))
        for a, b in segs:
            _line(img, a, b, self.color, th)
        draw_head(img, pose, self.color, self.head_fill, th, self.eyes, self.mouth,
                  self.accessory, self.accent)


class CapsuleCharacter(Character):
    """Chunky cartoon body: thick rounded limbs with a dark outline, filled torso."""

    def __init__(self, name="blob", fill="#4c8bf5", outline="#1b1f3b", limb=0.16, skin="#ffd8b1",
                 eyes=True, mouth=True, accessory=None, accent="#e63946", square_head=False):
        self.name = name
        self.fill, self.outline, self.skin = _hex(fill), _hex(outline), _hex(skin)
        self.limb, self.eyes, self.mouth = limb, eyes, mouth
        self.accessory, self.accent, self.square = accessory, _hex(accent), square_head

    def _torso_poly(self, pose):
        names = ["l_shoulder", "r_shoulder", "r_hip", "l_hip"]
        pts = [pose.get(n) for n in names]
        if pts[0] is None or pts[1] is None:
            return None
        if pts[2] is None or pts[3] is None:
            down = -pose.up * pose.scale
            pts[3], pts[2] = pts[0] + down, pts[1] + down
        return np.array([_p(p) for p in pts], np.int32)

    def draw(self, img, pose):
        w = max(4.0, pose.scale * self.limb)
        o = max(2.0, w * 0.18)
        legs, arms = list(_limbs(pose, LEGS)), list(_limbs(pose, ARMS))
        torso = self._torso_poly(pose)
        layers = [legs, None, arms]  # None = torso layer
        for layer in layers:
            if layer is None:
                if torso is not None:
                    cv2.fillPoly(img, [torso], self.outline, AA, SHIFT)
                    cv2.polylines(img, [torso], True, self.outline, int(w + 2 * o), AA, SHIFT)
                    cv2.polylines(img, [torso], True, self.fill, int(w), AA, SHIFT)
                    cv2.fillPoly(img, [torso], self.fill, AA, SHIFT)
                continue
            for a, b in layer:
                _line(img, a, b, self.outline, w + 2 * o)
            for a, b in layer:
                _line(img, a, b, self.fill, w)
        for hand in ("l_wrist", "r_wrist"):
            p = pose.get(hand)
            if p is not None:
                _circle(img, p, w * 0.62 + o, self.outline)
                _circle(img, p, w * 0.62, self.skin)
        draw_head(img, pose, self.outline, self.skin, o, self.eyes, self.mouth,
                  self.accessory, self.accent, square=self.square)


class RobotCharacter(CapsuleCharacter):
    """Boxy robot: rectangular limbs, square head, antenna, glowing eyes."""

    def __init__(self, name="robot", fill="#9aa5b1", outline="#2b2f36", limb=0.15, eye="#29e7ff"):
        super().__init__(name, fill, outline, limb, skin=fill, square_head=True)
        self.eye = _hex(eye)

    def _box(self, img, a, b, w):
        d = b - a
        n = np.linalg.norm(d)
        if n < 1e-3:
            return
        u = d / n
        v = np.array([-u[1], u[0]]) * w / 2
        poly = np.array([_p(a + v), _p(b + v), _p(b - v), _p(a - v)], np.int32)
        cv2.fillPoly(img, [poly], self.fill, AA, SHIFT)
        cv2.polylines(img, [poly], True, self.outline, max(2, int(w * 0.15)), AA, SHIFT)

    def draw(self, img, pose):
        w = max(4.0, pose.scale * self.limb)
        for a, b in _limbs(pose, LEGS):
            self._box(img, a, b, w)
        torso = self._torso_poly(pose)
        if torso is not None:
            cv2.fillPoly(img, [torso], self.fill, AA, SHIFT)
            cv2.polylines(img, [torso], True, self.outline, max(2, int(w * 0.18)), AA, SHIFT)
        for a, b in _limbs(pose, ARMS):
            self._box(img, a, b, w * 0.85)
            _circle(img, a, w * 0.45, self.outline)
        head = pose.get("head")
        if head is None:
            return
        r = pose.head_r
        up = pose.up
        # antenna
        tip = head + up * r * 1.8
        _line(img, head + up * r, tip, self.outline, max(2, r * 0.12))
        _circle(img, tip, r * 0.2, self.eye)
        draw_head(img, pose, self.outline, self.fill, max(2, w * 0.18), eyes=False, mouth=False, square=True)
        if pose.face_visible:
            side = np.array([-up[1], up[0]])  # screen-right for an upright body
            off = side * pose.facing * r * 0.35
            for s in (-1, 1):
                e = head + side * s * r * 0.4 + off + up * r * 0.1
                _circle(img, e, r * 0.17, self.eye)
            _line(img, head - up * r * 0.45 + off - side * r * 0.3,
                  head - up * r * 0.45 + off + side * r * 0.3, self.outline, max(2, r * 0.1))


def draw_head(img, pose, outline, fill, th, eyes=True, mouth=True, accessory=None, accent=(70, 57, 230),
              square=False):
    head = pose.get("head")
    if head is None:
        return
    r = pose.head_r
    up = pose.up
    side = np.array([-up[1], up[0]])  # screen-right for an upright body
    if square:
        c = head
        corners = [c + (side * sx + up * sy) * r for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        poly = np.array([_p(p) for p in corners], np.int32)
        if fill is not None:
            cv2.fillPoly(img, [poly], fill, AA, SHIFT)
        cv2.polylines(img, [poly], True, outline, max(1, int(th)), AA, SHIFT)
    else:
        if fill is not None:
            _circle(img, head, r, fill)
        _circle(img, head, r, outline, th)
    if accessory == "headband":
        a, b = head + up * r * 0.35 - side * r, head + up * r * 0.35 + side * r
        _line(img, a, b, accent, r * 0.28)
        tail = head + up * r * 0.35 - side * np.sign(pose.facing or 1) * r * 1.6
        _line(img, head + up * r * 0.35 - side * np.sign(pose.facing or 1) * r, tail, accent, r * 0.18)
    elif accessory == "cap":
        brim_dir = side * (np.sign(pose.facing) if pose.facing else 0)
        top = head + up * r * 0.25
        pts = [top - side * r * 1.0, top + side * r * 1.0]
        _line(img, pts[0], pts[1], accent, r * 0.3)
        _circle(img, head + up * r * 0.55, r * 0.75, accent)
        if pose.facing:
            _line(img, top, top + brim_dir * r * 1.5, accent, r * 0.22)
    if not pose.face_visible:
        return
    off = side * pose.facing * r * 0.4
    if eyes:
        er = max(1.5, r * 0.11)
        for s in (-1, 1):
            if abs(pose.facing) > 0.65 and s == -np.sign(pose.facing):
                continue  # far eye hidden in side view
            _circle(img, head + side * s * r * 0.33 + off + up * r * 0.12, er, outline)
    if mouth:
        m = head - up * r * 0.38 + off * 1.1
        a, b = m - side * r * 0.25, m + side * r * 0.25
        _line(img, a, b, outline, max(1.5, r * 0.08))


class CutoutCharacter(Character):
    """PNG body-part character. character.json:
    {
      "name": "...",
      "ref_torso": 200,                    # torso length (px) the art is drawn for
      "parts": {
        "torso":     {"img": "torso.png", "from": [x,y], "to": [x,y]},   # neck -> pelvis
        "head":      {...},                                              # neck -> top of head
        "upper_arm": {...}, "lower_arm": {...}, "thigh": {...}, "shin": {...},
        "upper_arm_r": {...}  (optional right-side overrides)
      },
      "order": ["thigh","shin","torso","upper_arm","lower_arm","head"]
    }
    'from'/'to' are pixel anchor points in the PNG lying on the bone axis.
    """

    BONES = {
        "upper_arm": [("l_shoulder", "l_elbow"), ("r_shoulder", "r_elbow")],
        "lower_arm": [("l_elbow", "l_wrist"), ("r_elbow", "r_wrist")],
        "thigh": [("l_hip", "l_knee"), ("r_hip", "r_knee")],
        "shin": [("l_knee", "l_ankle"), ("r_knee", "r_ankle")],
    }

    def __init__(self, pack_dir):
        with open(os.path.join(pack_dir, "character.json")) as fh:
            cfg = json.load(fh)
        self.name = cfg.get("name", os.path.basename(pack_dir))
        self.ref = float(cfg.get("ref_torso", 200))
        self.order = cfg.get("order", ["thigh", "shin", "torso", "upper_arm", "lower_arm", "head"])
        self.parts = {}
        for key, p in cfg["parts"].items():
            im = cv2.imread(os.path.join(pack_dir, p["img"]), cv2.IMREAD_UNCHANGED)
            if im is None:
                raise FileNotFoundError(p["img"])
            if im.shape[2] == 3:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
            self.parts[key] = (im, np.float32(p["from"]), np.float32(p["to"]))

    def _paste(self, img, part, A, B, perp_scale):
        im, f, t = part
        d_img = t - f
        L = np.linalg.norm(d_img)
        D = B - A
        Ld = np.linalg.norm(D)
        if L < 1e-3 or Ld < 1e-3:
            return
        u, U = d_img / L, D / Ld
        v, V = np.array([-u[1], u[0]]), np.array([-U[1], U[0]])
        src = np.float32([f, t, f + v * 100])
        dst = np.float32([A, B, A + V * 100 * perp_scale])
        M = cv2.getAffineTransform(src, dst)
        h, w = im.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        cd = cv2.transform(corners[None], M)[0]
        H, W = img.shape[:2]
        x0, y0 = np.floor(cd.min(0)).astype(int)
        x1, y1 = np.ceil(cd.max(0)).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return
        M2 = M.copy()
        M2[:, 2] -= (x0, y0)
        warped = cv2.warpAffine(im, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = warped[:, :, 3:4].astype(np.float32) / 255.0
        roi = img[y0:y1, x0:x1]
        roi[:] = (warped[:, :, :3] * a + roi * (1 - a)).astype(np.uint8)

    def draw(self, img, pose):
        k = pose.scale / self.ref
        for key in self.order:
            if key == "torso":
                sp = _spine(pose)
                if sp and "torso" in self.parts:
                    self._paste(img, self.parts["torso"], sp[0], sp[1], k)
            elif key == "head":
                head, neck = pose.get("head"), pose.get("neck")
                if head is not None and "head" in self.parts:
                    if neck is None:
                        neck = head - pose.up * pose.head_r * 1.3
                    top = head + (head - neck) / (np.linalg.norm(head - neck) + 1e-6) * pose.head_r
                    part = self.parts.get("head_side") if abs(pose.facing) > 0.6 else None
                    part = part or self.parts["head"]
                    if pose.facing < -0.6 and "head_side" in self.parts:
                        im, f, t = part  # mirror for facing left
                        w = im.shape[1]
                        part = (im[:, ::-1].copy(), np.float32([w - f[0], f[1]]), np.float32([w - t[0], t[1]]))
                    self._paste(img, part, neck, top, k)
            elif key in self.BONES:
                for side, (a, b) in zip("lr", self.BONES[key]):
                    pa, pb = pose.get(a), pose.get(b)
                    part = self.parts.get(f"{key}_{side}") or self.parts.get(key)
                    if pa is not None and pb is not None and part is not None:
                        self._paste(img, part, pa, pb, k)


BUILTINS = {
    "stick": lambda: StickCharacter("stick"),
    "stick_white": lambda: StickCharacter("stick_white", color="#f5f5f5", head_fill="#1a1a1a"),
    "stick_red": lambda: StickCharacter("stick_red", color="#d62828", head_fill="#ffffff"),
    "stick_ninja": lambda: StickCharacter("stick_ninja", accessory="headband"),
    "stick_cap": lambda: StickCharacter("stick_cap", accessory="cap", accent="#2a6fdb"),
    "blob": lambda: CapsuleCharacter("blob"),
    "blob_green": lambda: CapsuleCharacter("blob_green", fill="#3fb950", accessory="cap", accent="#f4a261"),
    "ninja": lambda: CapsuleCharacter("ninja", fill="#222222", outline="#000000", skin="#222222",
                                      accessory="headband"),
    "robot": lambda: RobotCharacter("robot"),
}


def list_characters():
    names = list(BUILTINS)
    if os.path.isdir(PACKS_DIR):
        names += sorted(d for d in os.listdir(PACKS_DIR)
                        if os.path.exists(os.path.join(PACKS_DIR, d, "character.json")))
    return names


def load_character(name: str) -> Character:
    if name in BUILTINS:
        return BUILTINS[name]()
    for d in (os.path.join(PACKS_DIR, name), name):
        if os.path.exists(os.path.join(d, "character.json")):
            return CutoutCharacter(d)
    raise ValueError(f"Unknown character '{name}'. Available: {', '.join(list_characters())}")
