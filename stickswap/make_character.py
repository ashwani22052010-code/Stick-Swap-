"""Photo of a person -> cutout character pack (characters/packs/<name>/).

Best photo: full body, standing straight, facing camera, arms a little away from the
body (A-pose), plain background, good light. A PNG with transparent background
(e.g. phone 'lift subject' cut-out) works best of all.

Steps
  1. find body keypoints in the photo (rtmlib / mediapipe, or a --keypoints JSON)
  2. cut the person out (PNG alpha -> rembg -> GrabCut guided by the skeleton)
  3. optional cartoon look (--style toon)
  4. split pixels into body parts: torso, head, upper/lower arm, thigh, shin (left+right)
     — every pixel goes to the nearest bone, so hands stay with forearms, feet with shins
  5. save PNG parts + character.json  ->  use with  --cast "1=<name>"
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from .characters import PACKS_DIR
from .skeleton import Pose

# part key -> (from point, to point) named in Pose (head uses a computed top point)
PARTS = {
    "torso": ("neck", "pelvis"),
    "head": ("neck", "head_top"),
    "upper_arm_l": ("l_shoulder", "l_elbow"), "lower_arm_l": ("l_elbow", "l_wrist"),
    "upper_arm_r": ("r_shoulder", "r_elbow"), "lower_arm_r": ("r_elbow", "r_wrist"),
    "thigh_l": ("l_hip", "l_knee"), "shin_l": ("l_knee", "l_ankle"),
    "thigh_r": ("r_hip", "r_knee"), "shin_r": ("r_knee", "r_ankle"),
}
DEBUG_COLORS = [(66, 135, 245), (245, 66, 66), (66, 245, 135), (245, 200, 66), (200, 66, 245),
                (66, 230, 245), (245, 130, 66), (130, 245, 66), (245, 66, 180), (120, 120, 120)]


# ---------------------------------------------------------------- keypoints
def detect_keypoints(img, backend="rtmlib", device="cuda"):
    from .extract import make_backend
    model = make_backend(backend, device=device, num_poses=3)
    dets = model(img, 0)
    if not dets:
        raise RuntimeError("Photo mein koi insaan nahi mila. Full body, saaf photo try karo.")
    # biggest person
    def area(d):
        v = d[d[:, 2] >= 0.3, :2]
        return 0 if len(v) < 2 else np.prod(v.max(0) - v.min(0))
    return max(dets, key=area)


def check_pose(pose: Pose):
    need = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
            "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
    missing = [n for n in need if pose.get(n) is None]
    if pose.get("head") is None:
        missing.append("head")
    if missing:
        raise RuntimeError("Photo mein ye body parts saaf nahi dikhe: " + ", ".join(missing) +
                           ". Sir se pair tak poori body wali photo do.")


# ---------------------------------------------------------------- segmentation
def segment(img_bgra, pose: Pose, method="auto"):
    """Returns alpha mask 0..255."""
    if img_bgra.shape[2] == 4 and (img_bgra[:, :, 3] < 250).mean() > 0.05:
        return img_bgra[:, :, 3].copy()  # already cut out
    bgr = img_bgra[:, :, :3]
    if method in ("auto", "rembg"):
        try:
            from rembg import remove
            out = remove(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            return np.asarray(out)[:, :, 3].copy()
        except ImportError:
            if method == "rembg":
                raise
            print("rembg nahi mila -> GrabCut use kar raha hoon (pip install rembg se better result)")
    return grabcut_from_pose(bgr, pose)


def _skeleton_mask(shape, pose: Pose, width):
    m = np.zeros(shape[:2], np.uint8)
    for key, (a, b) in PARTS.items():
        if key == "head":
            b = "head"  # only up to head centre; the circle below covers the skull
        pa, pb = _pt(pose, a), _pt(pose, b)
        if pa is not None and pb is not None:
            cv2.line(m, tuple(map(int, pa)), tuple(map(int, pb)), 255, max(1, int(width)))
    t = _torso_quad(pose)
    if t is not None and width > 3:
        cv2.fillConvexPoly(m, t.astype(np.int32), 255)
    if pose.get("head") is not None:
        cv2.circle(m, tuple(map(int, pose.get("head"))), int(pose.head_r * (0.6 if width < 10 else 0.9)), 255, -1)
    return m


def grabcut_from_pose(bgr, pose: Pose):
    h, w = bgr.shape[:2]
    sure_fg = _skeleton_mask(bgr.shape, pose, pose.scale * 0.05)
    prob_fg = _skeleton_mask(bgr.shape, pose, pose.scale * 0.32)
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    region = cv2.dilate(prob_fg, np.ones((int(pose.scale * 0.25) | 1,) * 2, np.uint8))
    mask[region > 0] = cv2.GC_PR_BGD
    mask[prob_fg > 0] = cv2.GC_PR_FGD
    mask[sure_fg > 0] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, None, bgd, fgd, 8, cv2.GC_INIT_WITH_MASK)
    alpha0 = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    alpha0 = cv2.morphologyEx(alpha0, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask[(alpha0 == 0) & (mask != cv2.GC_FGD)] = cv2.GC_BGD
    alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # keep the blob connected to the body
    n, lab, stats, _ = cv2.connectedComponentsWithStats(alpha)
    keep = np.zeros_like(alpha)
    for i in range(1, n):
        if (sure_fg[lab == i] > 0).any():
            keep[lab == i] = 255
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # peel off a background-coloured rim: compare edge pixels with an estimate of the
    # wall behind them (inpainted from the surrounding background)
    s = 0.25
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for _ in range(3):
        ms = cv2.resize(cv2.dilate(keep, np.ones((9, 9), np.uint8)), (small.shape[1], small.shape[0]))
        bg_est = cv2.resize(cv2.inpaint(small, (ms > 0).astype(np.uint8), 7, cv2.INPAINT_TELEA), (w, h))
        diff = np.linalg.norm(bgr.astype(np.float32) - bg_est.astype(np.float32), axis=2)
        band = keep - cv2.erode(keep, np.ones((int(pose.scale * 0.04) | 1,) * 2, np.uint8))
        keep[(band > 0) & (diff < 28)] = 0
        keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(keep, (3, 3), 0)


# ---------------------------------------------------------------- style
def toonify(bgr):
    x = bgr
    for _ in range(3):
        x = cv2.bilateralFilter(x, 9, 50, 9)
    z = x.astype(np.float32)
    q = (np.round(z / 32) * 32).clip(0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(q, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.25, 0, 255)
    q = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    g = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 5)
    edges = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 5)
    return cv2.bitwise_and(q, q, mask=edges)


# ---------------------------------------------------------------- geometry
def _pt(pose: Pose, name):
    if name == "head_top":
        head, neck = pose.get("head"), pose.get("neck")
        if head is None or neck is None:
            return None
        d = head - neck
        return head + d / (np.linalg.norm(d) + 1e-6) * pose.head_r
    return pose.get(name)


def _torso_quad(pose: Pose):
    pts = [pose.get(n) for n in ("l_shoulder", "r_shoulder", "r_hip", "l_hip")]
    if any(p is None for p in pts):
        return None
    return np.array(pts, np.float32)


def _seg_dist(h, w, a, b):
    """Distance of every pixel to segment ab."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ab = b - a
    L2 = float(ab @ ab) + 1e-6
    t = np.clip(((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / L2, 0, 1)
    px, py = a[0] + t * ab[0], a[1] + t * ab[1]
    return np.sqrt((xx - px) ** 2 + (yy - py) ** 2)


def split_parts(alpha, pose: Pose):
    """Label map: index into list(PARTS) for every foreground pixel, -1 = background."""
    h, w = alpha.shape
    keys = list(PARTS)
    dists = np.full((len(keys), h, w), np.inf, np.float32)
    for i, k in enumerate(keys):
        a, b = _pt(pose, PARTS[k][0]), _pt(pose, PARTS[k][1])
        if a is None or b is None:
            continue
        d = _seg_dist(h, w, a.astype(np.float32), b.astype(np.float32))
        if k == "torso":
            d *= 0.55  # torso is wide
        elif k == "head":
            d *= 0.8
        dists[i] = d
    lab = np.argmin(dists, 0).astype(np.int32)
    # the torso quad belongs to the torso, and nothing below the neck is head
    tq = _torso_quad(pose)
    if tq is not None:
        m = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(m, tq.astype(np.int32), 1)
        lab[m > 0] = keys.index("torso")
    lab[alpha < 40] = -1
    return lab, keys


def _soft_outline(rgba, color=(30, 25, 25), px=3):
    a = rgba[:, :, 3]
    grown = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2))
    out = np.zeros_like(rgba)
    out[:, :, :3] = color
    out[:, :, 3] = grown
    fa = a.astype(np.float32)[:, :, None] / 255
    out[:, :, :3] = (rgba[:, :, :3] * fa + out[:, :, :3] * (1 - fa)).astype(np.uint8)
    return out


# ---------------------------------------------------------------- main
def make_character(photo, name, keypoints=None, backend="rtmlib", device="cuda", seg="auto",
                   style="real", outline=None, out_dir=None, max_side=1400):
    img = cv2.imread(photo, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(photo)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    if keypoints is not None:
        kp = np.asarray(json.load(open(keypoints)) if isinstance(keypoints, str) else keypoints, np.float32)
        if s < 1:
            kp[:, :2] *= s
    else:
        # detector sees the person on white if the photo is already cut out
        bgr = img[:, :, :3].copy()
        if (img[:, :, 3] < 250).mean() > 0.05:
            a = img[:, :, 3:4].astype(np.float32) / 255
            bgr = (bgr * a + 255 * (1 - a)).astype(np.uint8)
        kp = detect_keypoints(bgr, backend, device)
    pose = Pose(kp)
    check_pose(pose)

    alpha = segment(img, pose, seg)
    color = img[:, :, :3]
    if style == "toon":
        color = toonify(color)
        outline = 4 if outline is None else outline
    outline = outline or 0

    lab, keys = split_parts(alpha, pose)
    out_dir = out_dir or os.path.join(PACKS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    parts_cfg = {}
    pad = int(max(6, pose.scale * 0.06))
    for i, k in enumerate(keys):
        m = (lab == i).astype(np.uint8) * 255
        if not m.any():
            continue
        # small overlap into neighbours so joints have no gaps
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad | 1, pad | 1)))
        m = cv2.min(m, alpha)
        ys, xs = np.nonzero(m)
        x0, x1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad + 1)
        y0, y1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad + 1)
        rgba = np.dstack([color[y0:y1, x0:x1], m[y0:y1, x0:x1]])
        if outline:
            rgba = _soft_outline(rgba, px=outline)
        fn = f"{k}.png"
        cv2.imwrite(os.path.join(out_dir, fn), rgba)
        a, b = _pt(pose, PARTS[k][0]), _pt(pose, PARTS[k][1])
        parts_cfg[k] = {"img": fn, "from": [round(float(a[0] - x0), 2), round(float(a[1] - y0), 2)],
                        "to": [round(float(b[0] - x0), 2), round(float(b[1] - y0), 2)]}
    cfg = {
        "name": name, "source": os.path.basename(photo), "style": style,
        "ref_torso": round(float(pose.scale), 2),
        "parts": parts_cfg,
        "order": ["thigh", "shin", "torso", "upper_arm", "lower_arm", "head"],
    }
    with open(os.path.join(out_dir, "character.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    # debug preview: which pixel went to which part
    dbg = np.full((*lab.shape, 3), 255, np.uint8)
    for i in range(len(keys)):
        dbg[lab == i] = DEBUG_COLORS[i % len(DEBUG_COLORS)]
    dbg = cv2.addWeighted(dbg, 0.55, img[:, :, :3], 0.45, 0)
    cv2.imwrite(os.path.join(out_dir, "_parts_preview.jpg"), dbg)
    print(f"Character '{name}' ready: {out_dir}  (use: --cast \"1={name}\")")
    return out_dir
