"""Step 2: poses.json (+ original video) -> stick / character video with original audio.

Casting: every tracked person has an ID. Give each ID any character:
    cast = {1: "stick", 2: "robot", 3: "my_pack"}   default for the rest: "stick"
    hide = {4}    # remove a person completely
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from .background import make_background
from .characters import load_character
from .skeleton import Pose


def parse_cast(text: str | None) -> dict[int, str]:
    """'1=robot,2=blob' -> {1: 'robot', 2: 'blob'}"""
    cast = {}
    if not text:
        return cast
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=", 1)
        cast[int(k)] = v.strip()
    return cast


def mux_audio(silent_video: str, audio_src: str | None, out_path: str, crf=20):
    ff = shutil.which("ffmpeg")
    if ff is None:
        shutil.move(silent_video, out_path)
        print("ffmpeg not found: saved without audio")
        return
    cmd = [ff, "-y", "-loglevel", "error", "-i", silent_video]
    if audio_src:
        cmd += ["-i", audio_src, "-map", "0:v:0", "-map", "1:a:0?"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]
    if audio_src:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [out_path]
    subprocess.run(cmd, check=True)


def render(poses_json: str, out_path: str, video_path: str | None = None, background="white",
           cast: dict[int, str] | None = None, default="stick", hide=None,
           start=0, end=None, out_width=None, progress=True):
    with open(poses_json) as fh:
        data = json.load(fh)
    meta = data["video"]
    fps, W, H = meta["fps"], meta["width"], meta["height"]
    video_path = video_path or meta.get("path")
    needs_video = background in ("sketch", "blur", "cartoon", "original")
    cap = None
    if video_path and os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    elif needs_video:
        print(f"Original video not found -> background '{background}' replaced with 'white'")
        background = "white"

    cast = cast or {}
    hide = set(hide or [])
    chars = {}

    def char_for(pid):
        name = cast.get(pid, default)
        if name not in chars:
            chars[name] = load_character(name)
        return chars[name]

    scale = 1.0
    if out_width and out_width != W:
        scale = out_width / W
    ow, oh = int(round(W * scale)) // 2 * 2, int(round(H * scale)) // 2 * 2

    frames = data["frames"]
    end = len(frames) if end is None else min(end, len(frames))
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    for i in range(start, end):
        frame = None
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                frame = None
        people = [p for p in frames[i]["people"] if p["id"] not in hide]
        poses = [(p["id"], Pose(np.asarray(p["kp"], np.float32))) for p in people]
        # background is built at source resolution (mask coords), then resized
        # hidden people must vanish from the background too
        hidden = [Pose(np.asarray(p["kp"], np.float32)) for p in frames[i]["people"] if p["id"] in hide]
        bg = make_background(background, frame if needs_video else None,
                             [ps for _, ps in poses] + hidden, (W, H))
        canvas = bg if scale == 1.0 else cv2.resize(bg, (ow, oh), interpolation=cv2.INTER_AREA)
        # draw back-to-front: smaller (farther) people first
        for pid, ps in sorted(poses, key=lambda t: t[1].scale):
            if not ps.is_drawable():
                continue
            if scale != 1.0:
                ps = Pose(np.concatenate([ps.kp[:, :2] * scale, ps.kp[:, 2:]], 1))
            char_for(pid).draw(canvas, ps)
        writer.write(canvas)
        if progress and (i - start) % 100 == 0:
            print(f"  rendered {i - start}/{end - start}", flush=True)
    writer.release()
    if cap is not None:
        cap.release()

    audio = video_path if (video_path and os.path.exists(video_path)) else None
    if audio and (start or end != len(frames)):
        # trim audio to the same range
        trimmed = tempfile.NamedTemporaryFile(suffix=".m4a", delete=False).name
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start / fps), "-i", audio,
                        "-t", str((end - start) / fps), "-vn", "-c:a", "aac", trimmed], check=False)
        audio = trimmed if os.path.getsize(trimmed) > 0 else None
    mux_audio(tmp, audio, out_path)
    if os.path.exists(tmp):
        os.remove(tmp)
    if progress:
        print(f"Saved {out_path}")
    return out_path


def preview_ids(poses_json: str, out_png: str, video_path: str | None = None, max_people=12):
    """Contact sheet: one crop per person ID so you know who to cast as what."""
    with open(poses_json) as fh:
        data = json.load(fh)
    video_path = video_path or data["video"].get("path")
    cap = cv2.VideoCapture(video_path) if video_path and os.path.exists(video_path) else None
    best = {}  # id -> (score, frame_idx, kp)
    for i, fr in enumerate(data["frames"]):
        for p in fr["people"]:
            kp = np.asarray(p["kp"], np.float32)
            s = float((kp[:, 2] >= 0.3).sum()) + Pose(kp).scale / 1000
            if p["id"] not in best or s > best[p["id"]][0]:
                best[p["id"]] = (s, i, kp)
    ids = sorted(best)[:max_people]
    tiles = []
    for pid in ids:
        _, fi, kp = best[pid]
        frame = None
        if cap is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            frame = frame if ok else None
        if frame is None:
            frame = np.full((data["video"]["height"], data["video"]["width"], 3), 255, np.uint8)
            load_character("stick").draw(frame, Pose(kp))
        v = kp[:, 2] >= 0.3
        x0, y0 = kp[v, :2].min(0)
        x1, y1 = kp[v, :2].max(0)
        pad = max(x1 - x0, y1 - y0) * 0.35 + 20
        h, w = frame.shape[:2]
        crop = frame[int(max(0, y0 - pad)):int(min(h, y1 + pad)), int(max(0, x0 - pad)):int(min(w, x1 + pad))]
        crop = cv2.resize(crop, (240, 320)) if crop.size else np.full((320, 240, 3), 200, np.uint8)
        cv2.rectangle(crop, (0, 0), (240, 44), (0, 0, 0), -1)
        cv2.putText(crop, f"ID {pid}  @{fi / data['video']['fps']:.1f}s", (8, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(crop)
    if not tiles:
        raise RuntimeError("No people found in poses file")
    cols = min(4, len(tiles))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(out_png, np.vstack(rows))
    return out_png
