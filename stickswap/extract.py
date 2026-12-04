"""Step 1: real video -> poses.json (every person, every frame, tracked IDs, smoothed).

Backends
  rtmlib     (default) RTMDet + RTMPose via ONNX. Multi-person, robust, GPU on Colab.
  mediapipe  Fallback. Lighter, okay for 1-2 people.
"""
from __future__ import annotations

import json
import os
import urllib.request

import cv2
import numpy as np

from .smooth import smooth_track
from .track import SceneDetector, Tracker

# MediaPipe 33 landmarks -> COCO 17
MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
MP_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")


class RTMBackend:
    def __init__(self, device="cuda", mode="balanced"):
        from rtmlib import Body  # pip install rtmlib onnxruntime-gpu
        if device == "cuda":
            import onnxruntime as ort
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                print("GPU not available for onnxruntime -> using CPU (slower)")
                device = "cpu"
        self.model = Body(mode=mode, to_openpose=False, backend="onnxruntime", device=device)

    def __call__(self, frame, ts_ms):
        kps, scores = self.model(frame)
        if kps is None or len(kps) == 0:
            return []
        kps = np.asarray(kps, np.float32).reshape(-1, 17, 2)
        scores = np.asarray(scores, np.float32).reshape(-1, 17)
        return [np.concatenate([k, s[:, None]], 1) for k, s in zip(kps, scores)]


class MediaPipeBackend:
    def __init__(self, num_poses=4, model_path=None):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        if model_path is None:
            cache = os.path.expanduser("~/.cache/stickswap")
            os.makedirs(cache, exist_ok=True)
            model_path = os.path.join(cache, "pose_landmarker_heavy.task")
            if not os.path.exists(model_path):
                print("Downloading MediaPipe pose model...")
                urllib.request.urlretrieve(MP_MODEL_URL, model_path)
        opts = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_poses=num_poses,
            min_pose_detection_confidence=0.4, min_tracking_confidence=0.4)
        self.mp = mp
        self.det = vision.PoseLandmarker.create_from_options(opts)

    def __call__(self, frame, ts_ms):
        h, w = frame.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = self.det.detect_for_video(img, int(ts_ms))
        out = []
        for lms in res.pose_landmarks or []:
            k = np.zeros((17, 3), np.float32)
            for ci, mi in enumerate(MP_TO_COCO):
                lm = lms[mi]
                inside = 0 <= lm.x <= 1 and 0 <= lm.y <= 1
                k[ci] = (lm.x * w, lm.y * h, (lm.visibility or 0) * (1.0 if inside else 0.3))
            out.append(k)
        return out


def make_backend(name, device="cuda", **kw):
    if name == "rtmlib":
        return RTMBackend(device=device, mode=kw.get("mode", "balanced"))
    if name == "mediapipe":
        return MediaPipeBackend(num_poses=kw.get("num_poses", 4))
    raise ValueError(f"unknown backend {name}")


def _good(det, min_mean=0.35, min_pts=5):
    s = det[:, 2]
    v = s >= 0.3
    return v.sum() >= min_pts and s[v].mean() >= min_mean


def extract(video_path: str, out_json: str, backend="rtmlib", device="cuda",
            max_side=1280, smooth_strength=1.0, cut_threshold=0.55,
            progress=True, **kw) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    s = min(1.0, max_side / max(W, H))

    model = make_backend(backend, device=device, **kw)
    scenes, tracker = SceneDetector(cut_threshold), Tracker()
    tracks: dict[int, dict[int, np.ndarray]] = {}
    scene_of: list[int] = []
    scene_starts = [0]
    scene = 0
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        if scenes(cv2.resize(small, (160, 90))) and f > 0:
            scene += 1
            scene_starts.append(f)
            tracker.scene_cut()
        scene_of.append(scene)
        dets = [d for d in model(small, f * 1000.0 / fps) if _good(d)]
        for d in dets:
            d[:, :2] /= s
        for tid, kp in tracker.update(frame, dets):
            tracks.setdefault(tid, {})[f] = kp
        f += 1
        if progress and f % 50 == 0:
            print(f"  frame {f}/{total}  people tracked so far: {len(tracks)}", flush=True)
    cap.release()

    # drop flicker tracks (seen for < 0.4 s)
    tracks = {t: v for t, v in tracks.items() if len(v) >= max(4, int(fps * 0.4))}
    smoothed = {t: smooth_track(v, fps, scene_of, strength=smooth_strength) for t, v in tracks.items()}

    frames = [{"people": []} for _ in range(f)]
    for tid in sorted(smoothed):
        for fi, kp in smoothed[tid].items():
            if fi < f:
                frames[fi]["people"].append({"id": tid, "kp": np.round(kp, 2).tolist()})

    data = {
        "format": "stickswap-poses-v1",
        "keypoints": "coco17",
        "video": {"path": os.path.abspath(video_path), "fps": fps, "width": W, "height": H, "frames": f},
        "scenes": scene_starts,
        "people": {str(t): {"frames": len(v), "first": min(v)} for t, v in smoothed.items()},
        "frames": frames,
    }
    with open(out_json, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    if progress:
        print(f"Saved {out_json}: {f} frames, {len(scene_starts)} scenes, people: {sorted(smoothed)}")
    return data
