"""End-to-end test without any AI model: a synthetic video of 2 'people' + a fake pose
backend that returns noisy keypoints. Checks tracking IDs, scene cuts, smoothing, every
background mode and character, and audio muxing."""
import math
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stickswap import extract as ex  # noqa: E402
from stickswap.background import MODES  # noqa: E402
from stickswap.characters import list_characters  # noqa: E402
from stickswap.render import preview_ids, render  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out")
W, H, FPS, N = 640, 360, 25, 100
CUT = 50


def body(cx, gy, hgt, t, wave=False, turn=0.0):
    """COCO17 keypoints for a walking figure. gy = ground y, hgt = body height."""
    s = hgt / 7.0
    sw = math.sin(t * 5)
    hip_y = gy - 3.6 * s
    neck = np.array([cx, gy - 6.0 * s])
    head = np.array([cx, gy - 6.6 * s])
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    k[0, :2] = head + [turn * s * 0.5, 0]
    k[1, :2] = head + [-0.25 * s + turn * s * 0.4, -0.15 * s]
    k[2, :2] = head + [0.25 * s + turn * s * 0.4, -0.15 * s]
    k[3, :2] = head + [-0.5 * s, 0]
    k[4, :2] = head + [0.5 * s, 0]
    k[5, :2] = neck + [-0.9 * s, 0]
    k[6, :2] = neck + [0.9 * s, 0]
    k[7, :2] = k[5, :2] + [-0.3 * s + 0.6 * s * sw, 1.3 * s]
    k[9, :2] = k[7, :2] + [0.2 * s * sw, 1.2 * s]
    if wave:
        k[8, :2] = k[6, :2] + [0.9 * s, -0.8 * s]
        k[10, :2] = k[8, :2] + [0.4 * s * math.sin(t * 12), -1.1 * s]
    else:
        k[8, :2] = k[6, :2] + [0.3 * s - 0.6 * s * sw, 1.3 * s]
        k[10, :2] = k[8, :2] + [-0.2 * s * sw, 1.2 * s]
    k[11, :2] = [cx - 0.55 * s, hip_y]
    k[12, :2] = [cx + 0.55 * s, hip_y]
    k[13, :2] = k[11, :2] + [0.7 * s * sw, 1.8 * s]
    k[14, :2] = k[12, :2] + [-0.7 * s * sw, 1.8 * s]
    k[15, :2] = k[13, :2] + [0.2 * s * sw, 1.8 * s]
    k[16, :2] = k[14, :2] + [-0.2 * s * sw, 1.8 * s]
    return k


def gt(f):
    t = f / FPS
    if f < CUT:   # scene A: two people walking towards each other
        return [("A", body(120 + f * 3, 330, 250, t, turn=0.6), (40, 40, 200)),
                ("B", body(520 - f * 2, 320, 220, t + 1, wave=True, turn=-0.6), (200, 120, 30))]
    # scene B (after cut): same two people, swapped sides, B close to camera
    return [("B", body(180, 400, 380, t + 1, wave=True), (200, 120, 30)),
            ("A", body(470, 340, 260, t, turn=-0.5), (40, 40, 200))]


def make_video(path):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in range(N):
        img = np.zeros((H, W, 3), np.uint8)
        if f < CUT:
            img[:] = (210, 230, 200)
            cv2.rectangle(img, (0, 300), (W, H), (90, 140, 90), -1)
            cv2.rectangle(img, (420, 80), (600, 300), (60, 90, 160), -1)  # house
        else:
            img[:] = (90, 60, 120)
            cv2.circle(img, (520, 90), 50, (60, 200, 240), -1)
            cv2.rectangle(img, (0, 330), (W, H), (40, 40, 60), -1)
        for _, k, col in gt(f):
            for a, b in [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]:
                cv2.line(img, tuple(map(int, k[a, :2])), tuple(map(int, k[b, :2])), col, 14)
            cv2.fillPoly(img, [k[[5, 6, 12, 11], :2].astype(np.int32)], col)
            cv2.circle(img, tuple(map(int, k[0, :2])), int(np.linalg.norm(k[3, :2] - k[4, :2]) * 0.9),
                       (150, 190, 230), -1)
        vw.write(img)
    vw.release()
    wav = path.replace(".mp4", "_a.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={N / FPS}", "-c:v", "copy", "-c:a", "aac",
                    "-shortest", wav], check=True)
    os.replace(wav, path)


class FakeBackend:
    def __init__(self, *a, **k):
        self.f = 0
        self.rng = np.random.default_rng(0)

    def __call__(self, frame, ts):
        f = int(round(ts * FPS / 1000.0))
        out = []
        sx = frame.shape[1] / W
        for _, k, _ in gt(f):
            k = k.copy()
            k[:, :2] += self.rng.normal(0, 3, (17, 2))  # jitter
            if f % 17 == 3:
                k[9:11, 2] = 0.1  # occasional lost wrists
            k[:, :2] *= sx
            out.append(k)
        self.rng.shuffle(out)  # detector order is random
        if f == 30:
            out = out[:1]  # one-frame miss
        return out


def main():
    os.makedirs(OUT, exist_ok=True)
    vid = os.path.join(OUT, "synthetic.mp4")
    make_video(vid)
    ex.make_backend = lambda *a, **k: FakeBackend()
    pj = os.path.join(OUT, "poses.json")
    data = ex.extract(vid, pj, progress=False)

    # --- checks
    assert data["video"]["frames"] == N, data["video"]["frames"]
    assert CUT in data["scenes"], f"scene cut not found: {data['scenes']}"
    ids = sorted(int(i) for i in data["people"])
    assert len(ids) == 2, f"expected 2 people (re-ID across cut), got {ids}"
    # identity check: person whose x starts left (A) must keep same id after the cut
    first = {p["id"]: p["kp"][0][0] for p in data["frames"][0]["people"]}
    a_id = min(first, key=first.get)
    after = {p["id"]: p["kp"][0][0] for p in data["frames"][CUT + 5]["people"]}
    assert after[a_id] > 300, f"re-ID swapped people after cut: {after}, A={a_id}"
    assert len(data["frames"][30]["people"]) == 2, "gap fill failed"
    print("tracking/scenes/re-ID OK", ids, "scenes", data["scenes"])

    preview_ids(pj, os.path.join(OUT, "ids.png"), vid)
    chars = list_characters()
    cast = ",".join(f"{pid}={chars[(j + 5) % len(chars)]}" for j, pid in enumerate(ids))
    for mode in MODES:
        render(pj, os.path.join(OUT, f"bg_{mode}.mp4"), vid, background=mode,
               cast={ids[0]: "stick", ids[1]: "cartoon_guy"} if mode == "white" else None,
               progress=False)
    for c in chars:
        render(pj, os.path.join(OUT, f"char_{c}.mp4"), vid, background="paper", default=c,
               end=60, progress=False)
    render(pj, os.path.join(OUT, "hide.mp4"), vid, background="original", hide={ids[1]}, progress=False)
    # audio present?
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                            os.path.join(OUT, "bg_white.mp4")], capture_output=True, text=True).stdout
    assert "audio" in probe, probe
    print("render OK, characters:", chars, "cast example:", cast)


if __name__ == "__main__":
    main()
