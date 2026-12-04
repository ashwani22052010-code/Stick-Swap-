"""Photo -> character pack test with a synthetic 'person photo' (no AI model needed:
keypoints are given, background removed with GrabCut), then casts it into the synthetic video."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stickswap.make_character import make_character  # noqa: E402
from stickswap.render import render  # noqa: E402
from synth_test import body  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out")


def fake_photo(path):
    W, H = 600, 900
    rng = np.random.default_rng(1)
    img = np.full((H, W, 3), (205, 215, 225), np.uint8)
    img = cv2.add(img, rng.integers(0, 20, (H, W, 3), dtype=np.uint8))
    cv2.rectangle(img, (0, 760), (W, H), (120, 140, 150), -1)
    k = body(300, 860, 780, 0.0)
    # A-pose: arms out
    for s, (sh, el, wr) in ((-1, (5, 7, 9)), (1, (6, 8, 10))):
        k[el, :2] = k[sh, :2] + [s * 60, 95]
        k[wr, :2] = k[el, :2] + [s * 45, 95]
    k[[13, 15], 0] = k[11, 0] - 10
    k[[14, 16], 0] = k[12, 0] + 10
    skin, shirt, jeans, hair = (140, 180, 225), (40, 160, 240), (130, 80, 40), (30, 30, 40)
    L = lambda a, b, c, t: cv2.line(img, tuple(map(int, k[a, :2])), tuple(map(int, k[b, :2])), c, t, cv2.LINE_AA)
    L(11, 13, jeans, 46); L(13, 15, jeans, 40); L(12, 14, jeans, 46); L(14, 16, jeans, 40)
    for f in (15, 16):
        cv2.ellipse(img, (int(k[f, 0]), int(k[f, 1]) + 8), (30, 14), 0, 0, 360, (20, 20, 20), -1)
    cv2.fillPoly(img, [np.int32([k[5, :2] + [-10, -5], k[6, :2] + [10, -5], k[12, :2] + [8, 0], k[11, :2] + [-8, 0]])], shirt)
    L(5, 7, shirt, 36); L(6, 8, shirt, 36); L(7, 9, skin, 26); L(8, 10, skin, 26)
    for wv in (9, 10):
        cv2.circle(img, tuple(map(int, k[wv, :2] + [0, 14])), 17, skin, -1, cv2.LINE_AA)
    hc = ((k[3, :2] + k[4, :2]) / 2).astype(int)
    cv2.rectangle(img, (hc[0] - 16, hc[1] + 30), (hc[0] + 16, int(k[5, 1])), skin, -1)
    cv2.circle(img, tuple(hc), 52, skin, -1, cv2.LINE_AA)
    cv2.ellipse(img, (hc[0], hc[1] - 18), (56, 40), 0, 180, 360, hair, -1, cv2.LINE_AA)
    for dx in (-20, 20):
        cv2.circle(img, (hc[0] + dx, hc[1] + 2), 6, (30, 30, 30), -1)
    cv2.ellipse(img, (hc[0], hc[1] + 24), (16, 8), 0, 10, 170, (40, 40, 140), 3)
    cv2.imwrite(path, img)
    return k


def main():
    os.makedirs(OUT, exist_ok=True)
    photo = os.path.join(OUT, "me.jpg")
    k = fake_photo(photo)
    kpj = os.path.join(OUT, "me_kp.json")
    json.dump(k.tolist(), open(kpj, "w"))
    d1 = make_character(photo, "test_me", keypoints=kpj, seg="grabcut", out_dir=os.path.join(OUT, "test_me"))
    d2 = make_character(photo, "test_me_toon", keypoints=kpj, seg="grabcut", style="toon",
                        out_dir=os.path.join(OUT, "test_me_toon"))
    cfg = json.load(open(os.path.join(d1, "character.json")))
    assert len(cfg["parts"]) == 10, cfg["parts"].keys()
    pj = os.path.join(OUT, "poses.json")
    vid = os.path.join(OUT, "synthetic.mp4")
    render(pj, os.path.join(OUT, "cast_me.mp4"), vid, background="original",
           cast={1: d1, 2: d2}, progress=False)
    print("character test OK")


if __name__ == "__main__":
    main()
