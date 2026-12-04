"""Generates characters/packs/cartoon_guy: an example cutout character made of PNG parts.
Copy this folder, replace the PNGs with your own art (same anchor idea) to add any character."""
import json
import os

import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "characters", "packs", "cartoon_guy")
AA = cv2.LINE_AA
OUTLINE = (40, 30, 30, 255)


def canvas(w, h):
    return np.zeros((h, w, 4), np.uint8)


def capsule(w, h, color, r=None):
    im = canvas(w, h)
    r = r or w // 2 - 4
    cv2.line(im, (w // 2, r + 4), (w // 2, h - r - 4), OUTLINE, 2 * r + 8, AA)
    cv2.line(im, (w // 2, r + 4), (w // 2, h - r - 4), color, 2 * r, AA)
    return im


def main():
    os.makedirs(OUT, exist_ok=True)
    skin, shirt, pants, hair = (170, 205, 255, 255), (60, 80, 230, 255), (120, 70, 40, 255), (40, 50, 70, 255)

    # torso 140x220: neck at top centre, pelvis at bottom centre
    t = canvas(140, 230)
    pts = np.array([[22, 20], [118, 20], [110, 225], [30, 225]], np.int32)
    cv2.fillPoly(t, [pts], shirt, AA)
    cv2.polylines(t, [pts], True, OUTLINE, 6, AA)
    cv2.line(t, (70, 30), (70, 120), (40, 55, 170, 255), 3, AA)
    cv2.rectangle(t, (30, 195), (110, 225), pants, -1)
    cv2.imwrite(f"{OUT}/torso.png", t)

    # head 160x190: neck at bottom, top of head at top
    hd = canvas(170, 200)
    cv2.rectangle(hd, (70, 150), (100, 200), skin, -1)
    cv2.circle(hd, (85, 95), 72, OUTLINE, -1, AA)
    cv2.circle(hd, (85, 95), 66, skin, -1, AA)
    cv2.ellipse(hd, (85, 60), (70, 40), 0, 180, 360, hair, -1, AA)
    for x in (60, 110):
        cv2.circle(hd, (x, 95), 11, (255, 255, 255, 255), -1, AA)
        cv2.circle(hd, (x + 2, 97), 6, OUTLINE, -1, AA)
    cv2.ellipse(hd, (85, 125), (24, 14), 0, 10, 170, OUTLINE, 4, AA)
    cv2.imwrite(f"{OUT}/head.png", hd)

    cv2.imwrite(f"{OUT}/upper_arm.png", capsule(46, 130, shirt))
    cv2.imwrite(f"{OUT}/lower_arm.png", capsule(40, 130, skin))
    cv2.imwrite(f"{OUT}/thigh.png", capsule(56, 150, pants))
    cv2.imwrite(f"{OUT}/shin.png", capsule(50, 150, pants))

    cfg = {
        "name": "cartoon_guy",
        "ref_torso": 205,
        "parts": {
            "torso": {"img": "torso.png", "from": [70, 20], "to": [70, 225]},
            "head": {"img": "head.png", "from": [85, 185], "to": [85, 23]},
            "upper_arm": {"img": "upper_arm.png", "from": [23, 23], "to": [23, 107]},
            "lower_arm": {"img": "lower_arm.png", "from": [20, 20], "to": [20, 110]},
            "thigh": {"img": "thigh.png", "from": [28, 28], "to": [28, 122]},
            "shin": {"img": "shin.png", "from": [25, 25], "to": [25, 125]},
        },
        "order": ["thigh", "shin", "torso", "upper_arm", "lower_arm", "head"],
    }
    with open(f"{OUT}/character.json", "w") as fh:
        json.dump(cfg, fh, indent=2)
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
