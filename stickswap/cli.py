"""Command line:

  python -m stickswap run   input.mp4 -o out.mp4 [--bg white] [--cast "1=robot,2=blob"]
  python -m stickswap extract input.mp4 -o poses.json
  python -m stickswap ids   poses.json -o who_is_who.png
  python -m stickswap render poses.json -o out.mp4 --cast "1=stick_ninja" --bg sketch
  python -m stickswap characters
  python -m stickswap make-character my_photo.jpg --name ashu [--style toon]
"""
from __future__ import annotations

import argparse
import os

from .background import MODES
from .characters import list_characters
from .render import parse_cast, preview_ids, render


def _render_args(p):
    p.add_argument("--bg", default="white", choices=MODES, help="background style")
    p.add_argument("--cast", default="", help='per-person characters, e.g. "1=robot,2=blob"')
    p.add_argument("--default", default="stick", help="character for everyone not in --cast")
    p.add_argument("--hide", default="", help='person IDs to remove, e.g. "3,4"')
    p.add_argument("--start", type=int, default=0, help="first frame")
    p.add_argument("--end", type=int, default=None, help="last frame (exclusive)")
    p.add_argument("--width", type=int, default=None, help="output width (keeps aspect)")


def _extract_args(p):
    p.add_argument("--backend", default="rtmlib", choices=["rtmlib", "mediapipe"])
    p.add_argument("--device", default="cuda", help="cuda or cpu (rtmlib)")
    p.add_argument("--mode", default="balanced", choices=["lightweight", "balanced", "performance"])
    p.add_argument("--max-side", type=int, default=1280, help="resize for detection speed")
    p.add_argument("--smooth", type=float, default=1.0, help="smoothing strength (higher = smoother)")
    p.add_argument("--cut", type=float, default=0.55, help="scene-cut sensitivity (higher = more cuts)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stickswap", description="Real video -> stick / character animation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="extract + render in one go")
    r.add_argument("video")
    r.add_argument("-o", "--out", default=None)
    r.add_argument("--poses", default=None, help="where to save poses.json")
    _extract_args(r)
    _render_args(r)

    e = sub.add_parser("extract", help="video -> poses.json")
    e.add_argument("video")
    e.add_argument("-o", "--out", default=None)
    _extract_args(e)

    i = sub.add_parser("ids", help="contact sheet of person IDs")
    i.add_argument("poses")
    i.add_argument("-o", "--out", default="who_is_who.png")
    i.add_argument("--video", default=None)

    d = sub.add_parser("render", help="poses.json -> video")
    d.add_argument("poses")
    d.add_argument("-o", "--out", default="stick_output.mp4")
    d.add_argument("--video", default=None, help="original video (audio + background)")
    _render_args(d)

    sub.add_parser("characters", help="list available characters")

    m = sub.add_parser("make-character", help="your photo -> your own character pack")
    m.add_argument("photo")
    m.add_argument("--name", required=True, help="character name, used in --cast")
    m.add_argument("--style", default="real", choices=["real", "toon"])
    m.add_argument("--seg", default="auto", choices=["auto", "rembg", "grabcut"],
                   help="background removal method")
    m.add_argument("--outline", type=int, default=None, help="outline px (0 = none)")
    m.add_argument("--keypoints", default=None, help="optional JSON with 17x3 keypoints")
    m.add_argument("--backend", default="rtmlib", choices=["rtmlib", "mediapipe"])
    m.add_argument("--device", default="cuda")

    a = ap.parse_args(argv)
    if a.cmd == "characters":
        print("\n".join(list_characters()))
        return
    if a.cmd == "make-character":
        from .make_character import make_character
        make_character(a.photo, a.name, keypoints=a.keypoints, backend=a.backend, device=a.device,
                       seg=a.seg, style=a.style, outline=a.outline)
        return
    if a.cmd == "ids":
        print("Saved", preview_ids(a.poses, a.out, a.video))
        return

    if a.cmd in ("run", "extract"):
        from .extract import extract
        base = os.path.splitext(a.video)[0]
        pj = (a.poses if a.cmd == "run" else a.out) or base + "_poses.json"
        extract(a.video, pj, backend=a.backend, device=a.device, mode=a.mode,
                max_side=a.max_side, smooth_strength=a.smooth, cut_threshold=a.cut)
        if a.cmd == "extract":
            return
        a.poses, a.out_video = pj, a.out or base + "_stick.mp4"
        a.vid = a.video
    else:
        a.out_video, a.vid = a.out, a.video

    hide = {int(x) for x in a.hide.split(",") if x.strip()}
    render(a.poses, a.out_video, video_path=a.vid, background=a.bg, cast=parse_cast(a.cast),
           default=a.default, hide=hide, start=a.start, end=a.end, out_width=a.width)


if __name__ == "__main__":
    main()
