#!/usr/bin/env python3
"""Render a match clip.

    ./venv/bin/python3 make_clip.py --seconds 60 --out out/poc.mp4

Steps the sim at SIM_HZ and renders at --fps.  Prints a timing breakdown so we
can measure real throughput on this hardware instead of guessing.
"""

import argparse
import os
import sys
import time

import imageio
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.engine import Match, SIM_HZ          # noqa: E402
from src.render import Renderer, W, H, FPS    # noqa: E402
from src.teams import TEAMS                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0,
                    help="match seconds to simulate/render")
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="out/poc.mp4")
    ap.add_argument("--crf", type=int, default=19)
    ap.add_argument("--limit-frames", type=int, default=0,
                    help="stop after N frames (for quick smoke tests)")
    ap.add_argument("--camera", choices=("follow", "static"), default="follow",
                    help="follow = ball-tracking broadcast shot, "
                         "static = full-pitch view")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    team_species = [[t["species"]] * 11 for t in TEAMS]
    match = Match(team_species, seed=args.seed)

    t0 = time.time()
    renderer = Renderer(match, TEAMS, camera=args.camera)
    t_setup = time.time() - t0
    print(f"setup (pitch + {len(renderer.sprites)} sprite sets): {t_setup:.2f}s"
          f"  camera={args.camera}  zoom={renderer.zoom:.1f}px/m")

    n_frames = int(args.seconds * args.fps)
    if args.limit_frames:
        n_frames = min(n_frames, args.limit_frames)

    dt = 1.0 / SIM_HZ
    steps_per_frame = max(1, SIM_HZ // args.fps)

    writer = imageio.get_writer(
        args.out, fps=args.fps, codec="libx264",
        quality=None, ffmpeg_params=["-crf", str(args.crf), "-pix_fmt", "yuv420p"],
        macro_block_size=1,
    )

    t_sim = 0.0
    t_render = 0.0
    t_encode = 0.0
    goal_frames = 0
    started = time.time()

    try:
        for i in range(n_frames):
            ts = time.time()
            for _ in range(steps_per_frame):
                match.step(dt)
            t_sim += time.time() - ts

            ts = time.time()
            frame = renderer.frame(match.t, dt=1.0 / args.fps)
            t_render += time.time() - ts

            ts = time.time()
            writer.append_data(_to_array(frame))
            t_encode += time.time() - ts

            if getattr(match, "_pause", 0.0) > 0:
                goal_frames += 1

            if (i + 1) % 60 == 0 or i + 1 == n_frames:
                el = time.time() - started
                rate = (i + 1) / el
                eta = (n_frames - i - 1) / rate if rate else 0
                print(f"  {i+1}/{n_frames} frames  {rate:5.1f} fps  "
                      f"eta {eta:5.1f}s  score {match.score[0]}-{match.score[1]}")
    finally:
        writer.close()

    total = time.time() - started
    print()
    print(f"wrote {args.out}")
    print(f"  {n_frames} frames @ {args.fps}fps  ({n_frames/args.fps:.1f}s video)")
    print(f"  sim    {t_sim:6.2f}s")
    print(f"  render {t_render:6.2f}s")
    print(f"  encode {t_encode:6.2f}s")
    print(f"  TOTAL  {total:6.2f}s  ({n_frames/total:.1f} fps)")
    print(f"  final score {match.score[0]}-{match.score[1]}   "
          f"events: {len(match.events)}")
    for t, kind, payload in match.events[:12]:
        print(f"    {t:6.1f}s  {kind:5s} {payload}")


def _to_array(img):
    import numpy as np
    return np.asarray(img.convert("RGB"))


if __name__ == "__main__":
    main()
