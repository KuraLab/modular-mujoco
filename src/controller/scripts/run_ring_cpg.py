#!/usr/bin/env python3
"""Drive three or four CAD paddles mounted on a ring.

The ring starts flipped 180 degrees about the X axis and can translate and
rotate freely. Pass --float to let it bob near the water surface or
--fixed-center to hold its center in place. Pass --sigma to enable feedback
from each passive paddle.
"""
from __future__ import annotations

import math
from pathlib import Path
import random

import mujoco

if __package__:
    from .module_cpg import LOG_DIR, MODEL_DIR, cpg_parser, run_cpg
else:
    from module_cpg import LOG_DIR, MODEL_DIR, cpg_parser, run_cpg

MODULE_NAMES = {3: "three", 4: "four"}
DEFAULT_OMEGA = (2.5 * math.pi, 2.4 * math.pi, 2.3 * math.pi, 2.2 * math.pi)


def main(*, default_modules: int = 4) -> None:
    parser = cpg_parser(__doc__, module_count=max(MODULE_NAMES))
    parser.add_argument("--modules", type=int, choices=MODULE_NAMES, default=default_modules,
                        help=f"number of modules on the ring (default: {default_modules})")
    parser.add_argument("--omega", type=float, help="set all natural angular frequencies [rad/s], overriding individual values")
    phase_options = parser.add_mutually_exclusive_group()
    phase_options.add_argument("--phi0", type=float, nargs="+", help="one initial phase [rad] per module, in module order")
    phase_options.add_argument("--random-phi0", action="store_true", help="draw each initial phase uniformly from [0, 2*pi) rad")
    parser.add_argument("--seed", type=int, help="seed for --random-phi0")
    parser.add_argument("--video", type=Path, help="save a 30 fps MP4 to this path (requires FFmpeg)")
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument("--fixed-center", action="store_true", help="pin the center while allowing rotation about all three axes")
    motion.add_argument("--float", dest="float_at_surface", action="store_true", help="apply a vertical restoring force near the water surface")
    args = parser.parse_args()

    count = args.modules
    if count == 3 and args.omega4 is not None:
        parser.error("--omega4 requires --modules 4")
    if args.phi0 is not None and len(args.phi0) != count:
        parser.error(f"--phi0 requires exactly {count} phases for --modules {count}")
    if args.seed is not None and not args.random_phi0:
        parser.error("--seed requires --random-phi0")

    args.model = args.model or MODEL_DIR / f"test_{count}_ring.xml"
    args.out = args.out or LOG_DIR / f"{MODULE_NAMES[count]}_module_cpg.csv"
    if args.video is not None:
        if args.video.suffix.lower() != ".mp4":
            parser.error("--video requires an .mp4 output path")
        if args.video.resolve() in (args.out.resolve(), args.model.resolve()):
            parser.error("--video must use a different path from --out and --model")
        if not math.isfinite(args.duration) or args.duration <= 0:
            parser.error("--video requires a finite, positive --duration")

    for i, default in enumerate(DEFAULT_OMEGA[:count], start=1):
        option = f"omega{i}"
        frequency = getattr(args, option)
        if args.omega is not None:
            frequency = args.omega
        setattr(args, option, default if frequency is None else frequency)

    if args.random_phi0:
        rng = random.Random(args.seed)
        args.phi0 = tuple(rng.random() * math.tau for _ in range(count))
        print(f"initial phases [rad] = {args.phi0}")
    elif args.phi0 is None:
        args.phi0 = tuple(i * math.tau / count for i in range(count))

    elapsed, _, angles = run_cpg(
        args, fixed_center=args.fixed_center, follow_colony=True, float_at_surface=args.float_at_surface,
        flip_start_pose=True, video_path=args.video,
    )
    print(f"MuJoCo {mujoco.__version__}, {elapsed:.1f} s simulated, sigma = {args.sigma:g}")
    print("colony " + ", ".join(f"{axis} = {math.degrees(angle):+.1f} deg" for axis, angle in angles.items()))
    print(f"log: {args.out}")
    if args.video is not None:
        print(f"video: {args.video}")


if __name__ == "__main__":
    main()
