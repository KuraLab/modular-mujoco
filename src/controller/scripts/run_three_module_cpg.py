#!/usr/bin/env python3
"""Run the ring CPG demo with three modules by default."""

if __package__:
    from .run_ring_cpg import main as run_ring
else:
    from run_ring_cpg import main as run_ring


def main() -> None:
    run_ring(default_modules=3)


if __name__ == "__main__":
    main()
