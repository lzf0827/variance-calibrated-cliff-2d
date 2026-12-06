"""Command-line entry points for the published benchmarks."""

import argparse
import sys
from importlib import import_module

RUNNERS = {
    "moleculeace": "run_jcim_30targets",
    "moleculeace-calibration": "eval_jcim_step_a",
    "scaffold": "eval_scaffold_robustness",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=RUNNERS)
    args = parser.parse_args(sys.argv[1:2])
    del sys.argv[1]
    import_module(f".{RUNNERS[args.benchmark]}", __package__).main()


if __name__ == "__main__":
    main()
