"""Command line: python -m firefly {run,analyze,list} <experiment> [options]

  python -m firefly list
  python -m firefly run solo --run-id solo-opus --model opus
  python -m firefly analyze solo solo-opus
"""
import argparse
import sys

from .experiments import EXPERIMENTS


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m firefly", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list experiments")
    for cmd in ("run", "analyze"):
        p = sub.add_parser(cmd, help=f"{cmd} an experiment")
        exps = p.add_subparsers(dest="experiment", required=True)
        for name, mod in EXPERIMENTS.items():
            e = exps.add_parser(name, help=(mod.__doc__ or "").strip().split("\n")[0],
                                description=mod.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
            (mod.add_run_args if cmd == "run" else mod.add_analyze_args)(e)
    args = ap.parse_args(argv)
    if args.cmd == "list":
        for name, mod in EXPERIMENTS.items():
            print(f"{name:12s} {(mod.__doc__ or '').strip().splitlines()[0]}")
        return
    mod = EXPERIMENTS[args.experiment]
    (mod.run if args.cmd == "run" else mod.analyze)(args)


if __name__ == "__main__":
    sys.exit(main())
