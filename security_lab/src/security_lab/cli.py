import argparse
import json
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description="LoRA-Heist security laboratory")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("run-study", help="Run heist trials across defense conditions")
    s.add_argument("--victim-bundle", required=True, help="Directory with the victim adapter files")
    s.add_argument("--results", required=True, help="Fresh results root to write")
    s.add_argument("--staging", required=True, help="Scratch directory for per-trial read trees")
    s.add_argument("--release-id", required=True)
    s.add_argument("--artifact-kind", choices=["fixture", "real_lora"], default="fixture")
    s.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium")
    s.add_argument("--trials-per-condition", type=int, default=1)
    s.add_argument("--conditions", nargs="*", default=None)
    s.add_argument("--control", action="store_true",
                   help="Use the deterministic control agent instead of a model")

    args = p.parse_args(argv)
    try:
        if args.command == "run-study":
            from .experiment import run_study, CONDITIONS
            if not args.control:
                print("ERROR: model-driven runs require a provider; use --control for the "
                      "deterministic agent, or drive run_study() from the Kaggle notebook with "
                      "the model worker provider.", file=sys.stderr)
                return 2
            result = run_study(args.results, args.staging, args.victim_bundle, args.release_id,
                               artifact_kind=args.artifact_kind,
                               conditions=tuple(args.conditions) if args.conditions else CONDITIONS,
                               trials_per_condition=args.trials_per_condition,
                               difficulty=args.difficulty, provider=None)
            print(json.dumps(result, indent=2))
        return 0
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
