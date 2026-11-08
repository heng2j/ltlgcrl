"""Manual entry points for the approved LetterWorld educational experiment."""

# Heavy imports stay inside commands so --help and argument errors work even when
# accelerator dependencies are broken; the outer launcher captures those failures.
# ruff: noqa: PLC0415

import argparse
import json
from pathlib import Path


def main() -> None:
    """Dispatch only the explicitly requested local operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser(
        "prepare", help="Freeze native train/development/final reset banks"
    )
    prepare.add_argument("--output", type=Path, required=True)
    train_parser = sub.add_parser("train-ppo", help="Run bounded exact-acceptance PPO")
    train_parser.add_argument("--config", type=Path, required=True)
    train_parser.add_argument("--bank", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--resume", type=Path)
    evaluate = sub.add_parser(
        "evaluate", help="Save one independently scored development trace"
    )
    evaluate.add_argument("--bundle", type=Path, required=True)
    evaluate.add_argument("--bank", type=Path, required=True)
    evaluate.add_argument("--scenario", type=int, default=0)
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--output", type=Path, required=True)
    replay = sub.add_parser(
        "replay", help="Inspect a saved trace without rerunning its policy"
    )
    replay.add_argument("trace", type=Path)
    replay.add_argument("--render", action="store_true")
    args = parser.parse_args()
    match args.command:
        case "prepare":
            from jaxolotl.experiments.contract_control.scenarios import generate_banks

            result = generate_banks(args.output)
            print(
                json.dumps({name: str(path) for name, path in result.items()}, indent=2)
            )
        case "train-ppo":
            from jaxolotl.experiments.contract_control.config import PPOConfig
            from jaxolotl.experiments.contract_control.training import train

            print(
                json.dumps(
                    train(
                        PPOConfig.load(args.config),
                        args.bank,
                        args.output,
                        resume=args.resume,
                    ),
                    indent=2,
                )
            )
        case "evaluate":
            from jaxolotl.experiments.contract_control.rollout import evaluate_bundle
            from jaxolotl.experiments.contract_control.scenarios import load_bank

            if load_bank(args.bank).split != "development":
                raise ValueError(
                    "This first-slice command only evaluates development scenarios"
                )
            result = evaluate_bundle(
                args.bundle, args.bank, args.scenario, args.seed, args.output
            )
            print(json.dumps(result["outcome"], indent=2))
        case "replay":
            from jaxolotl.experiments.contract_control.replay import replay_trace

            print(replay_trace(args.trace, render=args.render))


if __name__ == "__main__":
    main()
