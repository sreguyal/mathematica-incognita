"""Run with ``python -m equational.experiments_diversity``."""

import argparse

from equational.certification.certifier import CertificationSettings
from equational.experiments_diversity import CheckerProtocol, analyze_explorations, run_checker_experiment, tag_queries
from equational.inference.openrouter import OpenRouterError, ReasoningEffort
from equational.inference.policy import ModelPolicy
from equational.theories.artifacts import load_theories


def main(argv=None):
    parser = argparse.ArgumentParser(description="Collect and analyze independent checker explorations.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Generate checker explorations and objective reports; no judge call")
    run.add_argument("--theories", required=True, help="Theory YAML/JSON accepted by load_theories")
    run.add_argument("--model", action="append", required=True, help="Explorer model ID; repeat for multiple models")
    run.add_argument("--output", required=True, help="New experiment directory")
    run.add_argument("--repetitions", type=int, default=2)
    run.add_argument("--checker-quota", type=int, default=100)
    run.add_argument("--max-tokens", type=int, default=60000, help="Total output tokens per exploration, including reasoning")
    run.add_argument("--reasoning", choices=[v.value for v in ReasoningEffort], default="medium")
    run.add_argument("--max-attempts", type=int, default=3)
    run.add_argument("--concurrency", type=int, default=1, help="Maximum simultaneous independent explorations")
    run.add_argument("--service-tier", action="append", default=[], metavar="MODEL=TIER",
                     help="Request a provider tier for a model, e.g. openai/gpt-5.6-sol=flex")
    run.add_argument("--max-carrier-size", type=int, default=4)
    run.add_argument("--solver-timeout-ms", type=int, default=300)
    run.add_argument("--vampire-timeout-seconds", type=int, default=3)

    analyze = commands.add_parser("analyze", help="Recompute objective reports from saved checker artifacts; offline")
    analyze.add_argument("inputs", nargs="+", help="Experiment directories or exploration artifact files")
    analyze.add_argument("--output", required=True, help="New analysis directory")

    tag = commands.add_parser("tag", help="Optionally label the checker queries in an objective report")
    tag.add_argument("report", help="Path to analysis/report.json")
    tag.add_argument("--model", required=True, help="Judge model ID")
    tag.add_argument("--output", required=True, help="New topic analysis directory")
    tag.add_argument("--context-tokens", type=int, required=True, help="Selected judge's context window; checked approximately")
    tag.add_argument("--max-tokens", type=int, default=16000, help="Judge output budget per theory/condition")
    tag.add_argument("--token-encoding", default="o200k_base", help="Tokenizer used for the context estimate")
    tag.add_argument("--reasoning", choices=[v.value for v in ReasoningEffort], default="low")
    tag.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            service_tiers = {}
            for entry in args.service_tier:
                model, separator, tier = entry.partition("=")
                if not separator or model in service_tiers:
                    raise ValueError("--service-tier requires one MODEL=TIER entry per model")
                service_tiers[model] = tier
            policy = ModelPolicy(max_tokens=args.max_tokens, reasoning=args.reasoning, concurrency=1)
            report = run_checker_experiment(
                load_theories(args.theories), explorers={model: policy for model in args.model}, output=args.output,
                protocol=CheckerProtocol(args.repetitions, args.checker_quota, args.max_attempts, args.concurrency),
                certification=CertificationSettings(max_carrier_size=args.max_carrier_size,
                    solver_timeout_ms=args.solver_timeout_ms, vampire_timeout_seconds=args.vampire_timeout_seconds),
                progress=lambda message: print(message, flush=True),
                service_tiers=service_tiers,
            )
            print(f"Analyzed {len(report['runs'])} runs and {len(report['queries'])} logged submissions.")
        elif args.command == "analyze":
            report = analyze_explorations(args.inputs, output=args.output)
            print(f"Analyzed {len(report['runs'])} runs and {len(report['queries'])} logged submissions.")
        else:
            result = tag_queries(args.report,
                judge=(args.model, ModelPolicy(max_tokens=args.max_tokens, reasoning=args.reasoning,
                                               token_encoding=args.token_encoding, concurrency=1)),
                output=args.output, context_tokens=args.context_tokens, max_attempts=args.max_attempts)
            print(f"Saved {len(result['topics'])} topics. Objective reports are independent of these labels.")
    except (ValueError, OSError, OpenRouterError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
