"""Commands for certified banks and Experiment 1."""
import argparse
from pathlib import Path

from .commands import default_config, run_exam_writing, run_explore_evaluation
from .inference.openrouter import OpenRouterError

def main(argv=None):
    parser = argparse.ArgumentParser(prog="equational", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, config, help_text in (
        ("write-exams", "structural-exams.yaml", "construct a frozen certified question bank"),
        ("explore-eval", "structural-eval.yaml", "repeat baseline and exploration-guided exams, then plot results"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", type=Path, default=default_config(config))
        command.add_argument("--output", type=Path, help="new output directory")
        command.add_argument("--input", type=Path, required=True)
        if name == "explore-eval":
            command.add_argument("--resume", action="store_true", help="resume the saved run in --output")
            command.add_argument("--retry-transport-errors", action="store_true",
                                 help="with --resume, retry lost standard responses; prior billing may be unknown")
            command.add_argument("--retry-batch-standard", action="store_true",
                                 help="with --resume, retry failed batch answers using standard requests")
            command.add_argument("--watch", action="store_true", help="poll receiver batches until finished")
            command.add_argument("--attach-batch", action="append", default=[], metavar="LOCAL_ID=REMOTE_ID",
                                 help="reconcile a submission whose response was lost (with --resume)")
            command.add_argument("--dry-run", action="store_true")
            command.add_argument("--exams", type=int, nargs="+", help="one-based exam numbers")
            command.add_argument("--repetitions", type=int, help="number of baseline and fresh exploration runs (default: config, or 3)")
    plot = commands.add_parser("plot-completion", help="plot completion curves and heatmaps from saved run.json files without model requests")
    plot.add_argument("runs", type=Path, nargs="+", help="version-2 run.json files")
    plot.add_argument("--output", type=Path, help="new plot directory; default: timestamped beside first input")
    args = parser.parse_args(argv)
    try:
        if args.command == "write-exams":
            result = run_exam_writing(args.config, input_path=args.input, output_directory=args.output)
        elif args.command == "explore-eval":
            attachments = [item.split("=", 1) for item in args.attach_batch]
            if any(len(item) != 2 or not all(item) for item in attachments):
                raise ValueError("--attach-batch must be LOCAL_ID=REMOTE_ID")
            result = run_explore_evaluation(args.config, input_path=args.input,
                output_directory=args.output, exam_numbers=args.exams, dry_run=args.dry_run,
                repetitions=args.repetitions, resume=args.resume, watch=args.watch, attach_batches=attachments,
                retry_transport_errors=args.retry_transport_errors,
                retry_batch_standard=args.retry_batch_standard)
        else:
            from datetime import datetime, timezone
            from .evaluation.completion_curves import write_completion_plots
            from .evaluation.completion_heatmaps import write_completion_heatmaps
            output = args.output or (args.runs[0].parent / ("plots-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")))
            if output.exists():
                raise ValueError(f"plot output directory already exists: {output}; choose a new directory")
            write_completion_plots(args.runs, output=output / "completion-curves")
            write_completion_heatmaps(args.runs, output=output / "heatmaps", skip_if_unpaired=True)
            result = output
    except (ValueError, NotImplementedError, FileNotFoundError, TypeError, KeyError, OpenRouterError) as exc:
        parser.error(str(exc))
    print(result)
