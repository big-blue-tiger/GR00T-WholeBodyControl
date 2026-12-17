"""Collect and recover GRAIL traces, render, export, and merge training data."""

import argparse
from pathlib import Path

from gear_sonic.utils.grail.checkpoints import DEFAULT_CHECKPOINT
from gear_sonic.utils.grail.offline_task import DEFAULT_TASK_TEMPLATE, OFFLINE_TASKS

ROOT = Path(__file__).resolve().parents[2]
GRAIL_ASSETS = ROOT / "gear_sonic/data/grail"
DECODER_EXECUTABLE = ROOT / "gear_sonic_deploy/target/release/grail_offline_decoder"


def positive_int(value):
    try:
        count = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def percentage(value):
    percent = float(value)
    if not 0 < percent <= 100:
        raise argparse.ArgumentTypeError("percentage must be in (0, 100]")
    return percent


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    p = commands.add_parser("collect", help="record complete simulation-clock episodes")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                   help=".pt file or directory (newest complete .pt)")
    p.add_argument("--object-asset-dir", "--dataset-dir", dest="dataset_dir", type=Path,
                   default=GRAIL_ASSETS / "100obj",
                   help="GRAIL asset dataset containing object_usd/ and bps/ (default: 100obj)")
    p.add_argument("--object-format", choices=("usd", "obj"), default="usd",
                   help="enumerate objects from source USD or preconverted OBJ assets (default: usd)")
    p.add_argument("--initial-pose", type=Path, default=ROOT / "gear_sonic/config/grail/carry_initial_pose.json")
    p.add_argument("--scene-config", type=Path, default=ROOT / "gear_sonic/config/grail/apple_2.yaml")
    p.add_argument("--robot-scene", type=Path, default=ROOT / "gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml")
    p.add_argument("--object-key", action="append",
                   help="select an object; repeat for a subset (default: all dataset objects)")
    p.add_argument("--cache-dir", type=Path,
                   help="override the preconverted asset directory (uses dataset object_obj/ when available)")
    p.add_argument("--decoder-model", type=Path, default=ROOT / "gear_sonic_deploy/policy/grail_model/model_decoder_grail.onnx")
    p.add_argument("--decoder-executable", type=Path, default=DECODER_EXECUTABLE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--episodes-per-object", "--num-episodes", type=positive_int, default=5,
                   help="number of recorded trajectories per object (default: 5)")
    p.add_argument("--cpu-workers", type=int, default=4)
    p.add_argument("--duration", type=float, default=25.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=1)
    task = p.add_mutually_exclusive_group()
    task.add_argument("--task-name", choices=OFFLINE_TASKS,
                      help="named task defining the release target and episode prompt")
    task.add_argument("--task", default=DEFAULT_TASK_TEMPLATE,
                      help="custom episode prompt with optional {object}, {target} and {turn} placeholders")
    p.add_argument("--no-release-override", action="store_true",
                   help="Disable forced-open hands and latent hold on release requests")
    commands.add_parser("benchmark", parents=[p], add_help=False,
                        help="collect trajectories and report collection throughput")
    p.add_argument("--grasp-stats", type=percentage, nargs="?", const=50., metavar="PERCENT",
                   help="report grasp distances and export per-object thresholds to the asset directory "
                        "(closest PERCENT of successes, default: 50)")
    p = commands.add_parser("grasp-stats", help="recompute grasp distances in an existing collection")
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--top-percent", type=percentage, default=50.)
    p.add_argument("--object-asset-dir", "--dataset-dir", dest="dataset_dir", type=Path,
                   help="also export thresholds under this dataset's distance_selection/ directory")
    p = commands.add_parser("recovery", help="continue scored GR00T episodes with GRAIL")
    p.add_argument("--run-dir", type=Path, required=True, help="local run directory containing traces/")
    p.add_argument("--output-dir", "--output", type=Path,
                   help="recovered traces directory (defaults to traces_recovery or traces_recovery_rules in RUN_DIR)")
    resume = p.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true", help="keep completed episodes and finish the rest")
    resume.add_argument("--resume-from", type=Path, metavar="DIR",
                        help="resume from a legacy .traces_recovery-* directory next to the output")
    p.add_argument("--value-scores", type=Path, help="defaults to RUN_DIR/gr00t_reward_value_scores")
    p.add_argument("--takeover-mode", choices=("score", "rules"), default="score",
                   help="select a boundary by TD Advantage or resume walking after a failed release")
    p.add_argument("--release-mode", choices=("inherit", "distance"),
                   help="rules mode release policy (default: distance)")
    p.add_argument("--episode", type=int, action="append", help="select an episode; repeat for a subset")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--decoder-model", type=Path, help="defaults to the decoder referenced by the source episodes")
    p.add_argument("--decoder-executable", type=Path, default=DECODER_EXECUTABLE)
    p.add_argument("--num-envs", type=positive_int, default=1)
    p.add_argument("--cpu-workers", type=positive_int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=positive_int, default=1)
    p.add_argument("--no-release-override", action="store_true",
                   help="Disable forced-open hands and latent hold on release requests")
    p = commands.add_parser("render")
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--render-envs", type=positive_int, default=1,
                   help="concurrent replay jobs, each using two Isaac processes with layered rendering (default: 1)")
    p.add_argument("--active-render-envs", type=positive_int,
                   help="limit active jobs without invalidating previously rendered episodes on resume")
    p.add_argument("--encode-workers", type=positive_int, default=4)
    p.add_argument("--no-3dgs", action="store_true", help="Lab100 always renders the full USD layout without 3DGS")
    existing = p.add_mutually_exclusive_group()
    existing.add_argument("--overwrite", action="store_true", help="render all episodes again, replacing existing videos")
    existing.add_argument("--resume", action="store_true", help="skip completed episodes and regenerate unfinished output")
    p = commands.add_parser("export")
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--labels", default="success",
                   help="comma-separated success,failure,unlabeled, or all, or recovery-success for successful takeovers")
    p.add_argument("--value-scores", type=Path, help="export per-transition TD Advantage from this score directory")
    p = commands.add_parser("merge", help="combine demonstrations and scored recovery data for weighted BC")
    p.add_argument("--demo-dataset", type=Path, required=True,
                   help="unscored demonstrations or previous LeRobot v2.1 mixture (preserves existing TD Advantage)")
    p.add_argument("--recovery-dataset", type=Path, required=True, help="LeRobot v2.1 export with TD Advantage")
    p.add_argument("--output", type=Path, required=True, help="new dataset directory")
    p = commands.add_parser("label")
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--episode", type=int, required=True)
    p.add_argument("--label", choices=("success", "failure", "unlabeled"), required=True)
    p = commands.add_parser("auto-label", help="label existing unlabeled episodes by closest target distance")
    p.add_argument("--traces", type=Path, required=True)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command in ("collect", "benchmark"):
        from gear_sonic.utils.grail.offline_collect import collect
        collect(args)
        if args.command == "collect" and args.grasp_stats is not None:
            from gear_sonic.utils.grail.grasp_distance import write_grasp_stats
            write_grasp_stats(args.output, args.grasp_stats, dataset_dir=args.dataset_dir)
    elif args.command == "grasp-stats":
        from gear_sonic.utils.grail.grasp_distance import write_grasp_stats
        write_grasp_stats(args.traces, args.top_percent, dataset_dir=args.dataset_dir)
    elif args.command == "recovery":
        from gear_sonic.utils.grail.offline_recovery import recover
        if args.release_mode and args.takeover_mode != "rules":
            cli.error("--release-mode requires --takeover-mode rules")
        recover(args)
    elif args.command == "render":
        import signal
        from gear_sonic.utils.grail.offline_render import render
        # Let run_children terminate its separate Isaac process groups on retries.
        if args.active_render_envs is not None:
            signal.signal(signal.SIGTERM, signal.default_int_handler)
        render(args)
    elif args.command == "export":
        from gear_sonic.utils.grail.offline_export import export
        export(args)
    elif args.command == "merge":
        from gear_sonic.utils.grail.offline_merge import merge_datasets
        merge_datasets(args.demo_dataset, args.recovery_dataset, args.output)
    elif args.command == "auto-label":
        from gear_sonic.utils.grail.offline_data import auto_label
        auto_label(args.traces)
    else:
        from gear_sonic.utils.grail.offline_data import label_episode
        label_episode(args.traces, args.episode, args.label)


if __name__ == "__main__":
    main()
