"""Run the GSM8K study, resuming caches and protecting validation-selected policies."""

import argparse
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

from routing_project.config import environment, load_config, run_location
from routing_project.gpu import gpu_processes, selected_gpu
from routing_project.prepare_data import verify_inputs
from routing_project.storage import (
    file_hash,
    manifest_path,
    read_json,
    timestamp,
    verify_manifest,
    write_json,
    writer_lock,
)


def run_latency(command, gpu_uuid, report_path):
    if processes := gpu_processes(gpu_uuid):
        raise RuntimeError(f"Latency measurement requires a quiet GPU: {processes}")
    monitoring = {"gpu_uuid": gpu_uuid, "started_at": timestamp(), "samples": [], "errors": []}
    stop = threading.Event()
    process = subprocess.Popen(command)

    def monitor():
        while not stop.is_set():
            try:
                others = [row for row in gpu_processes(gpu_uuid) if row["pid"] != process.pid]
                monitoring["samples"].append({"at": timestamp(), "other_processes": others})
                if others:
                    if process.poll() is None:
                        process.terminate()
                    break
            except Exception as exc:
                monitoring["errors"].append(str(exc))
                if process.poll() is None:
                    process.terminate()
                break
            stop.wait(5)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        code = process.wait()
    finally:
        stop.set()
        if process.poll() is None:
            process.terminate()
            process.wait()
        thread.join()
        monitoring["finished_at"] = timestamp()
        monitoring["uncontended_in_samples"] = not monitoring["errors"] and not any(
            row["other_processes"] for row in monitoring["samples"]
        )
        write_json(report_path, monitoring)
    if code or not monitoring["uncontended_in_samples"]:
        raise RuntimeError(
            "Latency measurement interrupted or GPU contention detected; retry with a new --session name"
        )


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--stage", choices=["all", "cached", "latency"], default="all")
    parser.add_argument("--session", default="session-1", help="Name for this latency session")
    parser.add_argument(
        "--smoke-test", action="store_true", help="Check model generation and features on one question"
    )
    args = parser.parse_args()
    if not args.session.replace("-", "").replace("_", "").isalnum():
        parser.error("Session must contain only letters, digits, hyphens, or underscores")
    config = load_config(args.config)
    root = Path(config["_root"])
    os.chdir(root)
    verify_inputs(config)
    if args.smoke_test:
        from routing_project.smoke import check_gsm8k

        check_gsm8k(config)
        return
    output = run_location(config, "results")
    state_path = output / "progress.json"
    state = {"run_id": config["run_id"], "session": args.session, "completed_stages": []}

    def record(stage, status):
        state.update(stage=stage, status=status, updated_at=timestamp())
        if status == "complete" and stage not in state["completed_stages"]:
            state["completed_stages"].append(stage)
        write_json(state_path, state)
        print({"stage": stage, "status": status}, flush=True)

    def command(module, *arguments):
        return [
            sys.executable,
            "-u",
            "-m",
            f"routing_project.{module}",
            "--config",
            config["_path"],
            *arguments,
        ]

    def run(stage, module, *arguments):
        record(stage, "running")
        subprocess.run(command(module, *arguments), check=True)
        record(stage, "complete")

    with writer_lock(state_path):
        software = environment()
        execution = {
            "run_id": config["run_id"],
            "software": software,
            "sources": {
                str(p.relative_to(root)): file_hash(p)
                for p in sorted((root / "routing_project").glob("*.py"))
            },
        }
        execution["sources"]["scripts/run_experiments.py"] = file_hash(Path(__file__))
        execution_path = output / "execution.json"
        if execution_path.exists():
            previous = read_json(execution_path)
            if any(previous.get(key) != value for key, value in execution.items()):
                raise ValueError("Code or environment changed; use a fresh results/data/artifacts location")
        else:
            write_json(execution_path, execution)
        if state_path.exists():
            state["completed_stages"] = read_json(state_path)["completed_stages"]

        def interrupted(signum, frame):
            raise SystemExit(128 + signum)

        handler = signal.signal(signal.SIGTERM, interrupted)
        try:
            if manifest_path(config).exists():
                verify_manifest(config)
            elif args.stage == "latency":
                raise ValueError("Run --stage cached to train and freeze policies before measuring latency")
            gpu_uuid = selected_gpu()
            if args.stage in ("all", "cached"):
                run("input_check", "audit")
                if not manifest_path(config).exists():
                    run("training_generation", "run_modes", "--split", "train", "--modes", "nonthinking")
                    run(
                        "validation_generation",
                        "run_modes",
                        "--split",
                        "validation",
                        "--modes",
                        "nonthinking",
                        "thinking",
                    )
                    run("train_validation_features", "extract_features", "--splits", "train", "validation")
                    run("probe_training", "train_probes")
                    run("policy_freeze", "select_policies")
                run("test_generation", "run_modes", "--split", "test", "--modes", "nonthinking", "thinking")
                run("test_features", "extract_features", "--splits", "test")
                run("completed_artifact_check", "audit", "--complete")
                run("evaluation", "evaluate")
                run("figures", "make_figures")
            if args.stage in ("all", "latency"):
                verify_manifest(config)
                record("latency", "running")
                run_latency(
                    command("benchmark_latency", "--session", args.session),
                    gpu_uuid,
                    output / "latency_sessions" / f"{args.session}_gpu_monitor.json",
                )
                record("latency", "complete")
                run("figures", "make_figures")
            record("finished", "complete")
            print({"results": str(output)}, flush=True)
        except BaseException as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"
            record(state.get("stage", "initialization"), "failed")
            raise
        finally:
            signal.signal(signal.SIGTERM, handler)


if __name__ == "__main__":
    main()
