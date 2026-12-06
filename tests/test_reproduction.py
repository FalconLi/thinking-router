"""Exercise public evaluation and transfer paths using tiny synthetic caches."""

import copy
import json
import os
import tarfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from routing_project import generalization as study
from routing_project import gpu
from routing_project.config import load_config, location, run_location
from routing_project.evaluate import evaluate
from routing_project.experiment_data import load_split, save_features
from routing_project.make_figures import make_figures
from routing_project.run_modes import cache_path
from routing_project.select_policies import select
from routing_project.storage import atomic_text, read_json, verify_manifest, write_json
from routing_project.train_probes import train

BASE = yaml.safe_load((Path(__file__).parents[1] / "configs/experiment.yaml").read_text())


def configuration(root, name, model, dataset, size):
    config = copy.deepcopy(BASE)
    config["model"] = dict(zip(("name", "revision"), study.MODELS[model], strict=True))
    config["data"].update(train_size=size, validation_size=4, test_size=4, latency_size=2, warmup_size=2)
    config["training"].update(sizes=[size], subset_seeds=[13], c_grid=[0.01, 1.0])
    config["statistics"]["bootstrap_samples"] = 30
    config.update(cell=name, model_key=model, dataset_key=dataset)
    config["paths"] = {
        "data": str(study.DATA_ROOT / dataset),
        "artifacts": str(study.ARTIFACT_ROOT),
        "results": str(study.ROOT),
    }
    if name == "source":
        config["paths"] = {
            "data": "data/source",
            "artifacts": "artifacts/source",
            "results": "results/source",
        }
    path = root / ("configs/experiment.yaml" if name == "source" else f"configs/{name}.json")
    write_json(path, config)
    return load_config(path)


def cache_inputs(config):
    size = config["data"]["train_size"]
    for split, count in (("train", size), ("validation", 4), ("test", 4)):
        if config["dataset_key"] == "svamp" and split != "test":
            continue
        rows = [
            {
                "id": f"{config['dataset_key']}/{split}/{i}",
                "split": split,
                "question": f"{'simple apples' if i % 2 else 'complex oranges'} problem {i}",
                "gold_number": "2",
            }
            for i in range(count)
        ]
        ids = [r["id"] for r in rows]
        text = "".join(json.dumps(r) + "\n" for r in rows)
        atomic_text(location(config, "data", "questions", f"{split}.jsonl"), text)
        write_json(location(config, "data", "splits", f"{split}.json"), ids)
        if split == "train":
            write_json(location(config, "data", "splits", "warmup.json"), ids[:2])
            write_json(location(config, "data", "splits", "subsets.json"), {f"n{size}_full": ids})
        if split == "test":
            write_json(location(config, "data", "splits", "latency.json"), ids[:2])
        dimension = {"qwen": 3, "smol": 4, "qwen4b": 5}[config["model_key"]]
        vectors = np.tile(np.arange(count)[:, None] % 2, (1, dimension)).astype(float)
        save_features(config, split, ids, vectors, np.arange(count) + 4, {})
        for mode in ("nonthinking", "thinking"):
            records = [
                {
                    "id": item,
                    "mode": mode,
                    "config_hash": config["run_id"],
                    "correct": bool(i % 2) if mode == "nonthinking" else True,
                    "parse_status": "parsed",
                    "truncated": False,
                    "token_count": 2 if mode == "nonthinking" else 8,
                    "generated_token_ids": [1, 2] if mode == "nonthinking" else [1] * 8,
                    "raw_output": "",
                    "thinking_segment": "",
                    "final_answer_segment": "2",
                }
                for i, item in enumerate(ids)
            ]
            atomic_text(cache_path(config, split, mode), "".join(json.dumps(r) + "\n" for r in records))


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text("")
    source = configuration(tmp_path, "source", "qwen", "gsm8k", 8)
    cache_inputs(source)
    train(source)
    select(source)
    configs = {}
    for cell in [study.REFERENCE, *study.CELLS]:
        model, dataset = cell.split("-")[:2]
        size = 8 if cell == "qwen-svamp" else 4
        config = configuration(tmp_path, cell, model, dataset, size)
        configs[cell] = config
        cache_inputs(config)
    write_json(study.ROOT / "batch_manifest.json", {"files": {}})
    monkeypatch.setattr(study, "STATE", {})
    return source, configs


def test_all_cached_analyses_and_figures(prepared):
    source, _ = prepared
    evaluate(source)
    make_figures(source)
    tables = run_location(source, "results", "tables")
    assert (tables / "generation_modes.csv").exists()
    assert (tables / "selected_policies.csv").exists()
    assert (tables / "learning_curve_summary.csv").exists()
    assert (run_location(source, "results", "figures") / "routing_tradeoff.pdf").exists()


def test_transfer_freeze_evaluation_and_archive(prepared):
    source, configs = prepared
    with pytest.raises(ValueError, match="frozen"):
        study.global_gate()
    for cell in study.FITTED:
        train(configs[cell])
        select(configs[cell])
    study.freeze_all(configs)
    study.global_gate()
    assert study.source_gsm(configs, "qwen")["run_id"] == source["run_id"]
    for cell in study.CELLS:
        config = configs[cell]
        verify_manifest(config)
        evaluate(config, analyses=("modes", "routing"))
        study.evaluate_transfers(configs, config)
        assert run_location(config, "results", "tables", "generalization_transfers.csv").exists()
    selected = read_json(study.policy_dir(configs["qwen-svamp"]) / "selected.json")
    assert all(p["transfer_source_run"] == source["run_id"] for p in selected)
    assert max(p["training_size"] for p in selected) == 8
    study.report_and_archive(configs)
    with tarfile.open(study.ARCHIVE) as archive:
        names = archive.getnames()
    assert any(name.startswith("data/generalization/") for name in names)
    assert any(name.startswith("artifacts/generalization/") for name in names)
    assert "results/generalization/comparison.csv" in names
    assert not any("e1_" in name or "e2_" in name or "e4_" in name for name in names)


def test_live_policy_outputs_and_resume(prepared, monkeypatch):
    _, configs = prepared
    config = configs["qwen-arc"]
    train(config)
    select(config)
    monkeypatch.setattr(study, "global_gate", lambda: None)
    data = load_split(config, "test")
    positions = {item: i for i, item in enumerate(data["ids"])}

    @contextmanager
    def monitor(_):
        class Monitor:
            def check(self):
                pass

        yield Monitor()

    def execute(config, backend, policy, row):
        i = positions.get(row["id"], 0)
        score = None
        if policy.kind == "threshold":
            score = policy.score(row["question"], data["hidden"][i])
        mode = policy.choose_mode(score)
        record = dict(data["nt" if mode == "nonthinking" else "t"][i])
        record.update(
            id=row["id"],
            method=policy.method,
            mode=mode,
            end_to_end_seconds=1.0,
            routing_seconds=0.1,
            generation_seconds=0.9,
        )
        return record

    monkeypatch.setattr(study, "GpuMonitor", monitor)
    monkeypatch.setattr(study, "live_execute", execute)
    study.latency(config, object())
    path = run_location(config, "results", "tables", "latency_summary.csv")
    frame = pd.read_csv(path)
    assert len(frame) == 4
    assert set(frame.questions) == {2}
    assert "mean_generation_seconds" in frame
    study.latency(config, object())


def test_gpu_monitor_ignores_unselected_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    def output(command, **kwargs):
        if "--query-gpu=uuid" in command:
            return "GPU-selected\n"
        if "--query-compute-apps=gpu_uuid,pid" in command:
            return f"GPU-other, 10\nGPU-selected, {os.getpid()}\n"
        assert command[command.index("--id") + 1] == "GPU-selected"
        return "20, 5000\n"

    monkeypatch.setattr(gpu.subprocess, "check_output", output)
    assert study.gpu_sample()["other_processes"] == []
