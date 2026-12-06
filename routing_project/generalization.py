"""Detached, resumable eight-cell generalization study using the shared router method."""

import argparse
import copy
import gc
import json
import os
import signal
import subprocess
import tarfile
import threading
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .backends import HFBackend
from .config import canonical_hash, environment, load_config, location, run_id, run_location
from .evaluate import evaluate, quality_metrics, save_table
from .experiment_data import load_features, load_split, save_features
from .generalization_grading import GRADER_VERSION, grade_generalization_response
from .gpu import gpu_processes, selected_gpu, selected_gpu_uuid
from .grading import normalize_number
from .modeling import PROMPT, build_prompt_ids, common_prefix_ids, seed_for
from .policies import Policy, choose_policy, nonthinking_weights
from .prepare_data import questions, verify_inputs
from .run_modes import cache_path
from .select_policies import json_finite, policy_dir, scores_for, select
from .stats import bootstrap_indices, bootstrap_metrics, interval, metrics, with_intervals
from .storage import (
    append_jsonl,
    atomic_text,
    file_hash,
    index_rows,
    manifest_path,
    read_json,
    read_jsonl,
    timestamp,
    verify_manifest,
    write_json,
    write_manifest,
    writer_lock,
)
from .train_probes import train

ROOT = Path("results/generalization")
DATA_ROOT = Path("data/generalization")
ARTIFACT_ROOT = Path("artifacts/generalization")
ARC_ROOT = Path("datasets/arc-challenge")
ARCHIVE = Path("results/generalization.tar.gz")
SESSION = "generalization"
MODELS = {
    "qwen": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "smol": ("HuggingFaceTB/SmolLM3-3B", "a07cc9a04f16550a088caea529712d1d335b0ac1"),
    "qwen4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
}
ARC_REV = "210d026faf9955653af8916fad021475a3f00453"
SVAMP_REV = "78e727689e1c1bebfc4be39c446898e8e10b0518"
SVAMP_HASH = "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"
CELLS = [
    "qwen-arc",
    "qwen-svamp",
    "smol-gsm8k",
    "smol-arc",
    "smol-svamp",
    "qwen4b-gsm8k",
    "qwen4b-arc",
    "qwen4b-svamp",
]
REFERENCE = "qwen-gsm8k-reference"
FITTED = ["qwen-arc", REFERENCE, "smol-gsm8k", "smol-arc", "qwen4b-gsm8k", "qwen4b-arc"]
MODES = ("nonthinking", "thinking")
STATE = {}


def pin(path, value):
    if Path(path).exists():
        if read_json(path) != value:
            raise ValueError(f"Immutable input changed: {path}")
    else:
        write_json(path, value)


def emit(stage, cell=None, **extra):
    STATE.update(state="RUNNING", stage=stage, updated_utc=timestamp(), **extra)
    if cell is not None:
        STATE["cell"] = cell
    write_json(ROOT / "status.json", STATE)
    print(json.dumps({"stage": stage, "cell": cell, **extra}), flush=True)


def progress(cell, kind, key, value):
    record = STATE.setdefault("cells", {}).setdefault(cell, {})
    record.setdefault(kind, {})[key] = value


def named_configs():
    return {cell: load_config(ROOT / "configs" / f"{cell}.json") for cell in [REFERENCE, *CELLS]}


def verify_files(manifest):
    for path, expected in manifest["files"].items():
        if file_hash(path) != expected:
            raise ValueError(f"Frozen file changed: {path}")


def verify_batch():
    verify_files(read_json(ROOT / "batch_manifest.json"))


def global_gate():
    path = ROOT / "policy_freeze.json"
    if not path.exists():
        raise ValueError("All policies must be frozen before test generation or SVAMP scoring")
    verify_batch()
    verify_files(read_json(path))


def write_questions(dataset, splits):
    base = DATA_ROOT / dataset
    for split, rows in splits.items():
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate {dataset}/{split} IDs")
        pin(base / "splits" / f"{split}.json", ids)
        text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        path = base / "questions" / f"{split}.jsonl"
        if path.exists() and path.read_text() != text:
            raise ValueError(f"Question inputs changed: {path}")
        if not path.exists():
            atomic_text(path, text)
    if dataset != "svamp":
        groups = [set(r["id"] for r in splits[s]) for s in ("train", "validation", "test")]
        assert not any(groups[i] & groups[j] for i in range(3) for j in range(i))
        pin(base / "splits/subsets.json", {"n1000_full": [r["id"] for r in splits["train"]]})
    test_ids = [r["id"] for r in splits["test"]]
    latency = np.random.default_rng(31415).choice(test_ids, 100, replace=False).tolist()
    pin(base / "splits/latency.json", latency)
    pin(base / "splits/warmup.json", [r["id"] for r in splits["train"][:5]])


def prepare(local_files_only=False):
    """Prepare immutable data/configs without decoding any test response."""
    import pyarrow.parquet as pq
    from transformers import AutoConfig, AutoTokenizer

    if (ROOT / "batch_manifest.json").exists():
        verify_batch()
        return named_configs()
    base = load_config("configs/experiment.yaml")
    verify_inputs(base)
    assert base["generation"]["max_new_tokens"] == 16384
    all_train = {r["id"]: r for r in read_jsonl("data/questions/train.jsonl")}
    all_val = {r["id"]: r for r in read_jsonl("data/questions/validation.jsonl")}
    train_ids = read_json("data/splits/subsets.json")["n1000_s13"]
    val_ids = read_json("data/splits/validation.json")[:299]
    gsm = {
        "train": [all_train[i] for i in train_ids],
        "validation": [all_val[i] for i in val_ids],
        "test": read_jsonl("data/questions/test.jsonl"),
    }
    assert [len(gsm[k]) for k in ("train", "validation", "test")] == [1000, 299, 1319]
    arc = {}
    for split, count in (("train", 1119), ("validation", 299), ("test", 1172)):
        path = ARC_ROOT / f"{split}.parquet"
        raw = pq.read_table(path).to_pylist()
        assert len(raw) == count
        if split == "train":
            raw = [raw[i] for i in np.random.default_rng(42).permutation(count)[:1000]]
        arc[split] = []
        for r in raw:
            choices = list(r["choices"]["text"])
            labels = list(r["choices"]["label"])
            options = "\n".join(f"{i}. {t}" for i, t in enumerate(choices, 1))
            arc[split].append(
                {
                    "id": r["id"],
                    "split": split,
                    "question": f"{r['question']}\n{options}\nGive the option number.",
                    "gold_number": str(labels.index(r["answerKey"]) + 1),
                    "choices": choices,
                }
            )
    svamp_file = Path("datasets/svamp.json")
    assert file_hash(svamp_file) == SVAMP_HASH
    svamp = [
        {
            "id": r["ID"],
            "split": "test",
            "question": r["Body"].strip() + "\n" + r["Question"].strip(),
            "gold_number": str(normalize_number(str(r["Answer"]))),
        }
        for r in read_json(svamp_file)
    ]
    assert len(svamp) == 1000 and all(r["gold_number"] != "None" for r in svamp)
    datasets = {"gsm8k": gsm, "arc": arc, "svamp": {"test": svamp, "train": gsm["train"][:5]}}
    for dataset, splits in datasets.items():
        write_questions(dataset, splits)
    source_hashes = {str(p): file_hash(p) for p in sorted(Path("routing_project").glob("*.py"))}
    dataset_configs = {
        "gsm8k": base["dataset"],
        "arc": {"name": "allenai/ai2_arc", "config": "ARC-Challenge", "revision": ARC_REV},
        "svamp": {"name": "arkilpatel/SVAMP", "revision": SVAMP_REV, "sha256": SVAMP_HASH},
    }
    configs = {}
    for cell in [REFERENCE, *CELLS]:
        model, dataset = cell.split("-")[:2]
        ntrain = base["data"]["train_size"] if cell == "qwen-svamp" else 1000
        config = {
            k: copy.deepcopy(base[k])
            for k in ("schema_version", "generation", "training", "policy", "statistics")
        }
        config.update(
            model=dict(zip(("name", "revision"), MODELS[model], strict=True)),
            dataset=dataset_configs[dataset],
            backend="hf",
            precision="bfloat16",
            device="cuda:0",
            prompt_version="boxed-v1",
            grader_version=GRADER_VERSION,
            cell=cell,
            model_key=model,
            dataset_key=dataset,
            template_date="19 November 2026",
            implementation_hash=canonical_hash(source_hashes),
            software=environment(),
            seed_namespace="question_id" if cell == REFERENCE else dataset,
            transfer_only=dataset == "svamp",
            paths={
                "data": str(DATA_ROOT / dataset),
                "artifacts": str(ARTIFACT_ROOT),
                "results": str(ROOT),
            },
            features={"batch_size": 1},
            data={
                "train_size": ntrain,
                "validation_size": 299,
                "test_size": len(datasets[dataset]["test"]),
                "warmup_size": 5,
                "latency_size": 100,
                "latency_seed": 31415,
            },
        )
        config["training"].update(sizes=[ntrain], subset_seeds=[13])
        config["run_id"] = run_id(config)
        pin(ROOT / "configs" / f"{cell}.json", config)
        configs[cell] = load_config(ROOT / "configs" / f"{cell}.json")
    # Tokenizer/context preflight covers all held-out inputs without looking at model responses.
    preflight_info = {}
    for model, (repo, revision) in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=local_files_only)
        fix_template(model, tokenizer)
        model_config = AutoConfig.from_pretrained(repo, revision=revision, local_files_only=local_files_only)
        longest = 0
        for splits in datasets.values():
            for rows in splits.values():
                for row in rows:
                    pair = [build_prompt_ids(tokenizer, row["question"], mode) for mode in MODES]
                    assert pair[0] != pair[1]
                    longest = max(longest, *(len(p) for p in pair))
        assert longest + 16384 <= model_config.max_position_embeddings
        preflight_info[model] = {
            "max_input_tokens": longest,
            "context_limit": model_config.max_position_embeddings,
        }
    files = [
        *source_hashes,
        "configs/experiment.yaml",
        "datasets/svamp.json",
    ]
    files += [str(p) for p in (ROOT / "configs").glob("*.json")]
    files += [str(p) for p in DATA_ROOT.rglob("*") if p.is_file()]
    files += [str(p) for p in ARC_ROOT.glob("*.parquet")]
    pin(
        ROOT / "batch_manifest.json",
        {
            "created_at": timestamp(),
            "session": SESSION,
            "cells": CELLS,
            "reference": REFERENCE,
            "generation_total": sum(2 * c["data"]["test_size"] for c in configs.values())
            + sum(
                configs[c]["data"]["train_size"] + 2 * configs[c]["data"]["validation_size"] for c in FITTED
            ),
            "source_generation_total": base["data"]["train_size"] + 2 * base["data"]["validation_size"],
            "latency_total": len(CELLS) * 400,
            "preflight": preflight_info,
            "files": {p: file_hash(p) for p in files},
            "protocol": "Boxed-answer prompt, conclusion parser v2, frozen policies before test scoring, HF batch 1",
        },
    )
    return configs


def fix_template(model, tokenizer):
    # Pin the template clock to reproduce the prompt used in the experiments.
    if model == "smol":
        tokenizer.chat_template = tokenizer.chat_template.replace(
            'strftime_now("%d %B %Y")', '"19 November 2026"'
        )


def backend_for(config):
    backend = HFBackend(config)
    fix_template(config["model_key"], backend.tokenizer)
    resolved = {m: backend.resolved_generation_config(m).to_dict() for m in MODES}
    assert all(r["max_new_tokens"] == 16384 for r in resolved.values())
    pin(run_location(config, "results", "resolved_generation.json"), resolved)
    return backend


def feature_ids(config, tokenizer, question):
    if config["model_key"].startswith("qwen"):
        return common_prefix_ids(tokenizer, question)
    text = "<|im_start|>user\n" + PROMPT.format(question=question) + "<|im_end|>\n<|im_start|>assistant\n"
    return tokenizer.encode(text, add_special_tokens=False)


def one_feature(config, backend, question):
    import torch

    ids = feature_ids(config, backend.tokenizer, question)
    with torch.inference_mode():
        x = torch.tensor([ids], device=backend.model.device)
        result = backend.model.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
        vector = result.last_hidden_state[0, -1].float().cpu().numpy()
    if not np.isfinite(vector).all():
        raise ValueError("Nonfinite feature")
    return vector


def features(config, split, backend):
    if split == "test":
        global_gate()
    cell = config["cell"]
    rows = questions(config, split)
    path = location(config, "data", "features", config["run_id"], f"{split}.npz")
    if path.exists():
        vectors, lengths = load_features(config, split, [r["id"] for r in rows])
        assert len(vectors) == len(rows) and np.isfinite(vectors).all()
        return
    emit("features", cell, split=split, questions=len(rows))
    vectors = [one_feature(config, backend, r["question"]) for r in rows]
    lengths = [len(backend.tokenizer.encode(r["question"], add_special_tokens=False)) for r in rows]
    save_features(
        config,
        split,
        [r["id"] for r in rows],
        np.stack(vectors),
        lengths,
        {"batch_size": 1, "model": config["model"], "template_date": config["template_date"]},
    )


def response_seed(config, row, mode):
    key = row["id"] if config["seed_namespace"] == "question_id" else f"{config['dataset_key']}/{row['id']}"
    return seed_for(key, mode, config["generation"]["base_seed"])


def grade(config, tokenizer, row, mode, ids, stops, prompt):
    return grade_generalization_response(
        ids,
        tokenizer,
        row["gold_number"],
        stops,
        config["generation"]["max_new_tokens"],
        config["dataset_key"],
        choices=row.get("choices"),
        prompt_in_thinking=mode == "thinking" and "<think>" in tokenizer.decode(prompt[-12:]),
    )


def validate_cached(config, row, mode, cached, tokenizer):
    prompt = build_prompt_ids(tokenizer, row["question"], mode)
    assert cached["id"] == row["id"] and cached["mode"] == mode
    assert cached["seed"] == response_seed(config, row, mode)
    assert cached["prompt_hash"] == canonical_hash(prompt)
    assert cached["config_hash"] == config["run_id"]


def generate(config, split, modes, backend):
    if split == "test":
        global_gate()
    verify_batch()
    cell = config["cell"]
    rows = questions(config, split)
    for mode in modes:
        path = cache_path(config, split, mode)
        existing = read_jsonl(path, recover=True)
        indexed = index_rows(existing)
        row_map = {r["id"]: r for r in rows}
        assert set(k[0] for k in indexed) <= set(row_map)
        for r in existing:
            validate_cached(config, row_map[r["id"]], mode, r, backend.tokenizer)
        progress(cell, "generations", f"{split}/{mode}", len(existing))
        emit("generation", cell, split=split, mode=mode, done=len(existing), total=len(rows))
        for row in rows:
            if (row["id"],) in indexed:
                continue
            prompt = build_prompt_ids(backend.tokenizer, row["question"], mode)
            seed = response_seed(config, row, mode)
            output = backend.generate_one(prompt, mode, seed)
            record = {
                "id": row["id"],
                "split": split,
                "mode": mode,
                "config_hash": config["run_id"],
                "backend": "hf",
                "seed": seed,
                "prompt_hash": canonical_hash(prompt),
                "elapsed_seconds": output["elapsed_seconds"],
                "recorded_at": timestamp(),
                "batch_size": 1,
                **grade(config, backend.tokenizer, row, mode, output["token_ids"], backend.stop_ids, prompt),
            }
            append_jsonl(path, record)
            indexed[(row["id"],)] = record
            progress(cell, "generations", f"{split}/{mode}", len(indexed))
            emit("generation", cell, split=split, mode=mode, done=len(indexed), total=len(rows))


def selected_main(config):
    selected = read_json(policy_dir(config) / "selected.json")
    full = max(r["training_size"] for r in selected)
    return [r for r in selected if r["training_size"] in (0, full)]


def source_gsm(configs, model):
    return load_config("configs/experiment.yaml") if model == "qwen" else configs[f"{model}-gsm8k"]


def freeze_svamp(config, source):
    if manifest_path(config).exists():
        verify_manifest(config)
        return
    verify_manifest(source)
    selected = selected_main(source)
    candidates = read_json(policy_dir(source) / "candidates.json")
    for p in selected:
        p.update(transfer_source_run=source["run_id"], selection_scope="source_gsm8k_validation_only")
    out = policy_dir(config)
    write_json(out / "selected.json", selected)
    write_json(out / "candidates.json", {p["id"]: candidates[p["id"]] for p in selected})
    files = [Path(config["_path"]), out / "selected.json", out / "candidates.json", manifest_path(source)]
    files += [Path(config["_root"]) / p["pipeline"] for p in selected if p.get("pipeline")]
    files += list(location(config, "data", "splits").glob("*.json"))
    write_manifest(config, files)


def controller_config(configs, dataset):
    return configs[REFERENCE if dataset == "gsm8k" else f"qwen-{dataset}"]


def score_transfer(configs, target, split, policy, reader):
    data = load_split(target, split)
    if reader == "qwen":
        source_config = controller_config(configs, target["dataset_key"])
        vectors, lengths = load_features(source_config, split, data["ids"])
        data = {**data, "hidden": vectors, "length": lengths}
    return scores_for(target, policy, data)


def freeze_transfers(configs):
    output = ROOT / "transfer_policies.json"
    if output.exists():
        return
    result = {}
    for cell in CELLS:
        target = configs[cell]
        sources = [("source_qwen", source_gsm(configs, "qwen"), "qwen")]
        if target["model_key"] != "qwen" and target["dataset_key"] in {"arc", "svamp"}:
            sources.append(("same_model_gsm8k", source_gsm(configs, target["model_key"]), "native"))
        policies = []
        for label, source, reader in sources:
            verify_manifest(source)
            for p in selected_main(source):
                if not p["primary"]:
                    continue
                policy = {
                    **p,
                    "transfer_name": label + "_frozen_" + p["feature_type"],
                    "transfer_type": "frozen_router",
                    "reader": reader,
                    "source_run": source["run_id"],
                }
                policies.append(policy)
                if target["dataset_key"] != "svamp":
                    validation = load_split(target, "validation")
                    scores = score_transfer(configs, target, "validation", policy, reader)
                    calibrated, _ = choose_policy(
                        validation, scores, p["feature_type"], target["policy"]["primary_tolerance"]
                    )
                    if p.get("status") == "single_class":
                        calibrated = {"kind": "always_thinking"}
                    policies.append(
                        {
                            **policy,
                            **calibrated,
                            "transfer_name": label + "_calibrated_" + p["feature_type"],
                            "transfer_type": "threshold_only",
                            "calibration_questions": len(scores),
                        }
                    )
        result[cell] = policies
    write_json(output, json_finite(result))


def freeze_all(configs):
    if (ROOT / "policy_freeze.json").exists():
        global_gate()
        return
    for cell in FITTED:
        verify_manifest(configs[cell])
    for model in MODELS:
        freeze_svamp(configs[f"{model}-svamp"], source_gsm(configs, model))
    freeze_transfers(configs)
    files = [ROOT / "transfer_policies.json", ROOT / "batch_manifest.json"]
    for config in configs.values():
        manifest = verify_manifest(config)
        files += [manifest_path(config), *(Path(p) for p in manifest["files"])]
    source = source_gsm(configs, "qwen")
    source_manifest = verify_manifest(source)
    files += [manifest_path(source), *(Path(p) for p in source_manifest["files"])]
    files = sorted({Path(p).resolve().relative_to(Path.cwd()) for p in files})
    pin(
        ROOT / "policy_freeze.json",
        {
            "created_at": timestamp(),
            "files": {str(p): file_hash(p) for p in files},
            "test_outputs_seen": False,
            "svamp_outputs_unsealed": False,
        },
    )
    global_gate()


def evaluate_transfers(configs, config):
    global_gate()
    data = load_split(config, "test")
    indices = bootstrap_indices(
        len(data["ids"]), config["statistics"]["bootstrap_samples"], config["statistics"]["bootstrap_seed"]
    )
    rows, per_question = [], {"id": data["ids"]}
    for p in read_json(ROOT / "transfer_policies.json")[config["cell"]]:
        scores = score_transfer(configs, config, "test", p, p["reader"])
        weights = nonthinking_weights(p, scores)
        row = {
            "transfer": p["transfer_name"],
            "source_run": p["source_run"],
            "type": p["transfer_type"],
            "reader": p["reader"],
            "method": p["feature_type"],
            **with_intervals(
                metrics(data, weights),
                bootstrap_metrics(
                    data,
                    weights,
                    indices,
                    scores if p["feature_type"] != "random" and p.get("status") != "single_class" else None,
                ),
            ),
            **quality_metrics(data, weights),
        }
        rows.append(row)
        per_question[p["transfer_name"] + "_nonthinking"] = weights
    save_table(config, "generalization_transfers", rows)
    save_table(config, "generalization_transfer_decisions", pd.DataFrame(per_question))


def gpu_sample():
    gpu_uuid = selected_gpu_uuid()
    others = [row for row in gpu_processes(gpu_uuid) if row["pid"] != os.getpid()]
    utilization = subprocess.check_output(
        ["nvidia-smi", "--id", gpu_uuid, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).strip()
    return {
        "at": timestamp(),
        "gpu_uuid": gpu_uuid,
        "other_processes": others,
        "utilization_and_memory": utilization,
    }


class GpuMonitor:
    def __init__(self, path):
        self.path = path
        self.stop = threading.Event()
        self.error = None
        self.thread = None

    def sample(self):
        try:
            row = gpu_sample()
            append_jsonl(self.path, row)
            if row["other_processes"]:
                self.error = f"GPU contention: {row['other_processes']}"
        except Exception as exc:
            self.error = str(exc)

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    def __enter__(self):
        self.sample()
        self.check()

        def worker():
            while not self.stop.wait(5):
                self.sample()

        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()


def runtime_policies(config):
    selected = selected_main(config)
    result = {
        "always_thinking": Policy("always_thinking", "always_thinking"),
        "never_thinking": Policy("never_thinking", "never_thinking"),
    }
    for method in ("hidden", "tfidf"):
        record = next(r for r in selected if r["feature_type"] == method and r["primary"])
        pipeline = joblib.load(record["pipeline"]) if record.get("pipeline") else None
        result[method] = Policy(method, record["kind"], record.get("threshold"), pipeline=pipeline)
    return result


def live_execute(config, backend, policy, row):
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    score = None
    if policy.kind == "threshold":
        feature = one_feature(config, backend, row["question"]) if policy.method == "hidden" else None
        score = policy.score(row["question"], feature)
    mode = policy.choose_mode(score)
    torch.cuda.synchronize()
    route_end = time.perf_counter()
    prompt = build_prompt_ids(backend.tokenizer, row["question"], mode)
    output = backend.generate_one(prompt, mode, response_seed(config, row, mode))
    backend.tokenizer.decode(output["token_ids"], skip_special_tokens=False)
    torch.cuda.synchronize()
    end = time.perf_counter()
    return {
        "id": row["id"],
        "method": policy.method,
        "mode": mode,
        "score": score,
        "end_to_end_seconds": end - start,
        "routing_seconds": route_end - start,
        "generation_seconds": end - route_end,
        "config_hash": config["run_id"],
        "seed": response_seed(config, row, mode),
        "prompt_hash": canonical_hash(prompt),
        "recorded_at": timestamp(),
        **grade(config, backend.tokenizer, row, mode, output["token_ids"], backend.stop_ids, prompt),
    }


def latency(config, backend):
    global_gate()
    path = run_location(config, "results", "raw", "latency.jsonl")
    response_count = config["data"]["latency_size"] * 4
    complete = run_location(config, "results", "latency_complete.json")
    if complete.exists():
        assert read_json(complete)["raw_sha256"] == file_hash(path)
        return
    existing = read_jsonl(path, recover=True)
    done = index_rows(existing, ("id", "method"))
    policies = runtime_policies(config)
    names = list(policies)
    latency_rows = {r["id"]: r for r in questions(config, "latency")}
    for cached_row in existing:
        assert cached_row["method"] in policies and cached_row["id"] in latency_rows
        validate_cached(
            config, latency_rows[cached_row["id"]], cached_row["mode"], cached_row, backend.tokenizer
        )
    data = load_split(config, "test")
    positions = {item: i for i, item in enumerate(data["ids"])}
    cached = {mode: {r["id"]: r for r in data["nt" if mode == "nonthinking" else "t"]} for mode in MODES}
    records = {p["feature_type"]: p for p in selected_main(config) if p["primary"]}
    offline = {
        method: nonthinking_weights(records[method], scores_for(config, records[method], data))
        for method in ("hidden", "tfidf")
    }
    monitor_path = run_location(config, "results", "raw", f"gpu_monitor_{int(time.time())}.jsonl")
    with GpuMonitor(monitor_path) as monitor:
        emit("latency_warmup", config["cell"])
        for row in questions(config, "warmup"):
            for policy in policies.values():
                live_execute(config, backend, policy, row)
                monitor.check()
        for i, row in enumerate(questions(config, "latency")):
            for j in range(4):
                name = names[(i + j) % 4]
                if (row["id"], name) in done:
                    continue
                monitor.check()
                result = live_execute(config, backend, policies[name], row)
                monitor.check()
                result["cache_token_match"] = (
                    result["generated_token_ids"] == cached[result["mode"]][row["id"]]["generated_token_ids"]
                )
                if name in offline:
                    result["offline_mode"] = (
                        "nonthinking" if offline[name][positions[row["id"]]] else "thinking"
                    )
                    result["routing_matches_cache"] = result["mode"] == result["offline_mode"]
                else:
                    result["routing_matches_cache"] = True
                append_jsonl(path, result)
                done[(row["id"], name)] = result
                progress(config["cell"], "latency", "responses", len(done))
                emit("latency", config["cell"], done=len(done), total=response_count, method=name)
    monitor.check()
    frame = pd.DataFrame(read_jsonl(path))
    assert len(frame) == response_count
    save_table(
        config,
        "latency_per_question",
        frame.drop(columns=["raw_output", "generated_token_ids", "thinking_segment", "final_answer_segment"]),
    )
    ids = [r["id"] for r in questions(config, "latency")]
    pivot = frame.pivot(index="id", columns="method", values="end_to_end_seconds").loc[ids]
    indices = bootstrap_indices(
        len(ids), config["statistics"]["bootstrap_samples"], config["statistics"]["bootstrap_seed"]
    )
    baseline = pivot["always_thinking"].to_numpy()
    summary = []
    for name, group in frame.groupby("method"):
        times = pivot[name].to_numpy()
        low, high = interval(baseline[indices].mean(1) / times[indices].mean(1))
        summary.append(
            {
                "method": name,
                "questions": len(ids),
                "mean_seconds": float(times.mean()),
                "median_seconds": float(np.median(times)),
                "mean_generation_seconds": float(group.generation_seconds.mean()),
                "accuracy": float(group.correct.mean()),
                "mean_tokens": float(group.token_count.mean()),
                "mean_routing_ms": float(1000 * group.routing_seconds.mean()),
                "speedup": float(baseline.mean() / times.mean()),
                "speedup_ci_low": low,
                "speedup_ci_high": high,
                "cache_token_mismatches": int((~group.cache_token_match).sum()),
                "routing_mismatches": int((~group.routing_matches_cache).sum()),
            }
        )
    save_table(config, "latency_summary", summary)
    write_json(
        complete, {"raw_sha256": file_hash(path), "responses": response_count, "completed_at": timestamp()}
    )


def audit_cell(config, backend):
    global_gate()
    data = load_split(config, "test")
    inputs = {r["id"]: r for r in questions(config, "test")}
    for mode, rows in (("nonthinking", data["nt"]), ("thinking", data["t"])):
        assert len(rows) == config["data"]["test_size"]
        for row in rows:
            assert row["seed"] == response_seed(config, row, mode)
            assert row["token_count"] == len(row["generated_token_ids"])
            assert row["grader_version"] == GRADER_VERSION
            source = inputs[row["id"]]
            validate_cached(config, source, mode, row, backend.tokenizer)
            prompt = build_prompt_ids(backend.tokenizer, source["question"], mode)
            regraded = grade(
                config, backend.tokenizer, source, mode, row["generated_token_ids"], backend.stop_ids, prompt
            )
            for key in (
                "correct",
                "parsed_number",
                "parse_status",
                "token_count",
                "stop_reason",
                "truncated",
            ):
                assert row[key] == regraded[key], (row["id"], mode, key)
    write_json(
        run_location(config, "results", "audit.json"),
        {
            "verified_at": timestamp(),
            "test_pairs": len(data["ids"]),
            "run_id": config["run_id"],
            "nt_unparsed": sum(r["parse_status"] != "parsed" for r in data["nt"]),
            "t_unparsed": sum(r["parse_status"] != "parsed" for r in data["t"]),
            "truncated": sum(r["truncated"] for r in data["nt"] + data["t"]),
            "policy_freeze_sha256": file_hash(ROOT / "policy_freeze.json"),
        },
    )


def report_and_archive(configs):
    global_gate()
    combined = []
    for cell in CELLS:
        config = configs[cell]
        frame = pd.read_csv(run_location(config, "results", "tables", "selected_policies.csv"))
        frame.insert(0, "cell", cell)
        combined.append(frame)
    pd.concat(combined, ignore_index=True).to_csv(ROOT / "comparison.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = pd.concat(combined, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for method in ("always_thinking", "never_thinking", "hidden", "tfidf"):
        group = frame[frame.method == method].set_index("cell").loc[CELLS]
        axes[0].plot(range(8), 100 * group.accuracy, "o-", label=method)
        axes[1].plot(range(8), group.token_saving_pct, "o-", label=method)
    for ax in axes:
        ax.set_xticks(range(8), CELLS, rotation=45, ha="right")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].set_ylabel("Generated token saving vs thinking (%)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "comparison.png", dpi=180)
    fig.savefig(ROOT / "comparison.pdf")
    plt.close(fig)
    paths = [
        p
        for directory in (ROOT, DATA_ROOT, ARTIFACT_ROOT)
        for p in directory.rglob("*")
        if p.is_file()
        and not p.name.endswith(".lock")
        and p.name not in {"status.json", "generalization.log", "artifact_manifest.json"}
    ]
    external = set(read_json(ROOT / "batch_manifest.json")["files"]) | set(
        read_json(ROOT / "policy_freeze.json")["files"]
    )
    paths = sorted({*paths, *(Path(p) for p in external)})
    manifest = {str(p): file_hash(p) for p in paths}
    write_json(ROOT / "artifact_manifest.json", {"created_at": timestamp(), "files": manifest})
    archive = ARCHIVE
    archive.parent.mkdir(exist_ok=True)
    with tarfile.open(archive, "w:gz") as bundle:
        for path in [*paths, ROOT / "artifact_manifest.json"]:
            bundle.add(path, arcname=str(path))
    write_json(
        archive.with_name(archive.name + ".manifest.json"),
        {"archive": str(archive), "sha256": file_hash(archive)},
    )


def prepare_source_router(configs):
    """Build or reuse the GSM8K source router with the original 2,000/500 split."""
    import torch

    from .extract_features import extract
    from .run_modes import generate_split

    source = source_gsm(configs, "qwen")
    if manifest_path(source).exists():
        verify_manifest(source)
        return
    emit("source_router_training", "qwen-gsm8k")
    backend = generate_split(source, "train", ("nonthinking",))
    generate_split(source, "validation", MODES, backend=backend)
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    extract(source, ("train", "validation"))
    gc.collect()
    torch.cuda.empty_cache()
    train(source)
    select(source)


def run():
    import torch

    global STATE
    configs = prepare()
    STATE = (
        read_json(ROOT / "status.json")
        if (ROOT / "status.json").exists()
        else {
            "started_utc": timestamp(),
            "cells": {},
            "generation_total": read_json(ROOT / "batch_manifest.json")["generation_total"],
            "latency_total": read_json(ROOT / "batch_manifest.json")["latency_total"],
        }
    )
    if STATE.get("state") == "COMPLETE":
        global_gate()
        return
    selected_gpu()
    emit("initialization")
    prepare_source_router(configs)
    # All source and target training/validation work precedes every test output.
    if not (ROOT / "policy_freeze.json").exists():
        for model in MODELS:
            targets = [
                configs[c]
                for c in FITTED
                if configs[c]["model_key"] == model and not manifest_path(configs[c]).exists()
            ]
            if not targets:
                continue
            emit("loading_training_model", targets[0]["cell"])
            backend = backend_for(targets[0])
            for config in targets:
                backend.config = config
                for split, modes in (("train", ("nonthinking",)), ("validation", MODES)):
                    generate(config, split, modes, backend)
                    features(config, split, backend)
                emit("fit_and_freeze", config["cell"])
                train(config, all_conditions=True)
                select(config)
            del backend
            gc.collect()
            torch.cuda.empty_cache()
        emit("freeze_all_policies")
        freeze_all(configs)
    global_gate()
    # Qwen test features are computed first for frozen cross-generator controllers.
    for model in MODELS:
        targets = [configs[c] for c in [REFERENCE, *CELLS] if configs[c]["model_key"] == model]
        pending = [c for c in targets if not run_location(c, "results", "complete.json").exists()]
        if not pending:
            continue
        emit("loading_test_model", pending[0]["cell"])
        backend = backend_for(pending[0])
        for config in pending:
            backend.config = config
            generate(config, "test", MODES, backend)
            features(config, "test", backend)
            emit("evaluation", config["cell"])
            audit_cell(config, backend)
            evaluate(config, analyses=("modes", "routing"))
            if config["cell"] != REFERENCE:
                evaluate_transfers(configs, config)
                latency(config, backend)
            write_json(
                run_location(config, "results", "complete.json"),
                {"completed_at": timestamp(), "run_id": config["run_id"]},
            )
            progress(config["cell"], "completion", "complete", True)
            emit("cell_complete", config["cell"])
        del backend
        gc.collect()
        torch.cuda.empty_cache()
    emit("archive")
    report_and_archive(configs)
    STATE.update(state="COMPLETE", stage="complete", completed_utc=timestamp(), updated_utc=timestamp())
    write_json(ROOT / "status.json", STATE)


def main():
    parser = argparse.ArgumentParser(__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument(
        "--smoke-test", action="store_true", help="Check every model and dataset on one question"
    )

    args = parser.parse_args()
    if args.smoke_test:
        from .smoke import check_generalization

        check_generalization()
        return
    ROOT.mkdir(parents=True, exist_ok=True)

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, interrupted)
    with writer_lock(ROOT / "job"):
        try:
            if args.prepare_only:
                configs = prepare()
                manifest = read_json(ROOT / "batch_manifest.json")
                print(
                    json.dumps(
                        {
                            "prepared": list(configs),
                            "generation_responses": manifest["generation_total"],
                            "source_training_responses": manifest["source_generation_total"],
                            "live_responses": manifest["latency_total"],
                        }
                    )
                )
            else:
                run()
        except BaseException as exc:
            STATE.update(
                state="INTERRUPTED" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "FAILED",
                updated_utc=timestamp(),
                reason=f"{type(exc).__name__}: {exc}",
            )
            write_json(ROOT / "status.json", STATE)
            traceback.print_exc()
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    main()
