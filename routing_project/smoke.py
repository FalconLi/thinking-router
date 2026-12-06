"""Bounded model checks that write no experiment responses or policy artifacts."""

import copy
import gc
from pathlib import Path

import numpy as np

from .backends import HFBackend
from .gpu import selected_gpu
from .modeling import build_prompt_ids, extract_batch, seed_for
from .prepare_data import questions
from .storage import write_json

TOKEN_LIMIT = 64


def _check(backend, config, row, feature):
    records = []
    for mode in ("nonthinking", "thinking"):
        prompt = build_prompt_ids(backend.tokenizer, row["question"], mode)
        output = backend.generate_one(prompt, mode, seed_for(row["id"], mode))
        if not output["token_ids"] or len(output["token_ids"]) > TOKEN_LIMIT:
            raise ValueError("Invalid smoke-check continuation")
        record = {
            "model": config["model"]["name"],
            "dataset": config["dataset"]["name"],
            "mode": mode,
            "generated_tokens": len(output["token_ids"]),
        }
        records.append(record)
        print(record, flush=True)
    vector = feature()
    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("Invalid smoke-check feature")
    return records


def check_gsm8k(config):
    import torch

    selected_gpu(require_idle=False)
    bounded = copy.deepcopy(config)
    bounded["generation"]["max_new_tokens"] = TOKEN_LIMIT
    backend = HFBackend(bounded)
    row = questions(config, "train")[0]
    records = _check(
        backend,
        bounded,
        row,
        lambda b=backend, text=row["question"]: extract_batch(b.model, b.tokenizer, [text]),
    )
    write_json(
        Path(config["_root"]) / "results/smoke/gsm8k.json", {"checks": records, "token_limit": TOKEN_LIMIT}
    )
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    print({"smoke_test": "passed", "generation_checks": len(records)}, flush=True)


def check_generalization():
    import torch

    from . import generalization as study

    configs = study.prepare()
    selected_gpu(require_idle=False)
    records = []
    for model in study.MODELS:
        targets = [c for c in configs.values() if c["model_key"] == model]
        bounded = copy.deepcopy(targets[0])
        bounded["generation"]["max_new_tokens"] = TOKEN_LIMIT
        backend = HFBackend(bounded)
        study.fix_template(model, backend.tokenizer)
        for config in targets:
            backend.config = copy.deepcopy(config)
            backend.config["generation"]["max_new_tokens"] = TOKEN_LIMIT
            split = "test" if config["dataset_key"] == "svamp" else "train"
            row = questions(config, split)[0]
            records += _check(
                backend,
                backend.config,
                row,
                lambda c=config, r=row, b=backend: study.one_feature(c, b, r["question"]),
            )
        del backend
        gc.collect()
        torch.cuda.empty_cache()
    write_json(Path("results/smoke/generalization.json"), {"checks": records, "token_limit": TOKEN_LIMIT})
    print({"smoke_test": "passed", "generation_checks": len(records)}, flush=True)
