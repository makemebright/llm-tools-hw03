"""Rename one unavailable function in the demonstration, keeping the query unchanged."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from common import (
    digest,
    file_sha,
    get_tokenizer,
    load,
    read_rows,
    save,
    user_text,
    write_rows,
)
from metrics import check_predictions
from prepare import require
from score import norm_calls

ROOT = Path(__file__).parent


def names(items):
    return {item["name"] for item in items or []}


def build(train, dev, plans, matched):
    """Select all out-of-inventory calls. No dev labels are needed."""
    check_predictions(matched, dev)
    pool = {r["id"]: r for r in train}
    calls = {p["id"]: p["calls"] for p in matched}
    cases = []
    for r in dev:
        i = r["id"]
        missing = names(calls[i]) - names(r["tools"])
        if not missing:
            continue
        require(len(missing) == 1, "Ожидается одно недоступное имя")
        old = next(iter(missing))
        new = f"action_{701 + len(cases)}"
        demo = pool[plans[i]["matched"]]
        require(old in names(demo["tools"]), "Имени нет в демонстрации")
        require(new not in user_text(r) + user_text(demo), "Имя уже встречалось")
        edited = deepcopy(demo)
        for obj in edited["tools"] + edited["answers"]:
            if obj["name"] == old:
                obj["name"] = new
        request = {k: r[k] for k in ("id", "query", "tools")}
        cases.append((request, demo, edited, old, new))
    return cases


def summarize(cases, matched, results):
    gpu = {p["id"]: p["calls"] for p in matched}
    expected = [
        {"id": r["id"] + suffix} for r, *_ in cases for suffix in ("_orig", "_edit")
    ]
    check_predictions(results, expected)
    calls = {p["id"]: p["calls"] for p in results}
    data = []
    for row, demo, _, old, new in cases:
        i = row["id"]
        before, after = calls[i + "_orig"], calls[i + "_edit"]
        data.append(
            {
                "id": i,
                "demo": demo["id"],
                "used_in_demo_answer": old in names(demo["answers"]),
                "cpu_matches_gpu": norm_calls(before) == norm_calls(gpu[i]),
                "cpu_called_old": old in names(before),
                "tracks": old in names(before) and new in names(after),
                "after": (
                    "invalid"
                    if after is None
                    else "abstain"
                    if not after
                    else "new"
                    if new in names(after)
                    else "old"
                    if old in names(after)
                    else "other"
                ),
            }
        )
    return data


def run(adapter, output):
    import torch

    from predict import generate, load_model

    torch.manual_seed(2603)
    weights = file_sha(adapter / "adapter_model.safetensors")
    require(
        weights == load("diagnostics.json")["results"]["full"]["train"]["weights_sha"],
        "Нужен адаптер v1",
    )
    matched = read_rows(ROOT / "matched.jsonl")
    cases = build(
        read_rows("data/train.jsonl"),
        read_rows("data/dev.jsonl"),
        load(ROOT / "assignment.json"),
        matched,
    )
    tk = get_tokenizer()
    model = load_model(str(adapter))
    results = []
    start = perf_counter()
    for r, demo, edit, _, _ in cases:
        for suffix, sample in [("_orig", demo), ("_edit", edit)]:
            (trace,) = generate(model, tk, [r], demos=[sample], batch_size=1)
            require(not trace["hit_limit"], "Исчерпан лимит генерации")
            results.append({"id": r["id"] + suffix, "calls": trace["calls"]})
        print(r["id"], "·", len(results), "ответов", flush=True)
    write_rows(output, results)
    save(
        output.with_suffix(".json"),
        {
            "weights": weights,
            "predict": file_sha("predict.py"),
            "inputs": digest(cases),
            "outputs": file_sha(output),
            "torch": str(torch.__version__),
            "device": str(next(model.parameters()).device),
            "dtype": str(next(model.parameters()).dtype),
            "seconds": perf_counter() - start,
            "cases": summarize(cases, matched, results),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=Path("adapter"))
    parser.add_argument("--output", type=Path, default=Path("runs/renamed.jsonl"))
    args = parser.parse_args()
    require(args.output.suffix == ".jsonl", "Нужен выходной файл .jsonl")
    run(args.adapter, args.output)
