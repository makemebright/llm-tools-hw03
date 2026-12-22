"""Полный цикл ДЗ. Запускайте из корня проекта, результаты сохраняются в --work."""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

from common import SEED, digest, file_sha, load, read_rows, save, split_dev, write_rows
from design import PILOT_N, VARIANTS, versions
from metrics import check_predictions, evaluate
from prepare import prepare
from score import norm_calls

DEV = Path("data/dev.jsonl")
TEST = Path("data/test_inputs.jsonl")
BASELINES = ["zero", "three"]
CHECKPOINTS = ["half", "full"]


def call(*args):
    print("▶", *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def fit(folder, variant, count, midpoint=False, cpu=False):
    args = ["train.py", "--variant", variant, "--count", count, "--output", folder]
    if midpoint:
        args.append("--midpoint")
    if cpu:
        args.append("--cpu-check")
    call(*args)


def infer(work, name, adapter="none", source=DEV, shots=0, cached=False):
    """Отдельный процесс для каждой модели. Не используем сохранённые ответы чужого прогона."""
    folder = work / name
    folder.mkdir(exist_ok=True, parents=True)
    pred, trace, meta = folder / "answers.jsonl", folder / "trace.jsonl", folder / "result.json"
    weights = (
        "none"
        if adapter == "none"
        else [file_sha(adapter / x) for x in ("adapter_model.safetensors", "adapter_config.json")]
    )
    signature = digest(
        [
            file_sha(source),
            weights,
            shots,
            versions(),
            file_sha("predict.py"),
            file_sha("common.py"),
            file_sha("data/train.jsonl") if shots else None,
        ]
    )
    if meta.exists():
        record = load(meta)
        if record["signature"] != signature or any(
            file_sha(folder / k) != v for k, v in record["hashes"].items()
        ):
            raise ValueError(
                f"Другая конфигурация или повреждение файлов в {folder}. Выберите новый --work."
            )
        print("Проверены сохранённые ответы", name)
    else:
        if cached:
            raise FileNotFoundError(f"Этап не завершён, отсутствует {meta}")
        args = [
            "predict.py",
            "--adapter",
            adapter,
            "--input",
            source,
            "--output",
            pred,
            "--trace",
            trace,
            "--shots",
            shots,
        ]
        call(*args)
        check_predictions(read_rows(pred), read_rows(source))
        files = [pred, trace, trace.with_suffix(".stats.json")]
        save(meta, dict(signature=signature, hashes={p.name: file_sha(p) for p in files}))
    return read_rows(pred)


def choose(work, candidates, tuning, file):
    # Ничья разрешается порядком плана, для контрольных точек — в пользу ранней.
    counts = {
        name: sum(evaluate(read_rows(work / name / "answers.jsonl"), tuning)["correct"])
        for name in candidates
    }
    selected = max(counts, key=counts.get)
    selection = dict(
        selected=selected, correct=counts, n=len(tuning), ids=[r["id"] for r in tuning]
    )
    save(work / file, selection)
    print("Выбор по 200 строкам dev", counts, "→", selected)
    return selected


def match_subset(original, rerun):
    by_id = {p["id"]: norm_calls(p["calls"]) for p in original}
    hits = sum(p["calls"] is not None and norm_calls(p["calls"]) == by_id[p["id"]] for p in rerun)
    return hits / len(rerun)


def smoke(work, tuning):
    import torch

    cpu = not torch.cuda.is_available()
    sample = [r for r in tuning if r["answers"]][:4] + [r for r in tuning if not r["answers"]][:1]
    src = work / "mini.jsonl"
    write_rows(src, sample)
    for name in ["lora16"] if cpu else ["lora16", "qlora16"]:
        folder = work / name / "adapter"
        fit(folder, name, 4, cpu=cpu)
        result = infer(work, name, folder, src)
        print(
            name,
            "Проверка записи и загрузки адаптера, валидных ответов",
            check_predictions(result, sample),
        )
    print("Это техническая проверка. В итоговую таблицу она не входит.")


def run(work, stage, repo, author, group):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    print(prepare())
    dev = read_rows(DEV)
    tuning, audit = split_dev(dev)
    if stage == "smoke":
        return smoke(work / "smoke", tuning)
    if stage != "export":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "В Colab выберите ускоритель T4. Для проверки на CPU есть --stage smoke."
            )
        print(torch.cuda.get_device_name(), versions())
    reuse = stage in ("final", "export")
    for name, k in zip(BASELINES, (0, 3), strict=True):
        infer(work, name, shots=k, cached=reuse)
    for variant in VARIANTS:
        folder = work / variant / "adapter"
        if not reuse:
            fit(folder, variant, PILOT_N)
        infer(work, variant, folder, cached=reuse)
    variant = choose(work, VARIANTS, tuning, "variant.json")
    if stage == "pilots":
        return
    root = work / "full" / "adapter"
    if stage in ("all", "final"):
        fit(root, variant, 5000, midpoint=True)
    cached = stage == "export"
    infer(work, "half", root / "half", cached=cached)
    infer(work, "full", root, cached=cached)
    selected = choose(work, CHECKPOINTS, tuning, "checkpoint.json")
    adapter = root / "half" if selected == "half" else root
    if load(adapter / "stats.json")["variant"] != variant:
        raise ValueError("Итоговый адаптер не совпадает с выбором")
    if stage != "export":
        opposite = [dict(id=r["id"], query=r["query"], tools=r["tools"][::-1]) for r in dev]
        write_rows(work / "reversed.jsonl", opposite)
        # Вход в другом порядке и другие соседи при батчинге, как при внешней проверке.
        subset = random.Random(SEED + 1).sample(read_rows(TEST), 50)
        write_rows(work / "recheck.jsonl", subset)
    infer(work, "reversed", adapter, work / "reversed.jsonl", cached=cached)
    base = infer(work, "test_base", source=TEST, cached=cached)
    final = infer(work, "test_final", adapter, TEST, cached=cached)
    repeat = infer(work, "recheck", adapter, work / "recheck.jsonl", cached=cached)
    test = read_rows(TEST)
    check_predictions(repeat, read_rows(work / "recheck.jsonl"))
    checks = dict(
        base_valid=check_predictions(base, test),
        final_valid=check_predictions(final, test),
        match=match_subset(final, repeat),
        rechecked=len(repeat),
    )
    save(work / "checks.json", checks)
    print("Проверки теста", checks)
    call(
        "score.py",
        "--pred",
        work / selected / "answers.jsonl",
        "--ref",
        DEV,
        "--errors",
        work / "official_errors.jsonl",
    )
    from report import export

    export(work, dev, tuning, audit, variant, selected, adapter, checks, repo, author, group)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["smoke", "pilots", "final", "all", "export"], default="all")
    ap.add_argument("--work", type=Path, default=Path("runs"))
    ap.add_argument(
        "--repo", default="makemebright/llm-tools-hw03", help="Планируемый OWNER/REPO для README"
    )
    ap.add_argument("--author", default="Иконников Марк Игоревич")
    ap.add_argument("--group", default="М05-602а")
    run(**vars(ap.parse_args()))
