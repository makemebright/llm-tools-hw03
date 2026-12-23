"""Проверка сохранённого эксперимента без модели и пересчёт срезов из отчёта."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from common import (
    MODEL,
    REVISION,
    SEED,
    compact,
    digest,
    file_sha,
    load,
    read_rows,
    split_dev,
    training_rows,
    user_text,
)
from design import ATTN, BATCH, LR, MLP, PILOT_N, VARIANTS
from metrics import (
    argument_mismatches,
    check_predictions,
    evaluate,
    explain,
    order_probe,
    paired,
)
from prepare import HASHES, SCORER, require
from report import PAIRS
from score import norm_calls, norm_value


def check_design(results, variant):
    """Verify what was actually held fixed, including the two snapshots of one run."""
    for name, result in results.items():
        inference = result["inference"]
        require(inference["shots"] == (3 if name == "three" else 0), f"Демонстрации {name}")
        stats = result["train"]
        if name in ("zero", "three"):
            require(not stats, f"Базовая модель {name}")
            continue
        pilot = name in VARIANTS
        key = name if pilot else variant
        cfg = VARIANTS[key]
        count = PILOT_N if pilot else 5000
        n = count + count // 4
        steps = math.ceil(n / BATCH)
        expected = {
            "variant": key,
            "config": asdict(cfg),
            "seed": SEED,
            "model": MODEL,
            "revision": REVISION,
            "batch": BATCH,
            "lr": LR,
            "initial_rows": count,
            "n": n,
            "negatives": count // 4 if cfg.negatives else 0,
            "planned_steps": steps,
            "steps": math.ceil(steps / 2) if name == "half" else steps,
        }
        for field, value in expected.items():
            require(stats[field] == value, f"План обучения {name} — {field}")
    # plain16 deliberately uses repeated positives, so its lengths must not be matched.
    comparable = [results[k]["train"] for k, cfg in VARIANTS.items() if cfg.negatives]
    for field in ("data", "input_tokens", "target_tokens"):
        require(len({t[field] for t in comparable}) == 1, f"Выборки пилотов — {field}")
    half, full = (results[k]["train"] for k in ("half", "full"))
    require(half["signature"] == full["signature"], "Контрольные точки разных запусков")
    require(half["train_minutes"] <= full["train_minutes"], "Время до контрольной точки")
    print(f"Проверены {len(VARIANTS)} пилотов, half и full — две точки одного обучения.")


def check_tables(data, train, dev):
    tune, control = split_dev(dev)
    splits = [
        ("dev", dev, "dev_ids"),
        ("tune", tune, "tune_ids"),
        ("audit", control, "control_ids"),
    ]
    for _, refs, key in splits:
        require(data[key] == [r["id"] for r in refs], key)
    with open("experiments.csv", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(
            reader.fieldnames
            == ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"],
            "Столбцы experiments.csv",
        )
        table = list(reader)
    results = data["results"]
    table, followup = table[: len(results)], table[len(results) :]
    require(
        [r["name"] for r in table] == list(results) == ["zero", "three", *VARIANTS, "half", "full"],
        "Порядок и состав experiments.csv",
    )
    check_design(results, data["variant"])
    samples, predictions = {}, {}
    code = [file_sha(f) for f in ("train.py", "common.py", "design.py")]
    print("Точные ответы по score.py   dev /300   подбор /200   контроль /100")
    for row in table:
        name = row["name"]
        result = results[name]
        stats = result["train"]
        if stats:
            require(stats["code"] == code, f"Код обучения {name}")
            key = (stats["initial_rows"], stats["config"]["negatives"])
            if key not in samples:
                samples[key] = digest(training_rows(train, *key))
            require(samples[key] == stats["data"], f"Данные обучения {name}")
        for key in ("trainable_params", "train_minutes", "peak_memory_gb"):
            require(abs(float(row[key]) - stats.get(key, 0)) <= 0.000051, f"{name}, {key}")
        preds = read_rows(Path("dev_predictions") / f"{name}.jsonl")
        predictions[name] = preds
        valid = check_predictions(preds, dev)
        require(valid == (len(dev) - result["inference"]["invalid"]) / len(dev), name)
        counts = []
        for part, refs, _ in splits:
            # Приводим к JSON, так как score.py возвращает кортежи в by_group.
            measured = json.loads(compact(evaluate(preds, refs)))
            require(measured == result[part], f"Расхождение с score.py для {name}, {part}")
            counts.append(sum(measured["correct"]))
        require(
            math.isclose(float(row["dev_accuracy"]), counts[0] / len(dev), abs_tol=1e-8),
            name,
        )
        print(f"{name:<25} {counts[0]:>8} {counts[1]:>12} {counts[2]:>14}")

    def tuning_hits(name):
        return sum(results[name]["tune"]["correct"])

    require(max(VARIANTS, key=tuning_hits) == data["variant"], "Выбор варианта")
    require(max(("half", "full"), key=tuning_hits) == data["checkpoint"], "Выбор шага")
    for label, a, b in PAIRS:
        delta = paired(results[a]["dev"], results[b]["dev"])
        require(delta == data["comparisons"][label], label)
    selected = results[data["checkpoint"]]
    require(
        paired(results["zero"]["audit"], selected["audit"]) == data["control"],
        "Контроль",
    )
    print(f"Первый этап · {len(table)} строк CSV и {len(PAIRS)} парных сравнений.")
    compare_control(results)
    hard = sum(
        not any(flags)
        for flags in zip(*(r["dev"]["correct"] for r in results.values()), strict=True)
    )
    print("Запросов без точного ответа во всех вариантах первого этапа", hard)
    final = predictions[data["checkpoint"]]
    reverse = read_rows("dev_predictions/reversed.jsonl")
    probe, _ = order_probe(dev, final, reverse)
    require(probe == data["order_probe"], "Перестановка функций")
    print("Обратный порядок инструментов", probe)
    # The original workflow can still export a standalone first-stage archive.
    stage2 = [r for r in followup if r["name"].startswith("s2_")]
    stage3 = [r for r in followup if r["name"].startswith("s3_")]
    require(followup == stage2 + stage3, "Состав продолжения experiments.csv")
    if stage2 or Path("analysis/continuation").is_dir():
        from analysis.continuation.verify import verify_run

        print("Продолжение обучения · подбор / контроль / dev")
        verify_run(train, dev, stage2, results["full"]["train"], exact_mcnemar, holm)
    if stage3 or Path("analysis/transfer").is_dir():
        from analysis.transfer import verify as transfer

        print("Примеры в промпте · подбор / контроль / dev")
        transfer.verify_run(train, dev, stage3, results["full"]["train"], exact_mcnemar, holm)
        transfer.check_probes(
            train,
            dev,
            load(transfer.ROOT / "assignment.json"),
            read_rows(transfer.ROOT / "matched.jsonl"),
        )
    print("Всего проверено строк experiments.csv", len(table) + len(followup))
    return final, reverse


def exact_mcnemar(wins, losses):
    """Двусторонний точный тест по парам с разными индикаторами правильности."""
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (2**n))


def holm(p_values):
    """Скорректированные p-значения в исходном порядке гипотез."""
    result = [0.0] * len(p_values)
    maximum = 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        maximum = max(maximum, (len(p_values) - rank) * p_values[i])
        result[i] = min(1.0, maximum)
    return result


def compare_control(results):
    contrasts = [paired(results[a]["audit"], results[b]["audit"]) for _, a, b in PAIRS]
    raw = [exact_mcnemar(d["wins"], d["losses"]) for d in contrasts]
    print(
        "Контроль · исправлено/потеряно · разница в п. п. и 95% парный бутстрэп · тест Мак-Немара"
    )
    for (_, a, b), diff, p, adj in zip(PAIRS, contrasts, raw, holm(raw), strict=True):
        lo, hi = diff["ci"]
        print(
            f"{a} → {b}  {diff['wins']}/{diff['losses']}  "
            f"{100 * diff['delta']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]  "
            f"p={p:.5f}  p(Holm)={adj:.5f}"
        )


def matches_default(param, value):
    default = param.get("default")
    return default not in (None, "") and norm_value(value) == norm_value(default)


def check_errors(data, dev, primary, reverse, cases):
    refs = {r["id"]: r for r in dev}
    by_id = {p["id"]: p["calls"] for p in primary}
    flipped = {p["id"]: p["calls"] for p in reverse}
    categories = Counter()
    extra = matching = 0
    # Меняем только копию для анализа, не затрагивая predict.py и сохранённые ответы.
    trial = deepcopy(primary)
    changed = removed = 0
    for p in trial:
        row = refs[p["id"]]
        tools = {t["name"]: t["parameters"] for t in row["tools"]}
        got = p["calls"]
        gold = row["answers"]
        if norm_calls(gold) != norm_calls(got):
            category = "формат" if got is None else explain(row, p)[0]
            categories[category] += 1
            if category in ("лишний ключ", "нет ключа", "значение", "тип"):
                for fn, k, want, have in argument_mismatches(gold, got):
                    if k not in want:
                        extra += 1
                        matching += matches_default(tools[fn].get(k, {}), have[k])
        count_before = removed
        for call in got or []:
            params = tools.get(call["name"], {})
            args = call["arguments"]
            for k, value in list(args.items()):
                param = params.get(k, {})
                if "optional" in str(param.get("type", "")).lower() and matches_default(
                    param, value
                ):
                    del args[k]
                    removed += 1
        changed += removed != count_before
    require(dict(categories) == data["error_categories"], "Категории ошибок")
    print("Первое отличие", dict(categories))
    print(f"Среди {extra} лишних полей совпадений с непустым default — {matching}.")
    before = evaluate(primary, dev)
    after = evaluate(trial, dev)
    delta = paired(before, after)
    print(
        f"Проверка на копии dev. Удалено {removed} полей в {changed} ответах. "
        f"Исправлено {delta['wins']}, потеряно {delta['losses']}. "
        f"Верно {sum(before['correct'])} → {sum(after['correct'])}."
    )
    for key in cases:
        require(key in refs, f"Нет такого ID в dev — {key}")
        row = refs[key]
        print(key, row["query"])
        print("Эталон", compact(row["answers"]))
        print("Модель", compact(by_id[key]))
        print("Обратный порядок", compact(flipped[key]))


def tool_text(tool):
    # Ровно та строка с описанием функции, которую получает модель.
    return user_text({"tools": [tool], "query": ""})


def coverage(data, train, dev, primary):
    def targets(row):
        used = {c["name"] for c in row["answers"]}
        return {tool_text(t) for t in row["tools"] if t["name"] in used}

    seen = set().union(*(targets(r) for r in train))

    def group(r):
        if not r["answers"]:
            return "Без инструмента"
        if targets(r) <= seen:
            return "Все целевые описания встречались в train в правильных вызовах"
        return "Есть новое целевое описание"

    flags = data["results"][data["checkpoint"]]["dev"]["correct"]
    for name in sorted({group(r) for r in dev}):
        rows = [ok for ok, r in zip(flags, dev, strict=True) if group(r) == name]
        print(f"{name} — {sum(rows)}/{len(rows)} ({sum(rows) / len(rows):.1%})")

    names = {a["name"] for r in train for a in r["answers"]}

    def known(row):
        return all(a["name"] in names for a in row["answers"])

    tune, control = split_dev(dev)
    for title, refs in (("dev", dev), ("подбор", tune), ("контроль", control)):
        for familiar in (True, False):
            group_rows = [r for r in refs if r["answers"] and known(r) == familiar]
            total = len(group_rows)
            multi = sum(len(r["answers"]) > 1 for r in group_rows)
            part = evaluate(primary, group_rows)
            correct = sum(part["correct"])
            names_ok = round(part["name_accuracy"] * total)
            label = "имена знакомы" if familiar else "есть новое имя"
            print(
                f"{title} · {label} · верно {correct}/{total}, имена {names_ok}/{total}, "
                f"несколько вызовов {multi}/{total}"
            )
            if title == "dev":
                print("  По числу вызовов", {k: v for k, v in part["by_calls"].items() if v[1]})
                print("  Причины ошибок", part["reasons"])


def check_adapter(path, stats):
    with ZipFile(path) as archive:
        require(
            sorted(archive.namelist()) == ["adapter_config.json", "adapter_model.safetensors"],
            "В архиве нужны ровно два файла PEFT в корне",
        )
        cfg = json.loads(archive.read("adapter_config.json"))
        require(cfg["base_model_name_or_path"] == stats["model"], "Другая базовая модель")
        targets = ATTN + (MLP if stats["config"]["mlp"] else ())
        require(
            cfg["peft_type"] == "LORA"
            and cfg["task_type"] == "CAUSAL_LM"
            and cfg["revision"] == stats["revision"]
            and set(cfg["target_modules"]) == set(targets),
            "Версия модели, тип или набор матриц адаптера",
        )
        require(
            cfg["r"] == stats["config"]["rank"] and cfg["lora_alpha"] == stats["config"]["alpha"],
            "Несовпадение ранга или alpha",
        )
        with archive.open("adapter_model.safetensors") as f:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        require(h.hexdigest() == stats["weights_sha"], "Не совпала SHA-256 весов адаптера")
    print("Конфигурация и SHA-256 весов адаптера совпадают с итоговым запуском.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-zip", type=Path, help="Дополнительно сверить адаптер из релиза")
    parser.add_argument("--pred", type=Path, help="Повторная генерация на тесте или его части")
    parser.add_argument("--cases", nargs="+", default=[], help="Показать ответы на этих ID из dev")
    args = parser.parse_args()
    require(file_sha("score.py") == SCORER, "Проверьте официальный score.py")
    for name, checksum in HASHES.items():
        require(
            file_sha(f"data/{name}.jsonl") == checksum, f"Данные отличаются от задания — {name}"
        )
    data = load("diagnostics.json")
    train, dev, test = [read_rows(f"data/{f}.jsonl") for f in ("train", "dev", "test_inputs")]
    primary, reverse = check_tables(data, train, dev)
    check_errors(data, dev, primary, reverse, args.cases)
    coverage(data, train, dev, primary)
    if Path("analysis/continuation").is_dir():
        from probe_cases import verify_cases

        verify_cases(dev, primary)
    for filename, key in (
        ("test_answers_base.jsonl", "base_valid"),
        ("test_answers.jsonl", "final_valid"),
    ):
        rows = read_rows(filename)
        valid = check_predictions(rows, test, 0.95 if key == "final_valid" else 0)
        require(valid == data["checks"][key], f"Доля валидных ответов {filename}")
        print(f"{filename} — {len(rows)} уникальных id, разобрано {valid:.1%}")
    final = {r["id"]: r["calls"] for r in read_rows("test_answers.jsonl")}
    lengths = Counter(None if v is None else len(v) for v in final.values())
    unknown = [
        r["id"]
        for r in test
        if any(c["name"] not in {t["name"] for t in r["tools"]} for c in final[r["id"]] or [])
    ]
    print(
        f"Пустых списков {lengths[0]}, ошибок разбора {lengths[None]}, ответов с неизвестными функциями {len(unknown)}."
    )
    if args.adapter_zip:
        check_adapter(args.adapter_zip, data["results"][data["checkpoint"]]["train"])
    if args.pred:
        again = read_rows(args.pred)
        subset = {r["id"] for r in again}
        check_predictions(again, [r for r in test if r["id"] in subset])
        hits = sum(
            r["calls"] is not None and norm_calls(r["calls"]) == norm_calls(final[r["id"]])
            for r in again
        )
        print(f"Воспроизведено {hits}/{len(again)} ({hits / len(again):.1%})")
        require(hits / len(again) >= 0.90, "Совпадение ответов ниже 90%")


if __name__ == "__main__":
    main()
