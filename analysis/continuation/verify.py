"""Rescore all six sets of predictions, verify paired changes and check the training split."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

from common import compact, digest, file_sha, load, read_rows, split_dev, training_rows
from metrics import check_predictions, evaluate, paired
from score import norm_calls, score

from .curriculum import ARMS, METHODS, SEED2, materialize, schedule, stratum
from .refine import compare, examples, plan

ROOT = Path(__file__).parent


def verify(condition, context):
    if not condition:
        raise ValueError(f"Проверка не прошла — {context}")


def keyed(pred):
    return {r["id"]: r["calls"] for r in pred}


def check_lengths(train):
    """Optional CPU check. Only the tokenizer is downloaded."""
    from common import encode_example, get_tokenizer

    tokenizer = get_tokenizer()
    plan_data = load(ROOT / "plan.json")
    groups = {}
    sizes = {}
    for arm in ARMS:
        groups[arm] = []
        rows = materialize(train, plan_data["arms"][arm])
        for r in rows:
            i = r["id"]
            if i not in sizes:
                p, y = encode_example(tokenizer, r)
                sizes[i] = {"prompt": len(p), "target": len(y)}
            groups[arm].append(stratum(r, sizes[i]))
        stats = load(ROOT / arm / "stats.json")
        for key, field in [("prompt", "input_tokens"), ("target", "output_tokens")]:
            total = sum(sizes[r["id"]][key] for r in rows)
            verify(total == stats[field], arm + " " + field)
            print(arm, field, total)
    verify(groups["hard"] == groups["uniform"], "Группы длины или число вызовов")
    print(
        "Одинаковые группы по числу вызовов и длинам на всех позициях",
        len(groups["hard"]),
    )


def verify_run(train, dev, table, original, exact_mcnemar, holm):
    """Check all six precomputed evaluations, then replay selection on tuning IDs only."""
    tuning, control = split_dev(dev)
    groups = {"tune": tuning, "control": control, "dev": dev}
    training = load(ROOT / "plan.json")
    decision = load(ROOT / "decision.json")
    stored = load(ROOT / "comparison.json")
    prev = {r["id"] for r in training_rows(train, 5000)}
    arms = training["arms"]
    verify(training["seed"] == SEED2, "Seed продолжения обучения")
    resources = {"v1": original}
    for arm in ARMS:
        stats = load(ROOT / arm / "stats.json")
        resources[arm] = stats
        verify(
            stats["start_sha"] == original["weights_sha"]
            and stats["arm"] == arm
            and stats["trainable_params"] == original["trainable_params"]
            and stats["batch"] == 16
            and stats["seed"] == training["seed"],
            "Старт, параметры или seed",
        )
        for filename in ["adapter_config.json", "history.json"]:
            verify(
                file_sha(ROOT / arm / filename) == stats["checksums"][filename],
                arm + filename,
            )
        h = load(ROOT / arm / "history.json")
        verify(len(h) == stats["steps"] == 160, "число шагов")
        for i, step in enumerate(h):
            verify(
                step["step"] == i + 1
                and math.isclose(step["lr"], schedule(i))
                and math.isfinite(step["loss"] + step["grad_norm"]),
                "лог оптимизации",
            )
        ids = arms[arm]
        verify(
            len(ids) == len(set(ids)) == 2560
            and digest(ids) == training["stats"][arm]["order_hash"],
            arm,
        )
        materialized = materialize(train, ids)
        verify(sum(not r["answers"] for r in materialized) == 512, "доля отказов")
        calls = Counter(str(len(r["answers"])) for r in materialized if r["answers"])
        verify(calls == training["stats"][arm]["calls"], "Число вызовов " + arm)
        verify(
            all(i not in prev for i in ids if i.endswith("-neg")),
            "старая отрицательная пара",
        )

    def neg(ids):
        return [(i, x) for i, x in enumerate(ids) if x.endswith("-neg")]

    verify(neg(arms["uniform"]) == neg(arms["hard"]), "позиции отрицательных пар")
    verify(
        len(set(arms["uniform"]) & set(arms["hard"])) - 512
        == training["common_positive"],
        "пересечение",
    )
    mapping = examples(train)
    fresh = {}
    by_id = {}
    rows = [{"id": r["id"], "query": r["query"], "tools": r["tools"]} for r in dev]
    expected_names = [f"s2_{a}_{m}" for a in METHODS for m in ("greedy", "guarded")]
    # The repeated v1 run is a control. Its primary entry in experiments.csv is full.
    variants = [name for name in expected_names if name != "s2_v1_greedy"]
    verify(
        [row["name"] for row in table] == variants,
        "Состав продолжения в experiments.csv",
    )
    costs = {row["name"]: row for row in table}
    with (ROOT / "summary.csv").open(encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    verify(
        [f"s2_{r['arm']}_{r['mode']}" for r in summary] == expected_names, "summary.csv"
    )
    for arm in METHODS:
        folder = ROOT / "dev" / arm
        run = load(folder / "run.json")
        if arm == decision["selected"]:
            verify(run["adapter"] == decision["adapter_signature"], "Выбранный адаптер")
        for filename in ["greedy.jsonl", "guarded.jsonl", "second.jsonl"]:
            verify(file_sha(folder / filename) == run["files"][filename], filename)
        greedy = keyed(read_rows(folder / "greedy.jsonl"))
        second = keyed(read_rows(folder / "second.jsonl"))
        todo = plan(rows, greedy, mapping)
        verify(list(todo) == run["retried"], "id повторного прохода")
        guarded = compare(rows, greedy, todo, second)["guarded"]
        verify(guarded == read_rows(folder / "guarded.jsonl"), "выбор ответа " + arm)
        for mode in ("greedy", "guarded"):
            name = arm + "_" + mode
            pred = read_rows(folder / (mode + ".jsonl"))
            check_predictions(pred, dev)
            fresh[name] = {g: evaluate(pred, refs) for g, refs in groups.items()}
            verify(json.loads(compact(fresh[name])) == stored["detail"][name], name)
            by_id[name] = keyed(pred)
            result = fresh[name]["dev"]
            if name != "v1_greedy":
                row = costs["s2_" + name]
                for field in ("trainable_params", "peak_memory_gb", "train_minutes"):
                    verify(
                        abs(float(row[field]) - resources[arm][field]) <= 0.000051,
                        name + " " + field,
                    )
                verify(
                    abs(float(row["dev_accuracy"]) - result["accuracy"]) <= 1e-8,
                    name + " CSV",
                )
            line = summary[len(by_id) - 1]
            if arm == "v1":
                verify(
                    float(line["extra_minutes"]) == 0 and not line["extra_peak_gb"],
                    "Стоимость v1",
                )
            else:
                verify(
                    float(line["extra_minutes"]) == resources[arm]["train_minutes"]
                    and float(line["extra_peak_gb"])
                    == resources[arm]["peak_memory_gb"],
                    "Стоимость " + arm,
                )
            for part in groups:
                verify(
                    int(line[part]) == sum(fresh[name][part]["correct"]),
                    name + " " + part,
                )
            verify(
                int(line["refusals"]) == result["by_calls"]["0"][0]
                and int(line["multiple"])
                == sum(result["by_calls"][str(k)][0] for k in (2, 3))
                and int(line["argument_errors"])
                == result["reasons"].get("неверные аргументы", 0)
                and float(line["valid"]) == result["valid_share"]
                and float(line["name_accuracy"]) == result["name_accuracy"]
                and float(line["accuracy"]) == result["accuracy"],
                name + " показатели",
            )
            print(
                f"{name:<18} "
                + "  ".join(
                    f"{sum(m['correct'])}/{m['n']}" for m in fresh[name].values()
                )
            )
    reference = keyed(read_rows("dev_predictions/full.jsonl"))
    drift = [
        i
        for i in reference
        if norm_calls(reference[i]) != norm_calls(by_id["v1_greedy"][i])
    ]
    verify(drift == stored["baseline_drift"], "Расхождения с релизом")
    for group, refs in groups.items():
        comp = stored["paired"][group]
        ps = []
        for item in comp:
            x, y = [fresh[item[k] + "_greedy"][group] for k in ("before", "after")]
            result = paired(x, y)
            verify(all(item[k] == v for k, v in result.items()), "парное сравнение")
            for side, bits in [("fixed", (0, 1)), ("lost", (1, 0))]:
                ids = [
                    r["id"]
                    for r, u, v in zip(refs, x["correct"], y["correct"], strict=True)
                    if (u, v) == bits
                ]
                verify(ids == item[side], f"Парные ID ({side})")
            ps.append(exact_mcnemar(result["wins"], result["losses"]))
            verify(ps[-1] == item["p"], "тест Мак-Немара")
        verify(holm(ps) == [v["p_holm"] for v in comp], "поправка Холма")
    verify(
        decision["tuning_ids"] == [r["id"] for r in tuning]
        and decision["min_gain"] == 3,
        "условия выбора",
    )
    hits = {arm: sum(fresh[arm + "_greedy"]["tune"]["correct"]) for arm in METHODS}
    verify(decision["n"] == len(tuning), "Размер подбора")
    for arm in METHODS:
        st = fresh[arm + "_greedy"]["tune"]
        verify(
            decision["scores"][arm]
            == {
                "hits": hits[arm],
                "refusals": st["by_calls"]["0"][0],
                "valid": st["valid_share"],
            },
            "Данные выбора",
        )
    eligible = []
    for arm in ARMS:
        x = fresh[arm + "_greedy"]["tune"]
        if (
            hits[arm] >= hits["v1"] + 3
            and x["valid_share"] >= 0.95
            and x["by_calls"]["0"][0]
            >= fresh["v1_greedy"]["tune"]["by_calls"]["0"][0] - 1
        ):
            eligible.append(arm)
    winner = max(eligible, key=hits.get) if eligible else "v1"
    verify(
        winner == decision["selected"] and eligible == decision["eligible"],
        "выбор модели",
    )
    print("Выбран", winner)
    lookup = {r["id"] for r in control}
    common_errors = Counter()
    changes = []
    for r in dev:
        ident = r["id"]
        flags = [
            int(norm_calls(p[ident]) == norm_calls(r["answers"]))
            for p in by_id.values()
        ]
        if all(flags):
            continue
        detail = score([{"id": ident, "calls": by_id["hard_guarded"][ident]}], [r])[
            "details"
        ][0]
        if not any(flags):
            common_errors[detail["reason"]] += 1
        changes.append(
            [
                ident,
                "control" if ident in lookup else "tune",
                *map(str, flags),
                detail["reason"],
            ]
        )
    with (ROOT / "changes.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.reader(stream))
    verify(
        saved == [["id", "split", *by_id, "hard_guarded_error"], *changes],
        "Построчное сравнение",
    )
    print(
        "Общих ошибок во всех шести прогонах",
        sum(common_errors.values()),
        dict(common_errors),
    )
    return fresh


if __name__ == "__main__":
    from prepare import HASHES

    verify(file_sha("data/train.jsonl") == HASHES["train"], "train.jsonl")
    check_lengths(read_rows("data/train.jsonl"))
