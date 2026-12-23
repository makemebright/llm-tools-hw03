"""Recompute the reported comparisons and test agreement without loading Qwen."""

import json
from pathlib import Path

from common import (
    compact,
    digest,
    file_sha,
    lengths,
    load,
    prompt,
    read_rows,
    split_dev,
)
from metrics import check_predictions, evaluate, paired
from prepare import require
from score import norm_calls

from .probe import build, names, summarize
from .retrieve import Selector, signature

ROOT = Path(__file__).parent
MODES = ("direct", "control", "matched", "consensus")
PAIRS = (
    ("direct", "matched"),
    ("control", "matched"),
    ("direct", "control"),
    ("direct", "consensus"),
)


def blind(rows):
    return [{k: r[k] for k in ("id", "query", "tools")} for r in rows]


def check_assignments(train, inputs, plans):
    pool = {r["id"]: r for r in train}
    require(set(plans) == {r["id"] for r in inputs}, "Охват подбора примеров")
    covered = set()
    for r in inputs:
        item = plans[r["id"]]
        if not item:
            continue
        demo, control = (pool[item[m]] for m in ("matched", "control"))
        called = names(demo["answers"])
        options = {signature(t) for t in r["tools"]}
        require(
            any(t["name"] in called and signature(t) in options for t in demo["tools"]),
            "Схема функции",
        )
        require(names(r["tools"]).isdisjoint(names(control["tools"])), "Пересечение имён")
        require(len(demo["answers"]) == len(control["answers"]), "Разное число вызовов")
        n = item["matched_len"]
        require(abs(item["control_len"] - n) <= max(12, round(0.08 * n)), "Длины примеров")
        covered.add(r["id"])
    return covered


def check_tokens():
    from common import get_tokenizer
    from prepare import prepare

    prepare()
    tk = get_tokenizer()
    inputs = blind(read_rows("data/dev.jsonl"))
    selector = Selector(read_rows("data/train.jsonl"), tk)
    plans = selector.assign(inputs)
    require(plans == load(ROOT / "assignment.json"), "Не совпали демонстрации")
    stats = load(ROOT / "measurement.json")["stats"]
    for mode in MODES[:3]:
        demos = {} if mode == "direct" else selector.prompts(plans, mode)
        sizes = lengths([len(prompt(tk, r, demos.get(r["id"], []))) for r in inputs])
        require(sizes == stats[mode]["prompt"], "Длины промптов " + mode)
        print(mode, sizes)


def agreement(reference, repeated, inputs):
    check_predictions(reference, inputs, 0.95)
    check_predictions(repeated, inputs)
    ref = {r["id"]: norm_calls(r["calls"]) for r in reference}
    invalid, agreed, different = 0, 0, []
    for r in repeated:
        same = norm_calls(r["calls"]) == ref[r["id"]]
        if not same:
            different.append(r["id"])
        invalid += r["calls"] is None
        agreed += same and r["calls"] is not None
    return {
        "n": len(inputs),
        "agreed": agreed,
        "rate": agreed / len(inputs),
        "different": different,
        "invalid": invalid,
    }


def check_consensus(preds, covered):
    keyed = {m: {p["id"]: p["calls"] for p in rows} for m, rows in preds.items()}
    changed = []
    for i, direct in keyed["direct"].items():
        ctrl, match, output = (keyed[m][i] for m in MODES[1:])
        if i not in covered:
            require(ctrl == match == direct, "Ответ при отсутствии пары")
        agree = (
            direct
            and ctrl
            and match
            and norm_calls(ctrl) == norm_calls(match)
            and sorted(c["name"] for c in match) == sorted(c["name"] for c in direct)
        )
        require(output == (match if agree else direct), "Выбор consensus " + i)
        if norm_calls(output) != norm_calls(direct):
            changed.append(i)
    return changed


def check_selection(tune, scores):
    decision = load(ROOT / "decision.json")
    hits = {m: sum(v["correct"]) for m, v in scores.items()}
    require(
        decision["ids"] == [r["id"] for r in tune] and hits == decision["hits"],
        "Разбиение dev",
    )
    checks = {}
    for mode in ("matched", "consensus"):
        checks[mode] = {
            "three_more": hits[mode] >= hits["direct"] + 3,
            "beats_control": hits[mode] > hits["control"],
            "format": scores[mode]["valid_share"] >= 0.95,
            "refusals": scores[mode]["by_calls"]["0"][0]
            >= scores["direct"]["by_calls"]["0"][0] - 1,
        }
    eligible = [m for m in checks if all(checks[m].values())]
    require(
        checks == decision["checks"]
        and max(eligible, key=hits.get, default="direct") == decision["selected"],
        "Решение на подборе",
    )


def check_contrasts(report, refs, preds, exact_mcnemar, holm):
    scores = {m: evaluate(p, refs) for m, p in preds.items()}
    require(json.loads(compact(scores)) == report["metrics"], "Метрики " + report["name"])
    tests = {}
    for a, b in PAIRS:
        result = paired(scores[a], scores[b])
        flags = list(zip(refs, scores[a]["correct"], scores[b]["correct"], strict=True))
        result["fixed"] = [r["id"] for r, x, y in flags if y > x]
        result["lost"] = [r["id"] for r, x, y in flags if y < x]
        result["p"] = exact_mcnemar(result["wins"], result["losses"])
        tests[f"{a}_to_{b}"] = result
    for res, adjusted in zip(tests.values(), holm([v["p"] for v in tests.values()]), strict=True):
        res["p_holm"] = adjusted
    require(tests == report["paired"], "Парные сравнения " + report["name"])
    return scores


def check_probes(train, dev, plans, matched):
    cases = build(train, dev, plans, matched)
    meta = load(ROOT / "renamed.json")
    require(
        meta["inputs"] == digest(cases) and meta["outputs"] == file_sha(ROOT / "renamed.jsonl"),
        "Данные переименований",
    )
    require(
        meta["predict"] == file_sha("predict.py")
        and meta["weights"] == load("diagnostics.json")["results"]["full"]["train"]["weights_sha"],
        "Версия v1",
    )
    rows = summarize(cases, matched, read_rows(ROOT / "renamed.jsonl"))
    require(meta["cases"] == rows, "Ответы после переименования")
    print(
        "Ответов с недоступными функциями",
        len(cases),
        "· имя из ответа демонстрации",
        sum(r["used_in_demo_answer"] for r in rows),
        "· замена имени вслед за примером",
        sum(r["tracks"] for r in rows),
    )
    return rows


def verify_run(train, dev, table, original, exact_mcnemar, holm):
    run = load(ROOT / "run.json")
    require(
        run["commit"] == "de179be8bab5f6c54f7b300672e10cadaeb5f326"
        and run["weights"] == "ffb4e50e72f866d29e6a4100f88342570a42df275877ac254d4837774d53be48",
        "Исходный релиз и архив адаптера",
    )
    data = load(ROOT / "measurement.json")
    plans = load(ROOT / "assignment.json")
    inputs = blind(dev)
    require(
        data["inputs"] == digest(inputs) and data["rules"] == file_sha(ROOT / "retrieve.py"),
        "Версия входов и селектора",
    )
    covered = check_assignments(train, inputs, plans)
    require(len(covered) == data["coverage"], "Охват примерами")
    tune, control = split_dev(dev)
    seen = {a["name"] for r in train for a in r["answers"]}
    groups = {
        "tune": tune,
        "control": control,
        "dev": dev,
        "covered": [r for r in dev if r["id"] in covered],
        "absent": [r for r in dev if not r["answers"]],
        "unseen": [r for r in dev if names(r["answers"]) - seen],
        "multiple": [r for r in dev if len(r["answers"]) >= 2],
    }
    preds = {m: read_rows(ROOT / (m + ".jsonl")) for m in MODES}
    for p in preds.values():
        check_predictions(p, dev)
    changed = check_consensus(preds, covered)
    require(changed == data["stats"]["consensus"]["changed"], "Изменения consensus")
    scores = {
        g: check_contrasts(data["report"][g], refs, preds, exact_mcnemar, holm)
        for g, refs in groups.items()
    }
    check_selection(tune, scores["tune"])
    # Direct is the repeated v1 baseline. All four outputs are scored above.
    variants = [mode for mode in MODES if mode != "direct"]
    require(
        [r["name"] for r in table] == ["s3_" + m for m in variants],
        "Строки CSV для демонстраций",
    )
    for mode, row in zip(variants, table, strict=True):
        for col in ("trainable_params", "train_minutes", "peak_memory_gb"):
            require(abs(float(row[col]) - original[col]) <= 0.000051, mode + " " + col)
        require(
            abs(float(row["dev_accuracy"]) - scores["dev"][mode]["accuracy"]) < 1e-8,
            mode + " dev_accuracy",
        )
        print(
            f"{mode:<12}",
            *(
                f"{sum(scores[g][mode]['correct'])}/{len(groups[g])}"
                for g in ("tune", "control", "dev")
            ),
        )
    test = read_rows("data/test_inputs.jsonl")
    result = agreement(read_rows("test_answers.jsonl"), read_rows(ROOT / "v1_rerun.jsonl"), test)
    require(
        result == load(ROOT / "repeat.json")["v1"] and result["rate"] >= 0.90,
        "Проверка воспроизводимости",
    )
    print(
        f"Повтор теста на T4 — {result['agreed']}/{result['n']} ({result['rate']:.1%}), не разобрано {result['invalid']}."
    )
    return scores


if __name__ == "__main__":
    check_tokens()
