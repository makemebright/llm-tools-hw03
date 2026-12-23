"""One-factor probes and matched tool-removal tests, isolated from training and inference."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

from common import compact, digest, file_sha, load, read_rows, user_text, write_rows
from metrics import check_predictions
from prepare import require
from score import norm_calls

CASES = ("d_0084", "d_0010", "d_0150", "d_0062", "d_0241")


def build(dev):
    rows = {r["id"]: r for r in dev}
    out = []
    for case in CASES:
        src = rows[case]
        base = {"id": case, "query": src["query"], "tools": deepcopy(src["tools"])}
        out.append(base)

        def new(suffix, base=base):
            change = deepcopy(base)
            change["id"] += "_" + suffix
            out.append(change)
            return change

        def tool(row, name):
            return next(t for t in row["tools"] if t["name"] == name)

        if case == "d_0084":
            for name in ("movies_get_opening", "search_news"):
                r = new("without_" + name)
                r["tools"].remove(tool(r, name))
        elif case == "d_0010":
            for domain, desc in [
                ("store", "Fetches an order from an online store by order ID."),
                ("books", "Fetches a book from the Project Gutenberg API by book ID."),
            ]:
                tool(new(domain), "getorderbyid")["description"] = desc
        elif case == "d_0150":
            new("unquoted")["query"] = base["query"].replace("'456'", "456")
            tool(new("string"), "get_channels")["parameters"]["country_id"]["type"] = (
                "str, optional"
            )
        elif case == "d_0062":
            for name, edit in [
                ("other_default", " Defaults to '90210'."),
                ("no_default", ""),
            ]:
                p = tool(new(name), "summary")["parameters"]["zipcode"]
                p["description"] = p["description"].replace(
                    " Defaults to '10019'.", edit
                )
        elif case == "d_0241":
            new("no_detail")["query"] = base["query"].replace("detailed ", "")
            new("paraphrase")["query"] = base["query"].replace(
                "detailed advisories", "advisories including additional information"
            )
            new("explicit")["query"] = base["query"].replace(
                "detailed advisories", "advisories with the info flag set to true"
            )
    if len(set(map(user_text, out))) != len(out):
        raise ValueError("Одна из правок не попала в промпт")
    return out


def build_pairs(dev):
    """Match tool count and slot. The reference identifies the target only for constructing the diagnostic dataset."""
    out = []

    def length(t):
        return len(user_text({"query": "", "tools": [t]}))

    for row in dev:
        targets = {c["name"] for c in row["answers"]}
        tools = row["tools"]
        if len(targets) != 1 or len(tools) < 2:
            continue
        if len({t["name"] for t in tools}) != len(tools):
            raise ValueError("Повтор имени в одном наборе")
        i = next(i for i, t in enumerate(tools) if t["name"] in targets)
        j = min(
            (k for k in range(len(tools)) if k != i),
            key=lambda k: abs(length(tools[k]) - length(tools[i])),
        )
        present = tools[:j] + tools[j + 1 :]
        absent = present.copy()
        absent[i - int(j < i)] = tools[j]
        for kind, subset in [("in", present), ("out", absent)]:
            out.append(
                {"id": row["id"] + "_" + kind, "query": row["query"], "tools": subset}
            )
    return out


ROOT = Path("analysis/probes")


def pair_results(dev, preds):
    """Distinguish a valid call, an explicit abstention, and a parse failure."""
    rows = build_pairs(dev)
    check_predictions(preds, rows)
    gold = {r["id"]: r["answers"] for r in dev}
    by_id = {p["id"]: p["calls"] for p in preds}
    cases = []
    for src, control in zip(rows[::2], rows[1::2], strict=True):
        ident = src["id"].removesuffix("_in")
        present, absent = by_id[src["id"]], by_id[control["id"]]
        a = norm_calls(present) == norm_calls(gold[ident])
        b = absent == []
        cases.append(
            {
                "id": ident,
                "tools": len(src["tools"]),
                "exact_present": a,
                "abstained_absent": b,
                "both": a and b,
                "switched": bool(present) and b,
                "wrong_way": present == [] and bool(absent),
                "invalid": present is None or absent is None,
            }
        )
    result = {
        k: sum(r[k] for r in cases)
        for k in (
            "exact_present",
            "abstained_absent",
            "both",
            "switched",
            "wrong_way",
            "invalid",
        )
    }
    result["n"] = len(cases)
    result["calls_after_removal"] = [
        r["id"] for r in cases if not r["abstained_absent"] and by_id[r["id"] + "_out"]
    ]
    result["tools"] = dict(Counter(r["tools"] for r in cases))
    return result


def scalar_conflicts(rows):
    """Check only simple declared scalars, without changing gold or predictions."""
    findings = {}
    for row in rows:
        tools = {t["name"]: t for t in row["tools"]}
        for call in row["answers"]:
            params = tools[call["name"]]["parameters"]
            for name, value in call["arguments"].items():
                kind = (
                    params.get(name, {}).get("type", "").lower().split(",")[0].strip()
                )
                if kind not in {"int", "float", "str", "bool"}:
                    continue
                ok = type(value).__name__ == kind
                if kind == "float" and type(value) is int:
                    ok = True
                if kind == "int" and type(value) is float and value.is_integer():
                    ok = True
                if not ok:
                    findings.setdefault(row["id"], []).append(
                        (name, kind, type(value).__name__)
                    )
    return findings


def verify_cases(dev, primary, show=False):
    meta = load(ROOT / "run.json")
    require(meta["predict_sha"] == file_sha("predict.py"), "Версия генератора")
    require(
        meta["weights_sha"]
        == load("diagnostics.json")["results"]["full"]["train"]["weights_sha"],
        "Версия адаптера",
    )
    for label, inputs in (("cases", build(dev)), ("pairs", build_pairs(dev))):
        file = ROOT / (label + ".jsonl")
        checks = meta[label]
        require(
            checks["inputs"] == digest(inputs)
            and checks["output_sha"] == file_sha(file),
            "Несовпадение данных " + label,
        )
        out = read_rows(file)
        check_predictions(out, inputs)
        path = ROOT / (label + ".stats.json")
        require(
            file_sha(path) == checks["stats_sha"],
            "Контрольная сумма статистики " + label,
        )
        stats = load(path)
        require(
            stats["hit_limit"] == 0
            and stats["shots"] == 0
            and stats["device"] == "cpu"
            and stats["invalid"] == sum(r["calls"] is None for r in out),
            "Статистика генерации " + label,
        )
        if label == "cases":
            by_id = {p["id"]: p["calls"] for p in out}
            baseline = {p["id"]: p["calls"] for p in primary}
            require(
                all(norm_calls(by_id[k]) == norm_calls(baseline[k]) for k in CASES),
                "Проверка исходных ответов",
            )
            if show:
                for p in out:
                    print(p["id"], compact(p["calls"]))
        else:
            report = pair_results(dev, out)
            require(compact(report) == compact(meta["paired_results"]), "Метрики пар")
            print("Парная проверка наличия инструмента", compact(report))
    conflicts = scalar_conflicts(dev)
    print(
        "Расхождения со скалярным типом",
        len(conflicts),
        "запросов,",
        sum(map(len, conflicts.values())),
        "аргументов",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Сформировать вход для predict.py")
    parser.add_argument(
        "--pairs", action="store_true", help="Использовать парную проверку"
    )
    parser.add_argument(
        "--pred", type=Path, help="Оценить собственный файл ответов для пар"
    )
    args = parser.parse_args()
    dev = read_rows("data/dev.jsonl")
    if args.output:
        write_rows(args.output, (build_pairs if args.pairs else build)(dev))
    elif args.pred:
        print(compact(pair_results(dev, read_rows(args.pred))))
    else:
        verify_cases(dev, read_rows("dev_predictions/full.jsonl"), show=True)


if __name__ == "__main__":
    main()
