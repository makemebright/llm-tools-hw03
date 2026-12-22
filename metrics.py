"""Диагностика поверх неизменённого score.py, без повторной реализации метрики."""

from __future__ import annotations

import itertools
import random
from collections import Counter

from common import SEED, compact, parse
from score import norm_calls, norm_value, score


def check_predictions(preds, refs, minimum=0.0):
    ids = [r["id"] for r in preds]
    if len(set(ids)) != len(refs) or set(ids) != {r["id"] for r in refs} or len(ids) != len(refs):
        raise ValueError("Наборы id не совпадают или есть повторы")
    for p in preds:
        if set(p) != {"id", "calls"} or (
            p["calls"] is not None and parse(compact(p["calls"])) is None
        ):
            raise ValueError(f"Неверный формат {p['id']}")
    share = sum(p["calls"] is not None for p in preds) / len(refs)
    if share < minimum:
        raise ValueError(f"Разобрано только {share:.1%}, требовалось {minimum:.1%}")
    return share


def evaluate(preds, refs):
    names = {r["id"] for r in refs}
    subset = [p for p in preds if p["id"] in names]
    check_predictions(subset, refs)
    res = score(subset, refs)
    details = res.pop("details")
    res["correct"] = [int(d["correct"]) for d in details]
    res["reasons"] = dict(Counter(d["reason"] for d in details if not d["correct"]))
    res["by_calls"] = {}
    for count in range(4):
        ok = [
            d["correct"] for r, d in zip(refs, details, strict=True) if len(r["answers"]) == count
        ]
        res["by_calls"][str(count)] = [sum(ok), len(ok)]
    return res


def paired(a, b, draws=4000):
    """Разность точностей B−A. Передаются одинаково упорядоченные строки одной выборки."""
    diffs = [y - x for x, y in zip(a["correct"], b["correct"], strict=True)]
    rng = random.Random(SEED)
    n = len(diffs)
    samples = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(draws))
    return dict(
        n=n,
        delta=sum(diffs) / n,
        wins=diffs.count(1),
        losses=diffs.count(-1),
        ci=[samples[int(0.025 * draws)], samples[int(0.975 * draws) - 1]],
    )


def short(text, limit=105):
    text = " ".join(text.split()).replace("`", "'")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def different_keys(left, right):
    return [
        k
        for k in sorted(left.keys() | right.keys())
        if k not in left or k not in right or norm_value(left[k]) != norm_value(right[k])
    ]


def argument_mismatches(gold, got):
    # При нескольких вызовах одной функции сначала находим наилучшее соответствие.
    def differences(permutation):
        return [
            (e["name"], k, e["arguments"], a["arguments"])
            for e, a in zip(gold, permutation, strict=True)
            for k in different_keys(e["arguments"], a["arguments"])
        ]

    options = (
        differences(p)
        for p in itertools.permutations(got)
        if all(e["name"] == a["name"] for e, a in zip(gold, p, strict=True))
    )
    return min(options, key=len)


def explain(r, trace):
    gold, got = r["answers"], trace["calls"]
    tools = {t["name"]: t for t in r["tools"]}
    if got is None:
        why = (
            "Исчерпан лимит токенов" if trace["hit_limit"] else "Формат нарушен до лимита генерации"
        )
        return (
            "формат",
            f"{why}. Конец ответа `{short(trace['text'][-70:])}`. Проверка — доля битого JSON по длине ответа.",
        )
    if not gold:
        chosen = got[0]["name"]
        desc = tools.get(chosen, {}).get("description", "Функции нет в списке.")
        return "лишний вызов", (
            f"Ожидалось `[]`, получено `{short(compact(got[0]))}`. "
            f"Назначение `{chosen}` — {short(desc)} Проверить на парах с удалённым целевым инструментом."
        )

    def names(calls):
        return [a["name"] for a in calls]

    if not got:
        desc = tools[gold[0]["name"]]["description"]
        return "ложный отказ", (
            f"Получено `[]` при наличии `{', '.join(names(gold))}`. "
            f"Описание первой функции — {short(desc)} Проверить, растёт ли доля отказов с числом отвлекающих функций."
        )
    if sorted(names(gold)) != sorted(names(got)):
        kind = "число вызовов" if len(gold) != len(got) else "подмена функции"
        missing = Counter(names(gold)) - Counter(names(got))
        extra = Counter(names(got)) - Counter(names(gold))

        def desc(diff):
            return ", ".join(f"{n} × {count}" for n, count in diff.items()) or "нет"

        if missing and any(k in names(got) for k in missing):
            test = "Проверить повторный вызов для каждого независимого входа."
        elif kind == "подмена функции":
            test = "Сопоставить описания функций и повторить с перестановкой инструментов."
        else:
            test = "Сравнить покрытие отдельных частей запроса и полной формулировки."
        return kind, (
            f"Требуется {len(gold)}, получено {len(got)}. Пропущено `{desc(missing)}`, "
            f"лишнее `{desc(extra)}`. {test}"
        )
    diffs = argument_mismatches(gold, got)
    fn, key, want, have = diffs[0]
    param = tools[fn]["parameters"].get(key, {})
    if key not in want:
        kind, test = (
            "лишний ключ",
            "Проверить, задано ли значение в запросе или скопировано из описания.",
        )
    elif key not in have:
        kind, test = "нет ключа", "Проверить пропуски явно заданных необязательных полей."
    elif norm_value(want[key])[0] != norm_value(have[key])[0]:
        kind, test = (
            "тип",
            "Сверить тип с эталоном. Автоматическое приведение может испортить коды с ведущими нулями.",
        )
    else:
        kind = "значение"
        if str(want[key]).lower() in r["query"].lower():
            test = "Эталон встречается в запросе буквально. Проверить точность копирования."
        elif str(have[key]).lower() in r["query"].lower():
            test = "Ответ встречается в запросе буквально. Проверить, какую нормализацию требует эталон."
        else:
            test = "Проверить, выводится ли ожидаемое значение из запроса и описания."

    def show(d):
        return short(compact(d[key]), 65) if key in d else "отсутствует"

    return kind, (
        f"`{fn}.{key}` ({param.get('type', 'вне схемы')}) — ожидалось `{show(want)}`, "
        f"получено `{show(have)}`. Расхождений по ключам {len(diffs)}. {test}"
    )


def error_examples(refs, traces, baseline):
    by_id = {r["id"]: r for r in traces}
    base = {r["id"]: r for r in baseline}
    errors = []
    for r in refs:
        trace = by_id[r["id"]]
        expected = norm_calls(r["answers"])
        if norm_calls(trace["calls"]) == expected:
            continue
        category, explanation = explain(r, trace)
        errors.append(
            dict(
                id=r["id"],
                category=category,
                query=r["query"],
                expected=r["answers"],
                got=trace["calls"],
                text=trace["text"],
                base_ok=norm_calls(base[r["id"]]["calls"]) == expected,
                explanation=explanation,
            )
        )
    # По одному примеру каждого типа, затем заполняем оставшиеся места по порядку dev.
    ordered = []
    for cat in (
        "подмена функции",
        "тип",
        "лишний вызов",
        "число вызовов",
        "значение",
        "ложный отказ",
        "нет ключа",
        "лишний ключ",
        "формат",
    ):
        first = next((e for e in errors if e["category"] == cat), None)
        if first:
            ordered.append(first)
    ordered.extend(e for e in errors if e not in ordered)
    return errors, ordered[:5]


def order_probe(refs, primary, reversed_preds):
    """Сравнение при перестановке, включая контроль с единственным инструментом."""
    check_predictions(reversed_preds, refs)
    old = {r["id"]: norm_calls(r["calls"]) for r in primary}
    new = {r["id"]: norm_calls(r["calls"]) for r in reversed_preds}
    by_id = {}
    counts = Counter()
    for r in refs:
        key, gold = r["id"], norm_calls(r["answers"])
        if len(r["tools"]) == 1:
            counts["single"] += 1
            counts["single_changed"] += old[key] != new[key]
            by_id[key] = "Доступна одна функция."
            continue
        counts["multi"] += 1
        counts["changed"] += old[key] != new[key]
        counts["before"] += old[key] == gold
        counts["after"] += new[key] == gold
        counts["fixed"] += old[key] != gold and new[key] == gold
        counts["broken"] += old[key] == gold and new[key] != gold
        if new[key] == old[key]:
            by_id[key] = "При обратном порядке результат тот же."
        elif new[key] == gold:
            by_id[key] = "Обратный порядок исправил ошибку."
        else:
            by_id[key] = "Обратный порядок изменил ответ, но он неверен."
    return dict(counts), by_id
