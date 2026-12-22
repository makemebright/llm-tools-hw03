#!/usr/bin/env python3
"""Метрика ДЗ 3: точное совпадение списка вызовов с эталоном.

Запуск:
    python score.py --pred dev_answers.jsonl --ref data/dev.jsonl
    python score.py --pred dev_answers.jsonl --ref data/dev.jsonl --errors errors.jsonl

Файл ответов, по строке на пример:
    {"id": "d_0001", "calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]}

Пустой список calls означает «подходящего инструмента нет».
Если ответ модели не удалось разобрать, пишите "calls": null. Такой пример получает 0.

Скрипту нужен только Python 3.9+, сторонних библиотек нет.
"""
import argparse
import json
import sys


def norm_value(v):
    """Приводит значение аргумента к виду, в котором 1 и 1.0 равны, а порядок ключей не важен."""
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, float)):
        try:
            return ("num", float(v))
        except OverflowError:
            return ("num", v)
    if isinstance(v, str):
        return ("str", v)
    if v is None:
        return ("null",)
    if isinstance(v, list):
        return ("list", tuple(norm_value(x) for x in v))
    if isinstance(v, dict):
        return ("dict", tuple(sorted((str(k), norm_value(x)) for k, x in v.items())))
    raise ValueError(f"неожиданный тип: {type(v).__name__}")


def norm_calls(calls):
    """Список вызовов -> отсортированный кортеж. Возвращает None, если формат нарушен."""
    if not isinstance(calls, list):
        return None
    out = []
    for c in calls:
        if not isinstance(c, dict) or not isinstance(c.get("name"), str):
            return None
        args = c.get("arguments", {})
        if not isinstance(args, dict):
            return None
        try:
            out.append((c["name"], norm_value(args)))
        except ValueError:
            return None
    return tuple(sorted(out, key=repr))       # порядок вызовов не важен


def read_jsonl(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
            else:
                bad += 1
    return rows, bad


def score(pred_rows, ref_rows):
    """Считает метрики. pred_rows и ref_rows: списки словарей из JSONL."""
    preds, duplicates = {}, 0
    for r in pred_rows:
        if r.get("id") in preds:
            duplicates += 1
            continue                          # при повторе id берём первую строку
        preds[r.get("id")] = r
    ref_ids = {r["id"] for r in ref_rows}

    n = len(ref_rows)
    correct = names_ok = valid = missing = 0
    groups = {"с инструментом": [0, 0], "без инструмента": [0, 0]}
    details = []
    for r in ref_rows:
        gold = norm_calls(r["answers"])
        group = "с инструментом" if r["answers"] else "без инструмента"
        groups[group][1] += 1
        p = preds.get(r["id"])
        if p is None:
            missing += 1
            details.append({"id": r["id"], "correct": False, "reason": "нет ответа"})
            continue
        got = norm_calls(p.get("calls"))
        if got is None:
            details.append({"id": r["id"], "correct": False, "reason": "calls не разбирается"})
            continue
        valid += 1
        same_names = sorted(c[0] for c in got) == sorted(c[0] for c in gold)
        names_ok += same_names
        ok = got == gold
        correct += ok
        groups[group][0] += ok
        if ok:
            reason = ""
        elif not gold:
            reason = "вызов там, где инструмента нет"
        elif not got:
            reason = "нет вызова"
        elif not same_names:
            reason = "не та функция или не то число вызовов"
        else:
            reason = "неверные аргументы"
        details.append({"id": r["id"], "correct": bool(ok), "reason": reason})

    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "name_accuracy": names_ok / n if n else 0.0,
        "valid_share": valid / n if n else 0.0,
        "missing": missing,
        "duplicates": duplicates,
        "extra_ids": len(set(preds) - ref_ids),
        "by_group": {k: (c / t if t else 0.0, t) for k, (c, t) in groups.items()},
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser(description="Метрика ДЗ 3 (вызов инструментов)")
    ap.add_argument("--pred", required=True, help="файл ответов модели, JSONL")
    ap.add_argument("--ref", required=True, help="файл с эталонами, например data/dev.jsonl")
    ap.add_argument("--errors", help="куда записать неверные примеры для разбора ошибок")
    args = ap.parse_args()

    pred_rows, bad_lines = read_jsonl(args.pred)
    ref_rows, _ = read_jsonl(args.ref)
    if not ref_rows or "answers" not in ref_rows[0]:
        sys.exit("В файле --ref нет поля answers. Для теста эталоны закрыты, считайте метрику на data/dev.jsonl.")
    res = score(pred_rows, ref_rows)

    print(f"Примеров в эталоне:            {res['n']}")
    print(f"Точность (полное совпадение):  {res['accuracy']:.4f}")
    print(f"Точность по именам функций:    {res['name_accuracy']:.4f}")
    print(f"Доля разобранных ответов:      {res['valid_share']:.4f}")
    for name, (acc, total) in res["by_group"].items():
        print(f"  {name + ':':<28} {acc:.4f}  (примеров: {total})")
    notes = [("строк не разобралось как JSON", bad_lines), ("нет ответа на id", res["missing"]),
             ("повторов id", res["duplicates"]), ("лишних id", res["extra_ids"])]
    for text, count in notes:
        if count:
            print(f"Внимание: {text}: {count}")

    if args.errors:
        by_id = {r["id"]: r for r in ref_rows}
        pred_by_id = {}
        for r in pred_rows:
            pred_by_id.setdefault(r.get("id"), r)
        with open(args.errors, "w", encoding="utf-8") as f:
            for d in res["details"]:
                if d["correct"]:
                    continue
                ref = by_id[d["id"]]
                row = {"id": d["id"], "reason": d["reason"], "query": ref["query"],
                       "expected": ref["answers"], "got": (pred_by_id.get(d["id"]) or {}).get("calls")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Неверные примеры записаны в {args.errors}")


if __name__ == "__main__":
    main()
