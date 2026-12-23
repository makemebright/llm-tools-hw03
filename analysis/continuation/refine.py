"""Selective second greedy decoding for parameters with documented defaults."""

import json
import re
from collections import defaultdict

from score import norm_calls, norm_value


def schema(tool):
    return json.dumps(tool, sort_keys=True, ensure_ascii=False)


def examples(train):
    index = defaultdict(list)
    for row in train:
        tools = {t["name"]: schema(t) for t in row["tools"]}
        for call in row["answers"]:
            index[tools[call["name"]]].append(call["arguments"])
    return index


def implied_default(value, spec, query):
    # The raw "default" metadata sometimes belongs to an entirely different
    # parameter. Require a literal attached to a default clause in its own prose.
    if type(value) not in (str, int, float) or str(value).lower() in (
        "",
        "true",
        "false",
        "null",
        "none",
    ):
        return False
    literal = re.escape(str(value))
    if re.search(r"(?<!\w)" + literal + r"(?!\w)", query, flags=re.IGNORECASE):
        return False
    prefix = r"\bdefaults?(?:\s+value)?\s+(?:is|to|of)\s+"
    pattern = (
        prefix
        + r"(?:'"
        + literal
        + r"'|\""
        + literal
        + r"\"|"
        + literal
        + r"(?=\s|$|\.(?!\d)|[,;)]))"
    )
    return bool(re.search(pattern, spec.get("description", ""), flags=re.IGNORECASE))


def propose(row, calls, index):
    """Return a new model input and the sole acceptable change, or None."""
    if not calls:
        return None
    tools = {t["name"]: t for t in row["tools"]}
    if len(tools) != len(row["tools"]):
        return None
    omit = defaultdict(set)
    for c in calls:
        name = c["name"]
        if name not in tools:
            return None
        tool = tools[name]
        history = index.get(schema(tool), [])
        for k, v in c["arguments"].items():
            if not implied_default(v, tool["parameters"].get(k, {}), row["query"]):
                continue
            absent = sum(k not in args for args in history)
            present = sum(
                k in args and norm_value(args[k]) == norm_value(v) for args in history
            )
            if absent >= 2 and absent > present:
                omit[name].add(k)
    if not omit:
        return None
    for c in calls:
        for k in omit.get(c["name"], ()):
            if k in c["arguments"] and not implied_default(
                c["arguments"][k], tools[c["name"]]["parameters"][k], row["query"]
            ):
                return None
    reduced = [
        dict(
            t,
            parameters={
                k: v
                for k, v in t["parameters"].items()
                if k not in omit.get(t["name"], ())
            },
        )
        for t in row["tools"]
    ]
    expected = [
        dict(
            c,
            arguments={
                k: v
                for k, v in c["arguments"].items()
                if k not in omit.get(c["name"], ())
            },
        )
        for c in calls
    ]
    return {"id": row["id"], "query": row["query"], "tools": reduced}, expected


def select(first, second, expected):
    return (
        second
        if second is not None and norm_calls(second) == norm_calls(expected)
        else first
    )


def changes_switch(old, allowed):
    """Treat string yes/no like a boolean. Requests can express negation indirectly."""
    for before, after in zip(old, allowed, strict=True):
        for k, v in before["arguments"].items():
            if k not in after["arguments"] and str(v).casefold() in {
                "yes",
                "no",
                "on",
                "off",
            }:
                return True
    return False


def plan(rows, first, history):
    if set(first) != {r["id"] for r in rows} or len(first) != len(rows):
        raise ValueError("Разные множества ID или повторы в первом прогоне")
    result = {}
    for r in rows:
        item = propose(r, first[r["id"]], history)
        if item:
            result[r["id"]] = item
    return result


def compare(rows, first, proposals, second):
    if set(second) != set(proposals):
        raise ValueError("Не все повторные ответы относятся к нужным запросам")
    retry, safe = first.copy(), first.copy()
    for ident, (_, allowed) in proposals.items():
        retry[ident] = select(first[ident], second[ident], allowed)
        if not changes_switch(first[ident], allowed):
            safe[ident] = retry[ident]
    return {
        name: [{"id": r["id"], "calls": source[r["id"]]} for r in rows]
        for name, source in [("base", first), ("retry", retry), ("guarded", safe)]
    }
