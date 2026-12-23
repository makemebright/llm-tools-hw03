"""Reproducible, matched samples. This module has no dev or test inputs."""

import math
import random
from collections import Counter, defaultdict
from statistics import mean

from common import digest, negative, training_rows

SEED2 = 72613
SHARED = 1024
REPLACE = 1024
NEG = 512
ARMS = ("uniform", "hard")
METHODS = ("v1", *ARMS)
LR2 = 5e-5
EXPECTED = 160


def schedule(step, total=EXPECTED):
    warm = max(1, round(0.06 * total))
    if step < warm:
        return LR2 * (step + 1) / warm
    return LR2 * (
        0.55 + 0.45 * math.cos(math.pi * (step - warm) / max(1, total - warm - 1))
    )


def ordered(row):
    # Deterministic permutation shared by mining and both arms.
    tools = row["tools"].copy()
    random.Random(f"{SEED2}:{row['id']}").shuffle(tools)
    return dict(row, tools=tools)


def stratum(row, stat):
    return len(row["answers"]), stat["prompt"] // 192, stat["target"] // 24


def validate_train(train):
    if (
        len(train) != 5000
        or len({r["id"] for r in train}) != len(train)
        or any(not r["id"].startswith("tr_") or not r["answers"] for r in train)
    ):
        raise ValueError("Для отбора нужен полный train без повторов")


def make_plan(train, stats):
    validate_train(train)
    by_id = {r["id"]: r for r in train}
    if set(stats) != set(by_id) or any(
        not math.isfinite(s["nll"])
        or not 0 <= s["nll"] <= 5.001
        or s["prompt"] < 1
        or s["target"] < 2
        for s in stats.values()
    ):
        raise ValueError("Неполная или некорректная оценка сложности train")
    rng = random.Random(SEED2)
    order = rng.sample(list(by_id), len(train))
    shared = order[:SHARED]
    uniform = order[SHARED : SHARED + REPLACE]
    buckets = defaultdict(list)

    def key(i):
        return stratum(by_id[i], stats[i])

    for ident in order[SHARED:]:
        buckets[key(ident)].append(ident)
    wanted = Counter(key(i) for i in uniform)
    chosen = {}
    skipped = 0
    for group, n in wanted.items():
        ranked = sorted(buckets[group], key=lambda i: stats[i]["nll"], reverse=True)
        skip = min(len(ranked) // 20, len(ranked) - n)
        skipped += skip
        selected = ranked[skip : skip + n]
        rng.shuffle(selected)
        chosen[group] = selected
    hard = [chosen[key(i)].pop() for i in uniform]
    # Use the same previously unseen negative pairs at exactly the same batch slots.
    seen = {r["id"] for r in training_rows(train, len(train)) if not r["answers"]}
    available = [
        i + "-neg"
        for i, r in by_id.items()
        if negative(r) is not None and i + "-neg" not in seen
    ]
    neg = rng.sample(available, NEG)
    slots = list(range(SHARED + REPLACE + NEG))
    rng.shuffle(slots)
    arms = {}
    info = {}
    for name, pool in zip(ARMS, [uniform, hard], strict=True):
        ids = shared + pool + neg
        arms[name] = [ids[j] for j in slots]
        info[name] = dict(
            rows=len(ids),
            positive=SHARED + REPLACE,
            negative=NEG,
            avg_nll_positive=mean(stats[i]["nll"] for i in shared + pool),
            avg_nll_variable=mean(stats[i]["nll"] for i in pool),
            calls=dict(Counter(len(by_id[i]["answers"]) for i in shared + pool)),
            order_hash=digest(arms[name]),
        )
        if len(set(ids)) != len(ids) or set(neg) & seen:
            raise ValueError("Повтор id или старой отрицательной пары")
    if any(
        (l != r if l.endswith("-neg") else key(l) != key(r))
        for l, r in zip(*arms.values(), strict=True)
    ):
        raise ValueError("Группы или позиции отрицательных примеров отличаются")
    return dict(
        arms=arms,
        stats=info,
        seed=SEED2,
        available_negative=len(available),
        common_positive=SHARED + len(set(uniform) & set(hard)),
        trimmed_in_used_groups=skipped,
        stats_sha=digest(stats),
    )


def materialize(train, ids):
    source = {r["id"]: r for r in train}
    if len(set(ids)) != len(ids):
        raise ValueError("Повтор обучающего примера")
    result = []
    for i in ids:
        r = negative(source[i[:-4]]) if i.endswith("-neg") else source[i]
        if r is None or r["id"] != i:
            raise ValueError("Невозможно построить пример из train")
        result.append(ordered(r))
    return result
