"""Общий контракт данных, промпта и оценки. Для чтения JSONL достаточно Python."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SEED = 2603
MAX_NEW = 320
SYSTEM = (
    "Select the tools that fulfill the request. Return ONLY a JSON array of calls "
    'like [{"name":"tool_name","arguments":{"parameter":"value"}}]. '
    "Return [] if no listed tool fits. Use exact tool and parameter names. "
    "Respect types, including strings of digits. Omit unspecified optional arguments. "
    "Make separate calls for distinct inputs, even to the same tool. No markdown."
)


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(obj):
    return hashlib.sha256(compact(obj).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_rows(path, rows):
    atomic(path, "".join(compact(r) + "\n" for r in rows))


def read_rows(path):
    rows, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or not isinstance(obj.get("id"), str) or obj["id"] in seen:
                raise ValueError(f"{path}, строка {i} — нужен уникальный строковый id")
            seen.add(obj["id"])
            rows.append(obj)
    if not rows:
        raise ValueError(f"Пустой файл {path}")
    return rows


def unique_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Повтор ключа")
    return dict(pairs)


def parse(text):
    """Ошибку разбора запрещено превращать в семантический отказ []."""
    try:
        calls = json.loads(text, object_pairs_hook=unique_object)
        compact(calls)  # отклоняем NaN, Infinity и переполнение float
        if not isinstance(calls, list):
            return None
        for c in calls:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                return None
            if not isinstance(c.get("arguments"), dict):
                return None
        return calls
    except (ValueError, TypeError, RecursionError):
        return None


def negative(r):
    used = {c["name"] for c in r["answers"]}
    left = [t for t in r["tools"] if t["name"] not in used]
    if not left or not used:
        return None
    return dict(r, id=r["id"] + "-neg", tools=left, answers=[])


def training_rows(train, count, negatives=True):
    """Контроль повторяет те же запросы с исходными инструментами и ответами."""
    if not 1 <= count <= len(train):
        raise ValueError("Неверное число исходных строк")
    rng = random.Random(SEED)
    pos = rng.sample(train, len(train))[:count]
    eligible = [r for r in pos if negative(r) is not None]
    extra = rng.sample(eligible, count // 4)
    paired = [negative(r) if negatives else dict(r, id=r["id"] + "-rep") for r in extra]
    samples = pos + paired
    rng.shuffle(samples)
    return samples


def split_dev(dev):
    """Заранее фиксируем 160+40 примеров для выбора и 80+20 для контроля."""
    rng = random.Random(SEED)
    yes = [r for r in dev if r["answers"]]
    no = [r for r in dev if not r["answers"]]
    if (len(yes), len(no)) != (240, 60):
        raise ValueError("Нужен официальный dev")
    rng.shuffle(yes)
    rng.shuffle(no)
    tuning = yes[:160] + no[:40]
    audit = yes[160:] + no[40:]
    rng.shuffle(tuning)
    rng.shuffle(audit)
    return tuning, audit


def shots(train):
    by_id = {r["id"]: r for r in train}
    return [by_id["tr_1755"], negative(by_id["tr_2893"]), by_id["tr_0049"]]


def user_text(r):
    # Значения default в исходных данных бывают примерами чужих запросов.
    tools = []
    for t in r["tools"]:
        params = {
            k: (str(v["type"]) + " — " + str(v.get("description", ""))).strip()
            for k, v in t["parameters"].items()
        }
        tools.append(compact(dict(name=t["name"], description=t["description"], parameters=params)))
    return "Available tools (one per line)\n" + "\n".join(tools) + "\nRequest: " + r["query"]


def prompt(tokenizer, row, demos=()):
    messages = [dict(role="system", content=SYSTEM)]
    for ex in demos:
        messages.extend(
            [
                dict(role="user", content=user_text(ex)),
                dict(role="assistant", content=compact(ex["answers"])),
            ]
        )
    messages.append(dict(role="user", content=user_text(row)))
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(text, add_special_tokens=False)


def encode_example(tokenizer, row):
    p = prompt(tokenizer, row)
    y = tokenizer.encode(compact(row["answers"]), add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    return p, y


def model_source():
    return MODEL, {"revision": REVISION}


def get_tokenizer():
    from transformers import AutoTokenizer

    name, kwargs = model_source()
    return AutoTokenizer.from_pretrained(name, **kwargs)


def lengths(values):
    seq = sorted(values)
    return {
        "p50": seq[math.ceil(0.5 * len(seq)) - 1],
        "p95": seq[math.ceil(0.95 * len(seq)) - 1],
        "max": seq[-1],
        "sum": sum(seq),
    }
