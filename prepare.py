"""Загрузка неизменяемого среза задания и проверка данных."""

import argparse
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

from common import (
    MAX_NEW,
    compact,
    encode_example,
    file_sha,
    get_tokenizer,
    lengths,
    negative,
    parse,
    read_rows,
    split_dev,
    training_rows,
)

COMMIT = "1347d27bbeef34551cee8e9ac4983541487af2f4"
SOURCE = f"https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{COMMIT}/homeworks/hw03_lora_tools"
HASHES = {
    "train": "57690995b6177670a1ad524a2a8b8d0f0a6db6ad58d401b0c92ed262c6c32c1b",
    "dev": "a602738888273e8690a75e2e3427a115d45112cad1800374749c568d78b905db",
    "test_inputs": "b3ae1cc7d8a05f19eea416c3c41d112c1a41a98320abdbdb6c7eca3adeeee1fa",
}
SCORER = "3783103806f0364aac954bfdd1b52262a57f0dbda4d229b21b74564999649120"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fetch(name):
    path = Path("data") / (name + ".jsonl")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        temp = path.with_suffix(".part")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(f"{SOURCE}/{path}", timeout=90) as f:
                    temp.write_bytes(f.read())
                require(file_sha(temp) == HASHES[name], f"Не совпала SHA-256 для {name}")
                temp.replace(path)
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    require(file_sha(path) == HASHES[name], f"{path} отличается от курса. Сохраните его отдельно.")
    return read_rows(path)


def prepare(tokens=False):
    require(file_sha("score.py") == SCORER, "Изменён официальный score.py")
    train, dev, test = map(fetch, HASHES)
    require((len(train), len(dev), len(test)) == (5000, 300, 500), "Размеры выборок")
    require(len({r["query"] for r in train + dev + test}) == 5800, "Повтор запроса")
    require(all("answers" not in r for r in test), "Закрытые ответы недопустимы")
    for r in train + dev:
        require(parse(compact(r["answers"])) is not None, r["id"])
        require({c["name"] for c in r["answers"]} <= {t["name"] for t in r["tools"]}, r["id"])
    require(all(r["answers"] for r in train), "В train появились отказы")
    augmented = training_rows(train, len(train))
    results = {
        "train_calls": dict(Counter(len(r["answers"]) for r in train)),
        "train_distinct_functions": dict(
            Counter(len({a["name"] for a in r["answers"]}) for r in train)
        ),
        "can_remove_all_targets": sum(negative(r) is not None for r in train),
        "augmented": len(augmented),
        "negatives": sum(not r["answers"] for r in augmented),
        "dev_tune_control": list(map(len, split_dev(dev))),
        "test": len(test),
    }
    if tokens:
        tk = get_tokenizer()
        examples = [encode_example(tk, r) for r in augmented]
        results["train_total_tokens"] = lengths([len(p) + len(y) for p, y in examples])
        results["train_target_tokens"] = lengths([len(y) for p, y in examples])
        results["targets_over_generation_limit"] = sum(len(y) > MAX_NEW for _, y in examples)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", action="store_true")
    print(json.dumps(prepare(ap.parse_args().tokens), indent=2))
