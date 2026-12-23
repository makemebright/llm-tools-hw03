"""One annotated train example per prompt. Selection never receives dev labels."""

import math
import re
from collections import Counter, defaultdict

from common import compact, user_text


def signature(tool):
    # Match the schema visible to the model, not the hidden default field.
    return user_text({"tools": [tool], "query": ""})


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def describe(tk, sample):
    return len(tk.encode(user_text(sample) + compact(sample["answers"]), add_special_tokens=False))


class Selector:
    def __init__(self, train, tk):
        self.by_id = {r["id"]: r for r in train}
        self.documents = {}
        self.vocab = Counter()
        self.by_tool = defaultdict(set)
        self.lengths = {}
        self.visible = {}
        self.shapes = defaultdict(list)
        for r in train:
            i = r["id"]
            parts = words(r["query"])
            self.documents[i] = parts
            self.vocab.update(parts)
            n = describe(tk, r)
            self.lengths[i] = n
            self.visible[i] = {t["name"] for t in r["tools"]}
            if n > 640:
                continue
            correct = {a["name"] for a in r["answers"]}
            self.shapes[len(r["answers"])].append(i)
            for tool in r["tools"]:
                if tool["name"] in correct:
                    self.by_tool[signature(tool)].add(i)
        self.idf2 = {w: math.log((len(train) + 1) / (n + 1)) ** 2 for w, n in self.vocab.items()}
        self.norm = {i: self.magnitude(tokens) for i, tokens in self.documents.items()}
        for bucket in self.shapes.values():
            bucket.sort(key=lambda i: (self.lengths[i], i))

    def magnitude(self, tokens):
        return math.sqrt(math.fsum(self.idf2.get(w, 0.0) for w in sorted(tokens))) or 1.0

    def choose(self, query, tools):
        tokens = words(query)
        scale = self.magnitude(tokens)
        names = {t["name"] for t in tools}
        candidates = set()
        for tool in tools:
            candidates.update(self.by_tool.get(signature(tool), ()))
        if not candidates:
            return None

        def weight(i):
            dot = math.fsum(self.idf2[w] for w in sorted(tokens & self.documents[i]))
            return dot / (scale * self.norm[i])

        top = min(candidates, key=lambda i: (-weight(i), i))
        sample = self.by_id[top]
        n = self.lengths[top]
        candidates = self.shapes[len(sample["answers"])]

        # Exclude every name from the target tools, including distractors.
        def allowed(i):
            return abs(self.lengths[i] - n) <= max(12, round(0.08 * n)) and names.isdisjoint(
                self.visible[i]
            )

        alternative = min(
            (i for i in candidates if allowed(i)),
            key=lambda i: (
                abs(len(self.by_id[i]["tools"]) - len(sample["tools"])),
                abs(self.lengths[i] - n),
                i,
            ),
            default=None,
        )
        if alternative is None:
            return None
        return dict(
            matched=top,
            control=alternative,
            similarity=round(weight(top), 7),
            matched_len=n,
            control_len=self.lengths[alternative],
        )

    def assign(self, rows):
        return {r["id"]: self.choose(r["query"], r["tools"]) for r in rows}

    def prompts(self, assignments, mode):
        if mode not in ("matched", "control"):
            raise ValueError(mode)
        return {
            i: [self.by_id[selection[mode]]] if selection else []
            for i, selection in assignments.items()
        }
