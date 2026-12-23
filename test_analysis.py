"""Regression and negative tests of the published study. Only data and Python are needed."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path

from analysis.continuation import verify as stage
from analysis.continuation.refine import changes_switch, implied_default, select
from audit import exact_mcnemar, holm
from common import load, read_rows, user_text
from probe_cases import (
    CASES,
    ROOT,
    build,
    build_pairs,
    pair_results,
    scalar_conflicts,
    verify_cases,
)


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = read_rows("data/dev.jsonl")
        cls.pred = read_rows(ROOT / "pairs.jsonl")

    def test_examples_are_distinct_and_gold_free(self):
        original = deepcopy(self.dev)
        records = build(self.dev)
        self.assertEqual(self.dev, original)
        self.assertEqual(len(records), 16)
        self.assertEqual(len(set(map(user_text, records))), 16)
        self.assertTrue(all(set(r) == {"query", "id", "tools"} for r in records))
        self.assertEqual(tuple(r["id"] for r in records if r["id"] in CASES), CASES)
        for r in self.dev:
            if r["id"] in CASES:
                copy = next(p for p in records if p["id"] == r["id"])
                self.assertEqual(user_text(copy), user_text(r))

    def test_pairs_keep_query_and_replace_one_slot(self):
        rows = build_pairs(self.dev)
        source = {r["id"]: r for r in self.dev}
        self.assertEqual(len(rows), 154)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            ident = a["id"].removesuffix("_in")
            src = source[ident]
            self.assertEqual(b["id"], ident + "_out")
            self.assertEqual(a["query"], b["query"])
            self.assertEqual(b["query"], src["query"])
            self.assertNotIn("answers", a)
            self.assertNotIn("answers", b)
            slots = list(zip(a["tools"], b["tools"], strict=True))
            self.assertEqual(sum(l != r for l, r in slots), 1)
            targets = {v["name"] for v in src["answers"]}
            self.assertEqual(targets, {l["name"] for l, r in slots if l != r})
            self.assertTrue(targets.isdisjoint(v["name"] for v in b["tools"]))

    def test_no_parse_error_scores_as_abstention(self):
        pred = deepcopy(self.pred)
        example = next(p for p in pred if p["id"].endswith("_out") and p["calls"] == [])
        old = pair_results(self.dev, pred)
        example["calls"] = None
        new = pair_results(self.dev, pred)
        self.assertEqual(new["invalid"], old["invalid"] + 1)
        self.assertEqual(new["abstained_absent"], old["abstained_absent"] - 1)
        with self.assertRaises(ValueError):
            pair_results(self.dev, pred[:-1])

    def test_results_match_published_table_in_any_order(self):
        scored = pair_results(self.dev, self.pred[::-1])
        self.assertEqual(scored["n"], 77)
        self.assertEqual(scored["both"], 58)
        self.assertEqual(scored["exact_present"], 63)
        self.assertEqual(scored["abstained_absent"], 70)
        self.assertEqual(scored["switched"], 69)
        self.assertEqual(scored["invalid"], 0)
        with redirect_stdout(io.StringIO()):
            verify_cases(self.dev, read_rows("dev_predictions/full.jsonl"))

    def test_scalar_conflicts_do_not_change_labels(self):
        original = deepcopy(self.dev)
        conflicts = scalar_conflicts(self.dev)
        self.assertEqual(len(conflicts), 8)
        self.assertEqual(sum(map(len, conflicts.values())), 23)
        self.assertEqual(original, self.dev)


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = read_rows("data/dev.jsonl")
        cls.train = read_rows("data/train.jsonl")
        with open("experiments.csv", encoding="utf-8") as f:
            cls.table = list(csv.DictReader(f))[11:]
        cls.weights = load("diagnostics.json")["results"]["full"]["train"]

    def replay(self, table):
        with redirect_stdout(io.StringIO()):
            return stage.verify_run(
                self.train, self.dev, table, self.weights, exact_mcnemar, holm
            )

    def test_replay_and_selection(self):
        metrics = self.replay(self.table)
        self.assertEqual(len(metrics), 6)
        self.assertEqual(sum(metrics["hard_guarded"]["dev"]["correct"]), 252)
        self.assertEqual(sum(metrics["hard_greedy"]["tune"]["correct"]), 161)
        self.assertEqual(load(stage.ROOT / "decision.json")["selected"], "v1")

    def test_reported_score_is_not_trusted(self):
        tampered = deepcopy(self.table)
        tampered[0]["dev_accuracy"] = "0.99"
        with self.assertRaisesRegex(ValueError, "v1_greedy CSV"):
            self.replay(tampered)

    def test_second_pass_may_only_drop_the_proposed_argument(self):
        before = [{"name": "example", "arguments": {"n": 2, "extra": "X"}}]
        allowed = [{"name": "example", "arguments": {"n": 2}}]
        self.assertEqual(select(before, allowed, allowed), allowed)
        for bad in [None, [], [{"name": "example", "arguments": {"n": 3}}]]:
            self.assertEqual(select(before, bad, allowed), before)
        spec = {"description": "Defaults to 'X'."}
        self.assertTrue(implied_default("X", spec, "Show details"))
        self.assertFalse(implied_default("X", spec, "Show X details"))
        self.assertTrue(
            changes_switch([{"arguments": {"flag": "no"}}], [{"arguments": {}}])
        )

    def test_notebook_embeds_the_reviewed_source(self):
        notebook = load(stage.ROOT / "continue_t4.ipynb")
        code = []
        for n, c in enumerate(notebook["cells"]):
            if c["cell_type"] == "code":
                self.assertFalse(c.get("outputs"))
                s = "".join(c["source"])
                compile(s, f"cell_{n}", "exec")
                code.append(s)
        for module in ["curriculum.py", "refine.py"]:
            text = (stage.ROOT / module).read_text(encoding="utf-8")
            self.assertTrue(any(text in c for c in code))

    def test_report_constraints(self):
        text = Path("report.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(text.split()), 1500)
        self.assertIn("ChatGPT", text)
        self.assertTrue(all(case in text for case in CASES))


if __name__ == "__main__":
    unittest.main()
