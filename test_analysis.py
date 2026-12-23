"""Regression and negative tests of the published study. Only data and Python are needed."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path

from analysis.continuation import verify as stage
from analysis.continuation.refine import changes_switch, implied_default, select
from analysis.transfer import probe as rename_probe
from analysis.transfer import verify as transfer
from audit import check_design, exact_mcnemar, holm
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
from score import norm_calls, score


class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log = load("diagnostics.json")
        cls.dev = read_rows("data/dev.jsonl")

    def test_test_files_cover_the_same_inputs(self):
        ids = [r["id"] for r in read_rows("data/test_inputs.jsonl")]
        self.assertEqual(len(ids), 500)
        for stem in ("test_answers_base", "test_answers"):
            answers = read_rows(stem + ".jsonl")
            self.assertEqual([p["id"] for p in answers], ids)
            for p in answers:
                self.assertEqual(set(p), {"id", "calls"})
                for c in p["calls"] or []:
                    self.assertEqual(set(c), {"name", "arguments"})
                    self.assertIsInstance(c["name"], str)
                    self.assertIsInstance(c["arguments"], dict)
            if stem == "test_answers":
                self.assertGreaterEqual(
                    sum(p["calls"] is not None for p in answers), 475
                )

    def test_repeated_refs_are_scored_but_not_listed_as_variants(self):
        with open("experiments.csv", encoding="utf-8") as f:
            names = [row["name"] for row in csv.DictReader(f)]
        self.assertEqual(len(set(names)), len(names))
        self.assertIn("full", names)
        self.assertTrue({"s2_v1_greedy", "s3_direct"}.isdisjoint(names))
        for path in (
            "analysis/continuation/dev/v1/greedy.jsonl",
            "analysis/transfer/direct.jsonl",
        ):
            stats = score(read_rows(path), self.dev)
            self.assertEqual(
                stats["accuracy"], self.log["results"]["full"]["dev"]["accuracy"]
            )

    def test_design_check_rejects_mismatched_comparisons(self):
        for arm, field in [
            ("attn16", "seed"),
            ("lora8", "steps"),
            ("qlora16", "input_tokens"),
        ]:
            results = deepcopy(self.log["results"])
            results[arm]["train"][field] += 1
            with self.subTest(arm=arm, field=field), self.assertRaises(ValueError):
                check_design(results, self.log["variant"])

    def test_report_performance_table_matches_official_scorer(self):
        table = (
            Path("report.md")
            .read_text(encoding="utf-8")
            .split("## Что изменило качество")[1]
        )
        rows = [line for line in table.splitlines() if line.startswith("| ")][:12]
        for (name, entry), line in zip(
            self.log["results"].items(), rows[1:], strict=True
        ):
            fields = [s.strip().strip("*") for s in line.strip("|").split("|")]
            self.assertEqual(fields[0].split()[0], name)
            result = score(read_rows(f"dev_predictions/{name}.jsonl"), self.dev)
            percentages = [
                f"{result[k] * 100:.1f}".replace(".", ",")
                for k in ("accuracy", "name_accuracy", "valid_share")
            ]
            self.assertEqual(fields[4:7], percentages, name)
            correct = [0, 0, 0]
            for ref, item in zip(self.dev, result["details"], strict=True):
                correct[min(2, len(ref["answers"]))] += int(item["correct"])
            self.assertEqual(list(map(int, fields[7:])), correct, name)
            if entry["train"]:
                t = entry["train"]
                numbers = [
                    t["trainable_params"] / 1e6,
                    t["train_minutes"],
                    t["peak_memory_gb"],
                ]
                self.assertEqual(
                    fields[1:4], [f"{v:.2f}".replace(".", ",") for v in numbers], name
                )

    def test_readme_paired_counts(self):
        results = self.log["results"]
        lines = Path("README.md").read_text(encoding="utf-8").splitlines()
        table = [
            line
            for line in lines
            if line.startswith("| ") and " → " in line and " / " in line
        ]
        self.assertEqual(len(table), 7)
        for line in table:
            _, arms, counts, delta, control = [
                x.strip() for x in line.strip("|").split("|")
            ]
            a, b = [results[k] for k in arms.split(" → ")]
            transitions = list(
                zip(a["dev"]["correct"], b["dev"]["correct"], strict=True)
            )
            wins, losses = transitions.count((0, 1)), transitions.count((1, 0))
            self.assertEqual(counts, f"{wins} / {losses}")
            self.assertAlmostEqual(
                float(delta.replace(",", ".").replace("−", "-")),
                (wins - losses) / 3,
                places=2,
            )
            self.assertEqual(
                int(control.replace("−", "-")),
                sum(b["audit"]["correct"]) - sum(a["audit"]["correct"]),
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
            cls.table = [r for r in csv.DictReader(f) if r["name"].startswith("s2_")]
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
        with self.assertRaisesRegex(ValueError, "v1_guarded CSV"):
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


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = read_rows("data/dev.jsonl")
        cls.train = read_rows("data/train.jsonl")
        cls.plans = load(transfer.ROOT / "assignment.json")
        cls.pred = {
            m: read_rows(transfer.ROOT / (m + ".jsonl")) for m in transfer.MODES
        }

    def test_official_scores_and_repeat(self):
        with open("experiments.csv", encoding="utf-8") as f:
            table = [r for r in csv.DictReader(f) if r["name"].startswith("s3_")]
        weights = load("diagnostics.json")["results"]["full"]["train"]
        with redirect_stdout(io.StringIO()):
            groups = transfer.verify_run(
                self.train, self.dev, table, weights, exact_mcnemar, holm
            )
        hits = [sum(groups["dev"][m]["correct"]) for m in transfer.MODES]
        self.assertEqual(hits, [246, 243, 222, 247])
        self.assertEqual(groups["dev"]["matched"]["by_calls"]["0"], [44, 60])
        self.assertEqual(load(transfer.ROOT / "decision.json")["selected"], "direct")

    def test_rerun_excludes_unparsed_and_rejects_missing(self):
        rows = read_rows("data/test_inputs.jsonl")
        pred = read_rows("test_answers.jsonl")
        repeat = read_rows(transfer.ROOT / "v1_rerun.jsonl")
        self.assertEqual(transfer.agreement(pred, pred, rows)["agreed"], 497)
        same = transfer.agreement(pred, repeat[::-1], rows)
        self.assertEqual(same["agreed"], 496)
        self.assertEqual(same["different"], ["t_0232"])
        with self.assertRaises(ValueError):
            transfer.agreement(pred, repeat[:-1], rows)

    def test_control_cannot_contain_the_same_example(self):
        blind = transfer.blind(self.dev)
        self.assertTrue(all(set(r) == {"id", "tools", "query"} for r in blind))
        data = deepcopy(self.plans)
        chosen = next(v for v in data.values() if v)
        chosen["control"] = chosen["matched"]
        with self.assertRaisesRegex(ValueError, "Пересечение имён"):
            transfer.check_assignments(self.train, blind, data)

    def test_consensus_and_fallback_are_enforced(self):
        covered = {i for i, v in self.plans.items() if v}
        self.assertEqual(len(covered), 280)
        self.assertEqual(
            transfer.check_consensus(self.pred, covered), ["d_0049", "d_0134"]
        )
        preds = deepcopy(self.pred)
        record = next(p for p in preds["matched"] if p["id"] not in covered)
        record["calls"] = [] if record["calls"] else None
        with self.assertRaisesRegex(ValueError, "отсутствии пары"):
            transfer.check_consensus(preds, covered)

    def test_counterfactual_changes_only_the_demo(self):
        inp = transfer.blind(self.dev)
        cases = rename_probe.build(self.train, inp, self.plans, self.pred["matched"])
        self.assertEqual(len(cases), 15)
        self.assertEqual(
            sum(
                old in rename_probe.names(demo["answers"])
                for _, demo, _, old, _ in cases
            ),
            10,
        )
        before = {r["id"]: r for r in inp}
        for r, demo, edit, old, new in cases:
            self.assertEqual(before[r["id"]], r)
            self.assertTrue({old, new}.isdisjoint(rename_probe.names(r["tools"])))
            restored = deepcopy(edit)
            for item in restored["tools"] + restored["answers"]:
                if item["name"] == new:
                    item["name"] = old
            self.assertEqual(restored, demo)

    def test_renamed_functions_follow_the_demo(self):
        with redirect_stdout(io.StringIO()):
            results = transfer.check_probes(
                self.train, self.dev, self.plans, self.pred["matched"]
            )
        self.assertEqual(len(results), 15)
        self.assertTrue(all(r["cpu_matches_gpu"] and r["tracks"] for r in results))
        cases = rename_probe.build(
            self.train, self.dev, self.plans, self.pred["matched"]
        )
        responses = {
            p["id"]: p["calls"] for p in read_rows(transfer.ROOT / "renamed.jsonl")
        }
        other_changes = []
        for r, _, _, old, new in cases:
            i = r["id"]
            original = responses[i + "_orig"]
            renamed = [
                {**c, "name": new if c["name"] == old else c["name"]} for c in original
            ]
            if norm_calls(renamed) != norm_calls(responses[i + "_edit"]):
                other_changes.append(i)
        self.assertEqual(other_changes, ["d_0255"])

    def test_unavailable_calls_in_each_mode(self):
        inventory = {r["id"]: rename_probe.names(r["tools"]) for r in self.dev}
        require_refusal = {r["id"] for r in self.dev if not r["answers"]}
        for mode, answers in self.pred.items():
            outside = {
                p["id"]
                for p in answers
                if rename_probe.names(p["calls"]) - inventory[p["id"]]
            }
            self.assertEqual(len(outside), 15 if mode == "matched" else 0)
            self.assertTrue(outside <= require_refusal)

    def test_transfer_notebook_has_reviewed_selector_and_no_outputs(self):
        nb = load(transfer.ROOT / "transfer_t4.ipynb")
        selector = (transfer.ROOT / "retrieve.py").read_text(encoding="utf-8")
        code = []
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                self.assertFalse(cell["outputs"])
                body = "".join(cell["source"])
                compile(body, "transfer_t4", "exec")
                code.append(body)
        self.assertTrue(any(selector in body for body in code))


if __name__ == "__main__":
    unittest.main()
