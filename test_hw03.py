"""Локальные проверки без загрузки весов. Сначала выполните python prepare.py."""

import itertools
import tempfile
import unittest
from pathlib import Path

import torch

from audit import exact_mcnemar, holm, matches_default
from common import (
    compact,
    digest,
    negative,
    parse,
    prompt,
    read_rows,
    shots,
    split_dev,
    training_rows,
    write_rows,
)
from design import PILOT_N
from metrics import argument_mismatches, check_predictions, order_probe, paired
from score import norm_calls
from train import collate, microbatches
from workflow import match_subset


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = read_rows("data/train.jsonl")
        cls.dev = read_rows("data/dev.jsonl")

    def test_negatives(self):
        before = digest(self.train)
        count = 0
        for row in self.train:
            result = negative(row)
            if result is None:
                continue
            count += 1
            self.assertTrue(result["tools"])
            self.assertEqual(result["answers"], [])
            self.assertFalse(
                {a["name"] for a in row["answers"]} & {t["name"] for t in result["tools"]}
            )
        self.assertEqual(count, 2918)
        self.assertEqual(before, digest(self.train))

    def test_same_queries(self):
        for size in (PILOT_N, 5000):
            pos = training_rows(self.train, size, False)
            aug = training_rows(self.train, size)
            self.assertEqual([r["query"] for r in pos], [r["query"] for r in aug])
            self.assertEqual(sum(not r["answers"] for r in aug), size // 4)
            self.assertEqual(len(set(r["id"] for r in aug)), len(aug))
            self.assertEqual(aug, training_rows(self.train, size))
            self.assertTrue(all(r["answers"] for r in pos))

    def test_dev(self):
        tune, control = split_dev(self.dev)
        self.assertEqual((len(tune), len(control)), (200, 100))
        self.assertEqual(sum(not r["answers"] for r in control), 20)
        self.assertEqual(len({r["id"] for r in tune + control}), 300)

    def test_prompt_has_no_label_or_id(self):
        class Echo:
            def apply_chat_template(self, messages, **kwargs):
                return compact(messages)

            def encode(self, text, **kwargs):
                return text

        row = dict(self.train[0], id="secret_row", answers="secret_label")
        for demos in [[], shots(self.train)]:
            p = prompt(Echo(), row, demos)
            self.assertNotIn("secret", p)
            self.assertEqual(p.count('"role":"assistant"'), len(demos))
        self.assertEqual([len(r["answers"]) for r in shots(self.train)], [1, 0, 2])

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "out.jsonl"
            write_rows(path, [{"id": "abc"}] * 2)
            with self.assertRaises(ValueError):
                read_rows(path)


class FormatTests(unittest.TestCase):
    def test_null_is_not_abstention(self):
        self.assertEqual(parse(" [] "), [])
        for bad in [
            "{}",
            "null",
            "[1]",
            '[{"name":"a","arguments":1}]',
            "[] text",
            '[{"name":"a","arguments":{"a":1,"a":2}}]',
            '[{"name":"a","arguments":{"n":NaN}}]',
        ]:
            self.assertIsNone(parse(bad))
        with self.assertRaises(ValueError):
            check_predictions([dict(id="a", calls=None)], [dict(id="a")], 0.95)

    def test_types_and_duplicates(self):
        def f(v):
            return dict(name="echo", arguments=dict(x=v))

        self.assertEqual(norm_calls([f(1), f(2)]), norm_calls([f(2.0), f(1.0)]))
        for val in [True, "1"]:
            self.assertNotEqual(norm_calls([f(1)]), norm_calls([f(val)]))
        self.assertNotEqual(norm_calls([f(1)]), norm_calls([f(1), f(1)]))
        for order in itertools.permutations([f(1), f(2), f(3)]):
            mismatches = argument_mismatches([f(1), f(2), f(4)], order)
            self.assertEqual(len(mismatches), 1)
            self.assertEqual(mismatches[0][3]["x"], 3)

    def test_alignment(self):
        pred = [dict(id="x", calls=[]), dict(id="y", calls=None)]
        self.assertEqual(match_subset(pred, list(reversed(pred))), 0.5)
        with self.assertRaises(ValueError):
            check_predictions(pred, [dict(id="x"), dict(id="z")])
        refs = [dict(id="x", tools=[1], answers=[]), dict(id="y", tools=[1, 2], answers=[])]
        counts, _ = order_probe(refs, pred, [pred[0], dict(id="y", calls=[])])
        self.assertEqual(counts["fixed"], 1)
        self.assertEqual(counts["single_changed"], 0)

    def test_paired(self):
        a, b = dict(correct=[1, 0, 1, 1]), dict(correct=[0, 1, 0, 1])
        d = paired(a, b)
        self.assertEqual((d["wins"], d["losses"], d["delta"]), (1, 2, -0.25))
        self.assertEqual(paired(a, a)["ci"], [0.0, 0.0])


class AuditTests(unittest.TestCase):
    def test_exact_mcnemar(self):
        self.assertEqual(exact_mcnemar(0, 0), 1.0)
        self.assertEqual(exact_mcnemar(5, 5), 1.0)
        self.assertEqual(exact_mcnemar(4, 0), 0.125)
        self.assertEqual(exact_mcnemar(1, 7), 18 / 256)
        self.assertEqual(exact_mcnemar(1, 7), exact_mcnemar(7, 1))

    def test_holm(self):
        self.assertEqual(holm([0.75, 0.01, 0.01, 0.8]), [1.0, 0.04, 0.04, 1.0])
        self.assertEqual(holm([0.04, 0.02, 0.03]), [0.06, 0.06, 0.06])

    def test_default_types(self):
        self.assertTrue(matches_default({"default": 1}, 1.0))
        self.assertTrue(matches_default({"default": False}, False))
        self.assertFalse(matches_default({"default": "1"}, 1))
        self.assertFalse(matches_default({"default": 1}, True))
        self.assertFalse(matches_default({"default": ""}, ""))
        self.assertFalse(matches_default({}, None))


class TrainingTests(unittest.TestCase):
    def test_mask(self):
        batch = [([3, 5, 7], [11, 12, 2]), ([3], [19, 2])]
        ids, mask, keep, labels, weights = collate(batch, 0)
        self.assertEqual(ids.tolist(), [[3, 5, 7, 11, 12], [3, 19, 0, 0, 0]])
        self.assertEqual(ids[keep].tolist(), [7, 11, 12, 3, 19])
        self.assertEqual(labels.tolist(), [11, 12, 2, 19, 2])
        self.assertTrue(torch.all(mask[keep] == 1))
        self.assertEqual(weights.tolist(), [1.0] * 5)
        self.assertAlmostEqual(float(collate(batch, 0, True)[-1].sum()), 2.0, places=5)

    def test_batch_budget(self):
        batch = [
            ([i] * size, [2] * target)
            for i, (size, target) in enumerate([(180, 36), (650, 220), (500, 120)] * 5)
        ]
        groups = list(microbatches(batch, True))
        self.assertEqual(sum(map(len, groups)), len(batch))
        for group in groups:
            self.assertLessEqual(len(group) * max(len(p) + len(y) for p, y in group), 2048)
            self.assertLessEqual(sum(len(y) for _, y in group), 320)


if __name__ == "__main__":
    unittest.main()
