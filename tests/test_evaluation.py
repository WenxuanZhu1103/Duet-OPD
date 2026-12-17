import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from duet.data import evaluation_items
from evaluation.generate import force_answers, read_config
from evaluation.grading import grade
from evaluation.prepare import wemath
from evaluation.score import score


class EvaluationTests(unittest.TestCase):
    def test_config_is_blank(self):
        path = Path(__file__).resolve().parents[1] / "evaluation" / "config.example.json"
        cfg = json.loads(path.read_text())
        self.assertTrue(all(x is None for x in cfg["sampling"].values()))
        with self.assertRaisesRegex(ValueError, "sampling.temperature"):
            read_config(path)

    def test_answers(self):
        cases = [
            ("boxed", "0.5", r"\boxed{\frac{1}{2}}", {}),
            ("boxed", "A", r"\boxed{C} then \boxed{A}", {}),
            ("multiletter", "A, C", r"\boxed{C, A}", {}),
            ("mcq", "D", "Option D", {}),
            ("mc_opt", "B", "ANSWER: B", {"options": ["red", "blue"]}),
            ("letter", "C", "(C)", {"nopt": 3}),
        ]
        for kind, answer, text, meta in cases:
            self.assertTrue(grade(text, {"kind": kind, "answer": answer, "meta": meta})[0])

    def test_force_only_missing_answers(self):
        def chat(jobs, params, **kwargs):
            self.assertEqual(len(jobs), 1)
            self.assertTrue(kwargs["continue_final_message"])
            return [SimpleNamespace(outputs=[SimpleNamespace(text="A}")])]

        item = {"id": "a", "kind": "boxed", "answer": "A", "meta": {}}
        texts = [[r"\boxed{B}", "unfinished"]]
        force_answers(SimpleNamespace(chat=chat), [[]], [item], texts, object())
        self.assertEqual(texts[0][0], r"\boxed{B}")
        self.assertEqual(score([item], [{"id": "a", "texts": texts[0]}])["accuracy"], 50.0)

    def test_caption_skips_answer_forcing(self):
        texts = [["A cat in a box."]]
        engine = SimpleNamespace(chat=self.fail)
        force_answers(engine, [[]], [{"kind": "chair"}], texts, object())
        self.assertEqual(texts, [["A cat in a box."]])

    def test_wemath_metadata(self):
        row = {
            "ID": "question",
            "key": "part",
            "option": "A. red; B. blue",
            "question": "Color?",
            "answer": "A",
            "image_path": b"image",
        }
        with patch("evaluation.prepare.parquet_rows", return_value=[row]):
            item, images = next(wemath(None))
        self.assertEqual(item["id"], "question")
        self.assertEqual(item["meta"]["key"], "part")
        self.assertEqual(images, [(b"image", "jpg")])

    def test_cvbench_2d(self):
        items = [
            {
                "id": i,
                "prompt": "q",
                "answer": "B",
                "images": ["img.png"],
                "meta": {"type": kind, "task": task},
            }
            for i, (kind, task) in enumerate(
                [("2D", "Count"), ("3D", "Depth"), ("2D", "Relation"), ("3D", "Distance")]
            )
        ]
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "items.jsonl").write_text("\n".join(map(json.dumps, items)))
            self.assertEqual([x["id"] for x in evaluation_items(tmp)], [0, 2])

    def test_repeated_ids(self):
        items = [{"id": "x", "kind": "letter", "answer": a, "meta": {}} for a in ("A", "B")]
        records = [{"index": i, "id": "x", "texts": ["A", "A"]} for i in range(2)]
        self.assertEqual(score(items, records)["standard_error"], 50.0)
        with self.assertRaises(ValueError):
            score(items, records[::-1])

    def test_chair(self):
        with TemporaryDirectory() as tmp:
            synonyms = Path(tmp) / "synonyms.txt"
            synonyms.write_text("cat, kitten\ndog, puppy\n")
            items = [
                {"id": "a", "kind": "chair", "answer": ["A cat"], "meta": {"seg_objects": ["cat"]}}
            ]
            records = [{"id": "a", "texts": ["Two kittens", "A cat and a puppy"]}]
            metrics = score(items, records, synonyms)
            self.assertEqual(metrics["chair_i"], 25.0)
            self.assertEqual(metrics["chair_s"], 50.0)
            self.assertEqual(metrics["recall"], 100.0)
