# Copyright (c) 2026 Kataglyphis
# SPDX-License-Identifier: Apache-2.0
import base64
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_embedding
import export_genai

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "models" / "embeddinggemma_2" / "model.json").read_text(encoding="utf-8"))
CONTRACT = json.loads(export_embedding.CONTRACT.read_text(encoding="utf-8"))
SPECS = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "models").glob("*/model.json"))]
OPTIONS = {"bypass": {"from": "merged", "to": "words"}, "output": "point", "accuracy_level": 4}


def named(*names):
    return [SimpleNamespace(name=name) for name in names]


def node(op, inputs, outputs, *attributes):
    return SimpleNamespace(op_type=op, input=list(inputs), output=list(outputs), attribute=named(*attributes))


def graph():
    """A stand-in for onnx's GraphProto: words and picture features merge, two layers follow, then the point."""
    return SimpleNamespace(
        node=[node("Gather", ["table", "input_ids"], ["words"]), node("Concat", ["words", "image_features"], ["merged"]),
              node("Split", ["merged"], ["half", "rest"]), node("MatMulNBits", ["half", "weight"], ["states"], "bits", "accuracy_level"),
              node("ReduceMean", ["states", "attention_mask"], ["point"])],
        input=named("input_ids", "attention_mask", "image_features"), output=named("states", "point"),
        initializer=named("table", "weight", "picture_weight"), value_info=named("words", "merged", "half"))


def attribute(name, value):
    return SimpleNamespace(name=name, value=value)


class Points(list):
    """Enough of a numpy vector for the checks: elementwise products and their sum."""

    def __mul__(self, other):
        return Points(a * b for a, b in zip(self, other, strict=True))

    def sum(self):
        return math.fsum(self)


class ExportEmbeddingTests(unittest.TestCase):
    def test_the_text_part_reads_tokens_only_and_gives_one_point(self):
        g = graph()
        export_embedding.text_part(g, OPTIONS, attribute)
        self.assertEqual(["Gather", "Split", "MatMulNBits", "ReduceMean"], [n.op_type for n in g.node])
        self.assertEqual(["words"], g.node[1].input, "the layers read the words, not the merged features")
        self.assertEqual(["input_ids", "attention_mask"], [v.name for v in g.input])
        self.assertEqual(["point"], [v.name for v in g.output])
        self.assertEqual(["table", "weight"], [t.name for t in g.initializer])
        self.assertEqual(["words", "half"], [v.name for v in g.value_info])

    def test_every_quantized_product_computes_in_int8(self):
        g = graph()
        export_embedding.text_part(g, OPTIONS, attribute)
        (product,) = [n for n in g.node if n.op_type == "MatMulNBits"]
        self.assertEqual([("bits", None), ("accuracy_level", 4)], [(a.name, getattr(a, "value", None)) for a in product.attribute])

    def test_a_graph_of_another_make_is_refused(self):
        for change, message in ((lambda g: setattr(g.node[2], "input", ["words"]), "no node reads merged"),
                                (lambda g: setattr(g.node[3], "op_type", "MatMul"), "has no MatMulNBits"),
                                (lambda g: g.node[3].input.append("image_features"), "the text part reads")):
            g = graph()
            change(g)
            with self.assertRaisesRegex(SystemExit, message):
                export_embedding.text_part(g, OPTIONS, attribute)

    def test_the_directory_holds_the_graph_and_the_published_files_unchanged(self):
        saved = SimpleNamespace(graph=graph(), SerializeToString=lambda deterministic: b"text part")
        onnx = SimpleNamespace(load=lambda path, load_external_data: saved, helper=SimpleNamespace(make_attribute=attribute))
        spec = {**SPEC, "embedding": {**SPEC["embedding"], **OPTIONS}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"onnx": onnx}):
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            src.mkdir()
            for file in [SPEC["upstream"]["checkpoint"], *SPEC["upstream"]["files"]]:
                (src / file["file"]).write_text(file["file"])
            export_embedding.export(src, out, spec)
            self.assertEqual({"model.onnx": "text part", **{n: n for n in ("model_quantized.onnx_data", "tokenizer.json",
                                                                          "config_sentence_transformers.json")}},
                             {p.name: p.read_text() for p in out.iterdir()})

    def test_a_file_in_a_folder_of_the_repository_keeps_a_plain_name_in_the_lock(self):
        base = f"{SPEC['upstream']['repository']}/resolve/{SPEC['upstream']['commit']}"
        weights = SPEC["upstream"]["checkpoint"]
        self.assertIn(f"{weights['sha256']}  model_quantized.onnx_data  {base}/onnx/model_quantized.onnx_data",
                      export_genai.upstream_lock(SPEC).splitlines())


class ContractTests(unittest.TestCase):
    def case(self, **changes):
        point = base64.b64encode(struct.pack("<2f", 1.0, 0.0)).decode()
        return {"name": "c", "model": "m", "text": "a", "token_count": 2, "ids": [2, 1], "min_cosine": 0.999, "point": point, **changes}

    def problems(self, ids, point, **changes):
        case = self.case(**changes)
        recorded = Points(struct.unpack("<2f", base64.b64decode(case["point"])))
        with mock.patch.object(export_embedding, "recorded_point", return_value=recorded):
            return export_embedding.case_problems(case, ids, Points(point), "alone")

    def test_a_case_holds_with_its_tokens_and_a_near_point_of_length_one(self):
        self.assertEqual([], self.problems([2, 1], [1.0, 0.0]))
        self.assertIn("2 tokens", self.problems([2, 7], [1.0, 0.0])[0])
        self.assertIn("1 tokens", self.problems([2], [1.0, 0.0])[0])
        self.assertIn("the length 2.0", self.problems([2, 1], [2.0, 0.0])[0])
        self.assertIn("cosine 0.6", self.problems([2, 1], [0.6, 0.8])[0])
        self.assertEqual(2, len(self.problems([2, 1], [math.nan, 0.0])), "a NaN is no point")

    def test_a_question_finds_its_stretches_in_the_recorded_order(self):
        points = {"q": Points([1.0, 0.0]), "near": Points([0.8, 0.6]), "far": Points([0.0, 1.0])}
        self.assertEqual([], export_embedding.search_problems({"question": "q", "nearest_first": ["near", "far"]}, points))
        self.assertEqual(["q: found ['near', 'far'], not ['far', 'near']"],
                         export_embedding.search_problems({"question": "q", "nearest_first": ["far", "near"]}, points))

    def test_every_case_runs_alone_and_in_one_batch(self):
        asked = []

        class Embedder:
            def __init__(self, model_dir):
                pass

            def ids(self, text):
                return [2, 1]

            def points(self, batch):
                asked.append(len(batch))
                return [Points([1.0, 0.0]) if len(batch) == 1 else Points([0.0, 1.0]) for _ in batch]

        contract = {"cases": [self.case(), self.case(name="d")], "searches": []}
        with mock.patch.object(export_embedding, "recorded_point", return_value=Points([1.0, 0.0])):
            problems = export_embedding.contract_problems(Path("m"), contract, Embedder)
        self.assertEqual([1, 1, 2], asked)
        self.assertEqual(2, len([p for p in problems if "in a batch" in p]), "a wrong mask shows in the batch only")

    def test_a_model_without_a_case_fails(self):
        self.assertEqual(["other: no case in text-embedding-v1.json"], export_embedding.contract_problems(Path("other"), CONTRACT))

    def test_every_embedding_model_has_cases_whose_points_have_its_size_and_length_one(self):
        for spec in [s for s in SPECS if s.get("kind") == "text-embedding"]:
            options = spec["embedding"]
            cases = [c for c in CONTRACT["cases"] if c["model"] == options["directory"]]
            self.assertGreater(max(c["token_count"] for c in cases), 1024, "one text is longer than the attention's window")
            for case in cases:
                point = struct.unpack(f"<{options['dimensions']}f", base64.b64decode(case["point"]))
                self.assertAlmostEqual(1.0, math.hypot(*point), places=4, msg=case["name"])
                self.assertLessEqual(case["token_count"], options["max_tokens"])

    def test_every_search_names_cases_of_its_model(self):
        for search in CONTRACT["searches"]:
            names = {c["name"] for c in CONTRACT["cases"] if c["model"] == search["model"]}
            self.assertLessEqual({search["question"], *search["nearest_first"]}, names)

    def test_a_long_text_is_a_piece_repeated(self):
        self.assertEqual("a b b ", export_embedding.case_text({"text": "a ", "piece": "b ", "times": 2}))


if __name__ == "__main__":
    unittest.main()
