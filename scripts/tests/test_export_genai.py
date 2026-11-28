# Copyright (c) 2026 Kataglyphis
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_genai

MODELS = Path(__file__).resolve().parents[2] / "models"
SPEC = json.loads((MODELS / "smollm2_135m_instruct" / "model.json").read_text())
WEB = json.loads((MODELS / "smollm2_135m_instruct_web" / "model.json").read_text())
CASE = {"name": "c", "must_contain": "Paris", "expected_ids": [1, 2]}


class ExportGenaiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.model = self.work / "m-cpu"
        (self.model / "sub").mkdir(parents=True)
        (self.model / "genai_config.json").write_text("{}")
        (self.model / "sub" / "model.onnx").write_bytes(b"onnx")

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_upstream_lock_pins_every_file_at_the_revision(self):
        lines = export_genai.upstream_lock(SPEC).splitlines()
        up = SPEC["upstream"]
        self.assertEqual(1 + len(up["files"]), len(lines))
        base = f"{up['repository']}/resolve/{up['commit']}"
        self.assertIn(f"{up['checkpoint']['sha256']}  model.safetensors  {base}/model.safetensors", lines)
        for f in up["files"]:
            self.assertIn(f"{f['sha256']}  {f['file']}  {base}/{f['file']}", lines)

    def test_a_case_holds_only_with_the_text_and_the_recorded_ids(self):
        self.assertEqual([], export_genai.case_problems(CASE, [1, 2], "It is Paris."))
        self.assertEqual(["c: 'Lyon' does not contain 'Paris'"], export_genai.case_problems(CASE, [1, 2], "Lyon"))
        self.assertEqual(["c: produced [1, 3], the contract records [1, 2]"],
                         export_genai.case_problems(CASE, [1, 3], "Paris"))

    def test_an_unrecorded_case_fails_and_prints_what_to_record(self):
        self.assertEqual(["c: no expected_ids recorded; this export produced [7, 8]"],
                         export_genai.case_problems({**CASE, "expected_ids": None}, [7, 8], "Paris"))

    def test_a_model_without_a_case_fails(self):
        self.assertEqual(["m-cpu: no case in text-generation-v1.json"],
                         export_genai.contract_problems(self.model, {"cases": [{"model": "other"}]}))

    def test_every_released_model_directory_has_a_case(self):
        contract = json.loads(export_genai.CONTRACT.read_text())
        named = {c["model"] for c in contract["cases"]}
        self.assertIn(SPEC["genai"]["directory"], named)
        self.assertIn(WEB["genai"]["directory"], named)

    def test_the_web_variant_quantizes_matmul_to_int8_without_matmulnbits(self):
        # ORT Web's wasm has no 4-bit kernel, so the browser's model must come from fp32 weights, not the builder's int4 or int8.
        self.assertEqual("fp32", WEB["genai"]["precision"])
        self.assertEqual({"op_types": ["MatMul", "Gather"], "weight_type": "QInt8", "per_channel": False, "tied_embedding": True},
                         WEB["genai"]["quantize"])
        self.assertEqual(SPEC["upstream"], WEB["upstream"])

    def test_only_a_spec_with_quantize_gets_the_int8_step(self):
        for spec, steps in ((WEB, ["build", "quantize", "tie"]), (SPEC, ["build"])):
            with mock.patch.object(export_genai, "build") as build, mock.patch.object(export_genai, "quantize") as quantize, \
                    mock.patch.object(export_genai, "tie_quantized_embedding", return_value=["W"]) as tie:
                export_genai.export(self.work, self.model, spec["genai"], self.work / "cache")
            done = [name for name, step in (("build", build), ("quantize", quantize), ("tie", tie)) if step.called]
            self.assertEqual(steps, done, spec["name"])

    def graph(self, *nodes, inits=("W", "W_quantized", "W_scale", "W_zero_point")):
        """A stand-in for onnx's GraphProto: nodes with op_type, name, input and output, and named initializers."""
        node = lambda op, name, inputs, outputs: SimpleNamespace(op_type=op, name=name, input=list(inputs), output=list(outputs))
        return SimpleNamespace(node=[node(*n) for n in nodes], initializer=[SimpleNamespace(name=i) for i in inits],
                               value_info=[SimpleNamespace(name=v) for v in ("T", "E")])

    @staticmethod
    def make_node(op, inputs, outputs, name):
        """onnx.helper.make_node's shape, enough for the surgery."""
        return SimpleNamespace(op_type=op, name=name, input=list(inputs), output=list(outputs))

    def test_the_tied_embedding_gathers_int8_rows_and_dequantizes_them(self):
        g = self.graph(("Transpose", "t", ["W"], ["T"]), ("Gather", "g", ["T", "ids"], ["E"]), ("Mul", "m", ["E", "x"], ["Y"]),
                       ("MatMulInteger", "lm", ["a", "W_quantized", "z", "W_zero_point"], ["L"]))
        self.assertEqual(["W"], export_genai.tie_embedding(g, self.make_node))
        self.assertEqual([("Transpose", ["W_quantized"], ["T"]), ("Gather", ["T", "ids"], ["E_quantized"]),
                          ("DequantizeLinear", ["E_quantized", "W_scale", "W_zero_point"], ["E"]), ("Mul", ["E", "x"], ["Y"]),
                          ("MatMulInteger", ["a", "W_quantized", "z", "W_zero_point"], ["L"])],
                         [(n.op_type, n.input, n.output) for n in g.node])
        self.assertEqual(["W_quantized", "W_scale", "W_zero_point"], [i.name for i in g.initializer], "the fp32 table is gone")
        self.assertEqual(["E"], [v.name for v in g.value_info], "the int8 table loses its float shape record")

    def test_an_untied_or_still_used_table_stays(self):
        untied = self.graph(("Transpose", "t", ["W"], ["T"]), ("Gather", "g", ["T", "ids"], ["E"]), inits=("W",))
        self.assertEqual([], export_genai.tie_embedding(untied, self.make_node))
        self.assertEqual(["W"], untied.node[0].input)
        shared = self.graph(("Transpose", "t", ["W"], ["T"]), ("Gather", "g", ["T", "ids"], ["E"]), ("MatMul", "mm", ["a", "W"], ["Y"]))
        self.assertEqual(["W"], export_genai.tie_embedding(shared, self.make_node))
        self.assertIn("W", [i.name for i in shared.initializer], "a table another node still reads stays")
        not_gathered = self.graph(("Transpose", "t", ["W"], ["T"]), ("MatMul", "mm", ["a", "T"], ["Y"]))
        self.assertEqual([], export_genai.tie_embedding(not_gathered, self.make_node))

    def test_the_web_variant_ties_its_embedding(self):
        self.assertTrue(WEB["genai"]["quantize"]["tied_embedding"])
        self.assertNotIn("tied_embedding", SPEC["genai"].get("quantize", {}))

    def test_quantize_replaces_the_graph_and_its_data_under_their_names(self):
        (self.model / "model.onnx").write_bytes(b"fp32 graph")
        (self.model / "model.onnx.data").write_bytes(b"fp32 weights")
        calls = []

        def quantize_dynamic(src, out, **options):
            calls.append((src, out.name, options))
            out.write_bytes(b"int8 graph")
            (out.parent / "model.onnx.data").write_bytes(b"int8 weights")

        stand_in = SimpleNamespace(quantize_dynamic=quantize_dynamic, QuantType=SimpleNamespace(QInt8="qint8"))
        with mock.patch.object(export_genai.importlib, "import_module", return_value=stand_in):
            export_genai.quantize(self.model, WEB["genai"]["quantize"])
        ((src, out_name, options),) = calls
        self.assertEqual((self.model / "model.onnx", "model.onnx"), (src, out_name))
        self.assertEqual({"op_types_to_quantize": ["MatMul", "Gather"], "weight_type": "qint8", "per_channel": False,
                          "use_external_data_format": True}, options)
        self.assertEqual(b"int8 graph", (self.model / "model.onnx").read_bytes())
        self.assertEqual(b"int8 weights", (self.model / "model.onnx.data").read_bytes())
        self.assertFalse((self.work / "m-cpu.int8").exists(), "the staging directory is removed")

    def test_the_archive_is_reproducible_and_has_one_top_directory(self):
        first, second = self.work / "a.tar.xz", self.work / "b.tar.xz"
        export_genai.pack(self.model, first)
        (self.model / "genai_config.json").touch()
        export_genai.pack(self.model, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        with tarfile.open(first) as tar:
            members = tar.getmembers()
        self.assertEqual(["m-cpu", "m-cpu/genai_config.json", "m-cpu/sub", "m-cpu/sub/model.onnx"],
                         [m.name for m in members])
        self.assertEqual({(0, 0, 0)}, {(m.mtime, m.uid, m.gid) for m in members})

    @unittest.skipUnless(shutil.which("dpkg-deb"), "dpkg-deb is not installed")
    def test_the_package_installs_the_model_and_its_notices(self):
        notice = self.work / "NOTICE"
        notice.write_text("notice text")
        spec = {**SPEC, "package": {"name": "kataglyphis-model-m", "install_dir": "/usr/share/kataglyphis/models/m-cpu"}}
        deb = export_genai.deb(spec, self.model, [notice], self.work / "stage", self.work)
        self.assertEqual(f"kataglyphis-model-m_{SPEC['release']}_all.deb", deb.name)
        listing = subprocess.run(["dpkg-deb", "--contents", str(deb)], capture_output=True, text=True, check=True).stdout
        self.assertIn("./usr/share/kataglyphis/models/m-cpu/sub/model.onnx", listing)
        self.assertIn("./usr/share/doc/kataglyphis-model-m/copyright", listing)
        fields = subprocess.run(["dpkg-deb", "--field", str(deb)], capture_output=True, text=True, check=True).stdout
        self.assertIn("Architecture: all", fields)
        self.assertIn(f"Version: {SPEC['release']}", fields)


if __name__ == "__main__":
    unittest.main()
