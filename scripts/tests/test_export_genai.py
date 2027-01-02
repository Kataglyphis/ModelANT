# Copyright (c) 2026 Kataglyphis
# SPDX-License-Identifier: Apache-2.0
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_genai

MODELS = Path(__file__).resolve().parents[2] / "models"
SPEC = json.loads((MODELS / "smollm2_135m_instruct" / "model.json").read_text())
WEB = json.loads((MODELS / "smollm2_135m_instruct_web" / "model.json").read_text())
CASE = {"name": "c", "must_contain": "Paris", "expected_ids": [1, 2]}
TOOL_CASE = {"name": "t", "call_format": "hermes", "expected_call": {"name": "get_weather", "arguments": {"city": "Paris"}}, "expected_ids": [1, 2]}
CALL = '<think>\nweather\n</think>\n\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'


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

    def test_a_tool_case_holds_only_with_exactly_the_expected_call_and_the_recorded_ids(self):
        self.assertEqual([], export_genai.tool_case_problems(TOOL_CASE, [1, 2], CALL))
        self.assertEqual(["t: produced [1, 3], the contract records [1, 2]"], export_genai.tool_case_problems(TOOL_CASE, [1, 3], CALL))
        for text in ("It is sunny in Paris.", CALL.replace('"Paris"', '"Lyon"'), CALL.replace("get_weather", "set_thermostat"),
                     CALL + CALL, CALL.replace('{"city"', '{city')):
            (problem,) = export_genai.tool_case_problems(TOOL_CASE, [1, 2], text)
            self.assertIn("the contract expects one", problem)

    def test_an_unrecorded_tool_case_fails_and_prints_what_to_record(self):
        self.assertEqual(["t: no expected_ids recorded; this export produced [7, 8]"],
                         export_genai.tool_case_problems({**TOOL_CASE, "expected_ids": None}, [7, 8], CALL))

    def test_tool_calls_parses_each_block_and_marks_one_that_is_no_object(self):
        self.assertEqual([{"name": "get_weather", "arguments": {"city": "Paris"}}, None, None],
                         export_genai.tool_calls(CALL + "<tool_call>[1]</tool_call><tool_call>{</tool_call>", "hermes"))

    def test_the_coder_format_reads_a_function_tag_with_its_parameters(self):
        call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
        two = call.replace("</function>", "<parameter=note>\na\nb\n</parameter>\n</function>")
        self.assertEqual([{"name": "get_weather", "arguments": {"city": "Paris"}}], export_genai.tool_calls(call, "coder"))
        self.assertEqual([{"name": "get_weather", "arguments": {"city": "Paris", "note": "a\nb"}}], export_genai.tool_calls(two, "coder"))
        for broken in (CALL, call.replace("</function>", ""), call.replace("</parameter>", "")):
            self.assertEqual([None], export_genai.tool_calls(broken, "coder"))
        self.assertEqual([None], export_genai.tool_calls(call, "hermes"), "each format reads only its own blocks")

    def test_the_tool_cases_run_with_their_tools_beside_the_text_cases(self):
        text_case = {"model": "m-cpu", "messages": ["m"], "max_new_tokens": 4, **CASE}
        tool_case = {"model": "m-cpu", "messages": ["t"], "tools": ["get_weather"], "max_new_tokens": 9, **TOOL_CASE}
        answers = {None: ([1, 2], "Paris"), ("get_weather",): ([1, 2], CALL)}
        calls = []

        def decode(model_dir, messages, max_new_tokens, tools=None):
            calls.append((messages, max_new_tokens, tools))
            return answers[tuple(tools) if tools else None]

        with mock.patch.object(export_genai, "decode", side_effect=decode):
            self.assertEqual([], export_genai.contract_problems(self.model, {"cases": [text_case]}, {"cases": [tool_case, {"model": "other"}]}))
        self.assertEqual([(["m"], 4, None), (["t"], 9, ["get_weather"])], calls)
        answers[("get_weather",)] = ([1, 2], "It is sunny.")
        with mock.patch.object(export_genai, "decode", side_effect=decode):
            (problem,) = export_genai.contract_problems(self.model, {"cases": [text_case]}, {"cases": [tool_case]})
        self.assertIn("the contract expects one", problem)

    def test_the_export_runs_in_a_process_of_its_own(self):
        self.assertNotEqual(os.getpid(), export_genai.in_own_process(os.getpid))

    def test_decode_runs_on_the_cpu_and_hands_the_tools_to_the_template(self):
        seen = {}

        class Config:
            def __init__(self, path):
                seen["config"] = path

            def clear_providers(self):
                seen["cleared"] = True

        class Tokenizer:
            def __init__(self, model):
                pass

            def apply_chat_template(self, messages, add_generation_prompt, **template):
                seen["template"] = template
                return "prompt"

            def encode(self, prompt):
                return [5]

            def decode(self, ids):
                return "text"

        class Generator:
            def __init__(self, model, params):
                self.left = 2

            def append_tokens(self, ids):
                pass

            def is_done(self):
                return self.left == 0

            def generate_next_token(self):
                self.left -= 1

            def get_next_tokens(self):
                return [7]

        og = SimpleNamespace(Config=Config, Model=lambda config: seen.setdefault("model", config), Tokenizer=Tokenizer,
                             GeneratorParams=lambda model: SimpleNamespace(set_search_options=lambda **o: seen.setdefault("search", o)),
                             Generator=Generator)
        with mock.patch.object(export_genai.importlib, "import_module", return_value=og):
            self.assertEqual(([7, 7], "text"), export_genai.decode(self.model, [], 2, [{"type": "function"}]))
        self.assertTrue(seen["cleared"], "a GPU export's contract runs on the CPU")
        self.assertEqual({"tools": '[{"type": "function"}]'}, seen["template"])
        self.assertEqual({"max_length": 3, "do_sample": False}, seen["search"])
        with mock.patch.object(export_genai.importlib, "import_module", return_value=og):
            export_genai.decode(self.model, [], 2)
        self.assertEqual({}, seen["template"], "a text case sends no tools")

    def test_every_tool_case_names_a_released_model_and_an_openai_function_tool(self):
        contract = json.loads(export_genai.TOOL_CONTRACT.read_text())
        directories = {json.loads(p.read_text())["genai"]["directory"] for p in MODELS.glob("*/model.json")
                       if json.loads(p.read_text()).get("kind") == "text-generation"}
        self.assertTrue(contract["cases"])
        for case in contract["cases"]:
            self.assertIn(case["model"], directories)
            self.assertIn(case["call_format"], export_genai.CALL_FORMATS)
            self.assertTrue(all(t["type"] == "function" and t["function"]["parameters"]["type"] == "object" for t in case["tools"]))
            self.assertIn(case["expected_call"]["name"], {t["function"]["name"] for t in case["tools"]})

    def test_every_released_model_directory_has_a_case(self):
        contract = json.loads(export_genai.CONTRACT.read_text())
        named = {c["model"] for c in contract["cases"]}
        for path in MODELS.glob("*/model.json"):
            spec = json.loads(path.read_text())
            if spec.get("kind") == "text-generation":
                self.assertIn(spec["genai"]["directory"], named, spec["name"])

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

    def test_a_directml_export_keeps_no_operator_that_directml_lacks(self):
        def problems(provider, *ops):
            graph = SimpleNamespace(node=[SimpleNamespace(op_type=op) for op in ops])
            onnx = SimpleNamespace(load=lambda path, load_external_data: SimpleNamespace(graph=graph))
            with mock.patch.dict(sys.modules, {"onnx": onnx}):
                return export_genai.provider_problems(Path("m-dml"), provider)

        self.assertEqual(problems("dml", "Gather", "MatMulNBits"), [])
        self.assertEqual(len(problems("dml", "GatherBlockQuantized", "MatMulNBits", "GatherBlockQuantized")), 1)
        self.assertEqual(problems("cpu", "GatherBlockQuantized"), [])

    def test_the_builder_gets_the_specs_extra_options(self):
        seen = []
        builder = SimpleNamespace(parse_extra_options=lambda *a: seen.append(a[-1]) or {}, create_model=lambda *a, **k: None)
        with mock.patch.dict(sys.modules, {"onnxruntime_genai.models.builder": builder}), tempfile.TemporaryDirectory() as tmp:
            base = {"precision": "int4", "execution_provider": "dml"}
            for genai in (base, base | {"extra_options": ["shared_embeddings=false"]}):
                export_genai.build(Path(tmp), Path(tmp) / "out", genai, Path(tmp))
        self.assertEqual(seen, [[], ["shared_embeddings=false"]])

    def test_every_directml_model_keeps_its_embedding_out_of_int4(self):
        for path in sorted((export_genai.ROOT / "models").glob("*/model.json")):
            genai = json.loads(path.read_text()).get("genai", {})
            if genai.get("execution_provider") == "dml":
                self.assertIn("shared_embeddings=false", genai.get("extra_options", []), path)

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

    def test_only_a_model_that_holds_its_contract_becomes_an_archive_with_its_licence(self):
        home = MODELS / "pp_ocrv6"
        argv = ["export", "--model-json", str(home / "model.json"), "--work", "w", "--out", str(self.work)]
        with mock.patch.object(sys, "argv", argv):
            args, spec = export_genai.arguments("usage")
        archive = self.work / spec["file"]
        with mock.patch.object(sys, "stderr", io.StringIO()) as said:
            self.assertEqual(1, export_genai.finish(args, spec, self.model, ["c: a wrong line", "d: no line"]))
        self.assertEqual("CONTRACT FAIL: c: a wrong line\nCONTRACT FAIL: d: no line\n", said.getvalue())
        self.assertFalse(archive.exists())
        self.assertEqual(0, export_genai.finish(args, spec, self.model, []))
        with tarfile.open(archive) as packed:
            for name in ("LICENSE", "NOTICE"):
                self.assertEqual((home / name).read_bytes(), packed.extractfile(f"m-cpu/{name}").read())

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

    def test_the_flatpak_runtime_is_the_pinned_hubs(self):
        self.assertEqual("26.08", export_genai.flatpak_runtime("A=1\nFLATPAK_RUNTIME_VERSION=26.08\nB=2\n"))
        self.assertRegex(export_genai.flatpak_runtime(export_genai.HUB_VERSIONS.read_text()), r"^\d\d\.\d\d$")
        with self.assertRaisesRegex(ValueError, "FLATPAK_RUNTIME_VERSION"):
            export_genai.flatpak_runtime("A=1\n")

    @unittest.skipUnless(shutil.which("flatpak") and shutil.which("ostree"), "flatpak is not installed")
    def test_the_flatpak_is_one_extension_bundle_per_arch(self):
        notice = self.work / "NOTICE"
        notice.write_text("notice text")
        spec = {**SPEC, "package": {"name": "kataglyphis-model-m", "install_dir": "/usr/share/kataglyphis/models/m-cpu"}}
        bundles = export_genai.flatpak(spec, self.model, [notice], self.work / "fp", self.work, "26.08")
        names = [f"kataglyphis-model-m-{SPEC['release']}-{arch}.flatpak" for arch in ("x86_64", "aarch64")]
        self.assertEqual(names, [b.name for b in bundles])
        self.assertTrue(all(b.stat().st_size > 0 for b in bundles))
        for arch in ("x86_64", "aarch64"):
            ref = f"runtime/org.kataglyphis.Model.m-cpu/{arch}/stable"
            repo = f"--repo={self.work / 'fp' / 'repo'}"
            listing = subprocess.run(["ostree", repo, "ls", "-R", ref], capture_output=True, text=True, check=True).stdout
            self.assertIn("/files/sub/model.onnx", listing)
            self.assertIn("/files/copyright", listing)
            metadata = subprocess.run(["ostree", repo, "cat", ref, "/metadata"], capture_output=True, text=True, check=True)
            self.assertIn("name=org.kataglyphis.Model.m-cpu", metadata.stdout)


if __name__ == "__main__":
    unittest.main()
