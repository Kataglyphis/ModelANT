# Copyright (c) 2026 Kataglyphis
# SPDX-License-Identifier: Apache-2.0
"""Build a text-embedding model from its pinned ONNX conversion: keep the text part, check its points, and pack it."""
import argparse
import base64
import copy
import importlib
import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import export_genai

CONTRACT = export_genai.ROOT / "contracts" / "text-embedding-v1.json"
INPUTS = ["attention_mask", "input_ids"]
GRAPH = "model.onnx"
# The operator that multiplies by quantized weights; without a level ORT computes it in float, less than half as fast.
QUANTIZED = "MatMulNBits"


def bypass(graph, source: str, target: str) -> int:
    """Let every reader of `source` read `target` instead; how many inputs changed."""
    changed = 0
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == source:
                node.input[index] = target
                changed += 1
    return changed


def needed(graph, output: str) -> tuple[list[int], set[str]]:
    """The positions of the nodes that `output` depends on, and every value they read or write."""
    makers = {name: index for index, node in enumerate(graph.node) for name in node.output if name}
    kept, values, waiting = set(), set(), [output]
    while waiting:
        name = waiting.pop()
        if name in values:
            continue
        values.add(name)
        index = makers.get(name)
        if index is not None and index not in kept:
            kept.add(index)
            waiting += [value for value in graph.node[index].input if value]
            values.update(value for value in graph.node[index].output if value != name)
    return sorted(kept), values


def keep_only(graph, output: str) -> None:
    """Drop every node, input, output, weight and shape record that `output` does not need."""
    kept, values = needed(graph, output)
    # Copies, since clearing a protobuf's repeated field can release the elements it held.
    nodes = [copy.deepcopy(graph.node[index]) for index in kept]
    del graph.node[:]
    graph.node.extend(nodes)
    for records in (graph.input, graph.initializer, graph.value_info):
        for record in [r for r in records if r.name not in values]:
            records.remove(record)
    for record in [r for r in graph.output if r.name != output]:
        graph.output.remove(record)


def set_accuracy(graph, level: int, make_attribute) -> int:
    """Ask every quantized product for the arithmetic of `level`; how many there are."""
    products = [node for node in graph.node if node.op_type == QUANTIZED]
    for node in products:
        for old in [a for a in node.attribute if a.name == "accuracy_level"]:
            node.attribute.remove(old)
        node.attribute.append(make_attribute("accuracy_level", level))
    return len(products)


def text_part(graph, options: dict, make_attribute) -> None:
    """Cut the graph down to tokens in and one point out; a graph of another make is refused."""
    if not bypass(graph, options["bypass"]["from"], options["bypass"]["to"]):
        raise SystemExit(f"no node reads {options['bypass']['from']}: the conversion changed")
    keep_only(graph, options["output"])
    if not set_accuracy(graph, options["accuracy_level"], make_attribute):
        raise SystemExit(f"the graph has no {QUANTIZED}: the conversion changed")
    inputs = sorted(value.name for value in graph.input)
    if inputs != INPUTS:
        raise SystemExit(f"the text part reads {inputs}, not {INPUTS}")


def export(src: pathlib.Path, model_dir: pathlib.Path, spec: dict) -> None:
    """The model directory: the text part's graph, and every other file as it was published."""
    onnx = importlib.import_module("onnx")
    options = spec["embedding"]
    shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir(parents=True)
    # The weights stay the publisher's own file, so its published SHA-256 still proves them.
    model = onnx.load(str(src / options["graph"]), load_external_data=False)
    text_part(model.graph, options, onnx.helper.make_attribute)
    (model_dir / GRAPH).write_bytes(model.SerializeToString(deterministic=True))
    for file in [spec["upstream"]["checkpoint"], *spec["upstream"]["files"]]:
        if file["file"] != options["graph"]:
            shutil.copyfile(src / file["file"], model_dir / file["file"])


def case_text(case: dict) -> str:
    """A case's text; a long one is written as a piece and how often it stands there."""
    return case["text"] + case.get("piece", "") * case.get("times", 0)


def recorded_point(case: dict):
    """The point a case records: little-endian 32-bit floats in base64."""
    numpy = importlib.import_module("numpy")
    return numpy.frombuffer(base64.b64decode(case["point"]), dtype="<f4")


class Embedder:
    """The model directory on the CPU execution provider."""

    def __init__(self, model_dir: pathlib.Path):
        ort = importlib.import_module("onnxruntime")
        self.numpy = importlib.import_module("numpy")
        self.tokenizer = importlib.import_module("tokenizers").Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.session = ort.InferenceSession(str(model_dir / GRAPH), providers=["CPUExecutionProvider"])

    def ids(self, text: str) -> list[int]:
        """The tokens of a text, <bos> before and <eos> behind them."""
        return [int(token) for token in self.tokenizer.encode(text).ids]

    def points(self, batch: list[list[int]]):
        """One point per row; shorter rows are filled up with <pad> and masked."""
        shape = (len(batch), max(len(ids) for ids in batch))
        tokens, mask = self.numpy.zeros(shape, "int64"), self.numpy.zeros(shape, "int64")
        for row, ids in enumerate(batch):
            tokens[row, : len(ids)] = ids
            mask[row, : len(ids)] = 1
        return self.session.run(None, {"input_ids": tokens, "attention_mask": mask})[0]


def case_problems(case: dict, ids: list[int], point, way: str) -> list[str]:
    """Why a case does not hold: other tokens, a point that is not of length 1, or one too far from the recorded."""
    problems = []
    if len(ids) != case["token_count"] or case.get("ids", ids) != ids:
        problems.append(f"{case['name']}: {len(ids)} tokens, not the {case['token_count']} recorded: {ids[:40]}")
    length = float((point * point).sum()) ** 0.5
    if not abs(length - 1.0) < 1e-3:
        problems.append(f"{case['name']}, {way}: the point has the length {length}")
    cosine = float((point * recorded_point(case)).sum())
    print(f"{case['name']}, {way}: cosine {cosine:.5f}")
    # Written so that a NaN fails too.
    if not cosine >= case["min_cosine"]:
        problems.append(f"{case['name']}, {way}: cosine {cosine}, the contract asks for {case['min_cosine']}")
    return problems


def search_problems(search: dict, points: dict) -> list[str]:
    """Why a question does not find its stretches in the recorded order."""
    question = points[search["question"]]
    found = sorted(search["nearest_first"], key=lambda name: -float((question * points[name]).sum()))
    return [] if found == search["nearest_first"] else [f"{search['question']}: found {found}, not {search['nearest_first']}"]


def contract_problems(model_dir: pathlib.Path, contract: dict, embedder=Embedder) -> list[str]:
    """Run every case of this model directory alone and all in one batch; a model without a case fails."""
    cases = [case for case in contract["cases"] if case["model"] == model_dir.name]
    if not cases:
        return [f"{model_dir.name}: no case in {CONTRACT.name}"]
    model = embedder(model_dir)
    tokens = [model.ids(case_text(case)) for case in cases]
    alone = [model.points([ids])[0] for ids in tokens]
    problems = []
    for case, ids, one, other in zip(cases, tokens, alone, model.points(tokens), strict=True):
        problems += case_problems(case, ids, one, "alone") + case_problems(case, ids, other, "in a batch")
    points = {case["name"]: point for case, point in zip(cases, alone, strict=True)}
    for search in contract["searches"]:
        if search["model"] == model_dir.name:
            problems += search_problems(search, points)
    return problems


def main() -> int:
    """Fetch, cut, check and pack one model; 1 when its contract does not hold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-json", required=True, type=pathlib.Path)
    parser.add_argument("--work", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()
    spec = json.loads(args.model_json.read_text(encoding="utf-8"))
    src = export_genai.fetch_upstream(spec, args.work)
    model_dir = args.work / spec["embedding"]["directory"]
    export(src, model_dir, spec)
    problems = contract_problems(model_dir, json.loads(CONTRACT.read_text(encoding="utf-8")))
    for problem in problems:
        print(f"CONTRACT FAIL: {problem}", file=sys.stderr)
    if problems:
        return 1
    # An app downloads this archive alone, so the texts its licence asks for lie inside it.
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(args.model_json.parent / name, model_dir / name)
    export_genai.pack(model_dir, args.out / spec["file"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
