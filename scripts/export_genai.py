# Copyright (c) 2026 Kataglyphis
# SPDX-License-Identifier: Apache-2.0
"""Build a text-generation model for ONNX Runtime GenAI from its pinned upstream, check it, and pack it."""
import argparse
import concurrent.futures
import contextlib
import copy
import importlib
import json
import lzma
import multiprocessing
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "contracts" / "text-generation-v1.json"
TOOL_CONTRACT = ROOT / "contracts" / "tool-calling-v1.json"
HUB_SCRIPTS = ROOT / "third_party" / "ANTfrastructure" / "linux" / "scripts"
FETCHER = HUB_SCRIPTS / "lib" / "fetch-data-lock.py"
HUB_VERSIONS = HUB_SCRIPTS / "01-core" / "versions.env"
MAINTAINER = "Kataglyphis <dev@kataglyphis.local>"
# A Flatpak ref carries an arch and the model has none, so the same files go into one bundle per arch.
FLATPAK_ARCHES = ("x86_64", "aarch64")
# DirectML has no kernel for these, and GenAI refuses a DirectML model with one compute node on the CPU.
NO_DIRECTML_KERNEL = {"GatherBlockQuantized"}


def upstream_lock(spec: dict) -> str:
    """The hub fetcher's lock for every pinned upstream file, so the download is checked like any other."""
    up = spec["upstream"]
    # A lock takes plain file names, so a file in a folder of the repository gives its path beside its name.
    files = sorted((f["file"], f["sha256"], f.get("path", f["file"])) for f in [up["checkpoint"], *up["files"]])
    base = f"{up['repository']}/resolve/{up['commit']}"
    return "".join(f"{digest}  {name}  {base}/{path}\n" for name, digest, path in files)


def fetch_upstream(spec: dict, work: pathlib.Path) -> pathlib.Path:
    """The upstream files in a fresh directory, each verified by SHA-256."""
    src = work / f"upstream-{spec['name']}"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    lock = work / f"{spec['name']}.upstream.lock"
    lock.write_text(upstream_lock(spec))
    subprocess.run([sys.executable, "-I", str(FETCHER), "--lock", str(lock), "--dest", str(src),
                    "--cache", str(work / "cache")], check=True)
    return src


def build(src: pathlib.Path, out: pathlib.Path, genai: dict, cache: pathlib.Path) -> None:
    """Run the GenAI model builder of the image's chain wheel through its Python API."""
    shutil.rmtree(out, ignore_errors=True)
    # Its CLI cannot start on Python 3.15: argparse rejects the stray % in --extra_options' help (v0.17.0).
    builder = importlib.import_module("onnxruntime_genai.models.builder")
    args = (None, str(src), str(out), genai["precision"], genai["execution_provider"], str(cache))
    builder.create_model(*args, **builder.parse_extra_options(*args, genai.get("extra_options", [])))


def quantize(model_dir: pathlib.Path, options: dict) -> None:
    """MatMul and Gather weights to int8 with dynamically quantized activations: MatMulInteger, which ORT Web's wasm runs with SIMD kernels."""
    q = importlib.import_module("onnxruntime.quantization")
    # The quantizer names the external data after its output file, so it writes into a sibling directory under the final names.
    staged = model_dir.parent / f"{model_dir.name}.int8"
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir()
    q.quantize_dynamic(model_dir / "model.onnx", staged / "model.onnx", op_types_to_quantize=options["op_types"],
                       weight_type=getattr(q.QuantType, options["weight_type"]), per_channel=options["per_channel"],
                       use_external_data_format=True)
    for name in ("model.onnx", "model.onnx.data"):
        (model_dir / name).unlink(missing_ok=True)
        (staged / name).rename(model_dir / name)
    shutil.rmtree(staged)


def _consumers(graph) -> dict[str, list]:
    """Every node that reads each value, by the value's name."""
    consumers: dict[str, list] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    return consumers


def _tied_table(node, inits: dict, consumers: dict) -> tuple[list[str], list]:
    """The int8 siblings and Gathers of a Transpose over a tied table; both empty for any other node."""
    weight = node.input[0] if node.op_type == "Transpose" and node.input else ""
    siblings = [f"{weight}_quantized", f"{weight}_scale", f"{weight}_zero_point"]
    # Only a tied table qualifies: an fp32 weight that the quantizer already holds as int8 for its MatMul.
    if weight not in inits or not all(name in inits for name in siblings):
        return [], []
    gathers = consumers.get(node.output[0], [])
    if not gathers or any(g.op_type != "Gather" or g.input[0] != node.output[0] for g in gathers):
        return [], []
    return siblings, gathers


def _gather_int8(node, siblings: list[str], gathers: list, make_node) -> dict:
    """Point the Transpose at the int8 table; the DequantizeLinear that follows each Gather, by the Gather's name."""
    node.input[0] = siblings[0]
    after = {}
    for gather in gathers:
        rows = gather.output[0]
        gather.output[0] = f"{rows}_quantized"
        # Dequantized with the MatMul's own scale and zero point, so the table and lm_head stay one set of numbers.
        after[gather.name] = make_node("DequantizeLinear", [gather.output[0], siblings[1], siblings[2]], [rows],
                                      name=f"{gather.name}_dequantize")
    return after


def _insert_after_gathers(graph, after: dict) -> None:
    """Each new node right behind the Gather it dequantizes."""
    ordered = []
    for node in graph.node:
        ordered.append(node)
        if node.op_type == "Gather" and node.name in after:
            ordered.append(after[node.name])
    # Copies, since clearing a protobuf's repeated field can release the elements it held.
    ordered = [copy.deepcopy(node) for node in ordered]
    del graph.node[:]
    graph.node.extend(ordered)


def _drop_float_tables(graph, inits: dict, tied: list[str], retyped: set) -> None:
    """The stale float shape records and every fp32 table no node reads any more."""
    # The export's shape records name the transposed table float, which it no longer is; ORT refuses such a graph.
    for record in [v for v in graph.value_info if v.name in retyped]:
        graph.value_info.remove(record)
    for weight in tied:
        if not any(weight in n.input for n in graph.node):
            graph.initializer.remove(inits[weight])


def tie_embedding(graph, make_node) -> list[str]:
    """Gather the embedding from the int8 copy of its tied weight, then dequantize; the fp32 table goes. The tables it re-pointed."""
    inits = {t.name: t for t in graph.initializer}
    consumers = _consumers(graph)
    tied, after, retyped = [], {}, set()
    for node in graph.node:
        siblings, gathers = _tied_table(node, inits, consumers)
        if not gathers:
            continue
        tied.append(node.input[0])
        retyped.add(node.output[0])
        after.update(_gather_int8(node, siblings, gathers, make_node))
    _insert_after_gathers(graph, after)
    _drop_float_tables(graph, inits, tied, retyped)
    return tied


def tie_quantized_embedding(model_dir: pathlib.Path) -> list[str]:
    """tie_embedding on model.onnx, saved again with its weights in model.onnx.data."""
    onnx = importlib.import_module("onnx")
    model = onnx.load(str(model_dir / "model.onnx"), load_external_data=True)
    tied = tie_embedding(model.graph, onnx.helper.make_node)
    if not tied:
        raise SystemExit(f"{model_dir}: no tied embedding to quantize")
    # The saver appends to an existing data file, so the new graph and its data go to a fresh directory first.
    staged = model_dir.parent / f"{model_dir.name}.tied"
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir()
    onnx.save_model(model, str(staged / "model.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="model.onnx.data")
    for name in ("model.onnx", "model.onnx.data"):
        (staged / name).replace(model_dir / name)
    shutil.rmtree(staged)
    return tied


def export(src: pathlib.Path, model_dir: pathlib.Path, genai: dict, cache: pathlib.Path) -> None:
    """The builder's export, then the int8 step where the spec asks for it."""
    build(src, model_dir, genai, cache)
    if "quantize" in genai:
        quantize(model_dir, genai["quantize"])
        if genai["quantize"].get("tied_embedding"):
            print(f"tied embedding now int8: {tie_quantized_embedding(model_dir)}")


def provider_problems(model_dir: pathlib.Path, provider: str) -> list[str]:
    """Why a DirectML directory would not load on a card; the contract's CPU decode cannot see it."""
    if provider != "dml":
        return []
    onnx = importlib.import_module("onnx")
    graph = onnx.load(str(model_dir / "model.onnx"), load_external_data=False).graph
    found = sorted({node.op_type for node in graph.node} & NO_DIRECTML_KERNEL)
    return [f"{model_dir.name}: DirectML runs no {op}, so GenAI would refuse the model" for op in found]


def decode(model_dir: pathlib.Path, messages: list, max_new_tokens: int, tools: list | None = None) -> tuple[list[int], str]:
    """Greedy-decode one chat through the model's own template on the CPU; the new token ids and their text."""
    og = importlib.import_module("onnxruntime_genai")
    config = og.Config(str(model_dir))
    # The contract runs on the CPU, also for a directory exported for a GPU provider.
    config.clear_providers()
    model = og.Model(config)
    tok = og.Tokenizer(model)
    template = {"tools": json.dumps(tools)} if tools else {}
    prompt = tok.apply_chat_template(json.dumps(messages), add_generation_prompt=True, **template)
    ids = [int(t) for t in tok.encode(prompt)]
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(ids) + max_new_tokens, do_sample=False)
    gen = og.Generator(model, params)
    gen.append_tokens(ids)
    new = []
    while not gen.is_done():
        gen.generate_next_token()
        new.append(int(gen.get_next_tokens()[0]))
    return new, tok.decode(new)


def ids_problems(case: dict, ids: list[int]) -> list[str]:
    """Why the new tokens break a case: none recorded, or others than those recorded."""
    problems = []
    if case["expected_ids"] is None:
        problems.append(f"{case['name']}: no expected_ids recorded; this export produced {json.dumps(ids)}")
    elif case["expected_ids"] != ids:
        problems.append(f"{case['name']}: produced {ids}, the contract records {case['expected_ids']}")
    return problems


def case_problems(case: dict, ids: list[int], text: str) -> list[str]:
    """Why one decoded case breaks the contract; empty when it holds."""
    problems = []
    if case["must_contain"] not in text:
        problems.append(f"{case['name']}: {text!r} does not contain {case['must_contain']!r}")
    return problems + ids_problems(case, ids)


def _hermes_call(block: str) -> dict | None:
    """The call of a {name, arguments} block; None for anything but a JSON object."""
    try:
        call = json.loads(block)
    except json.JSONDecodeError:
        return None
    return call if isinstance(call, dict) else None


def _coder_call(block: str) -> dict | None:
    """The call of a <function=name> block with one <parameter=key> per argument, each value as text; None for anything else."""
    call = re.fullmatch(r"\s*<function=([^>]+)>\n((?:<parameter=[^>]+>\n.*?\n</parameter>\n)*)</function>\s*", block, flags=re.DOTALL)
    if call is None:
        return None
    return {"name": call[1], "arguments": dict(re.findall(r"<parameter=([^>]+)>\n(.*?)\n</parameter>\n", call[2], flags=re.DOTALL))}


CALL_FORMATS = {"hermes": _hermes_call, "coder": _coder_call}


def tool_calls(text: str, call_format: str) -> list:
    """Every <tool_call> block of an answer, read in the model's call format; a block that holds no call is None."""
    return [CALL_FORMATS[call_format](block) for block in re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL)]


def tool_case_problems(case: dict, ids: list[int], text: str) -> list[str]:
    """Why one decoded tool-calling case breaks its contract: exactly the expected call, parsed, and the recorded ids."""
    calls = tool_calls(text, case["call_format"])
    want = case["expected_call"]
    problems = []
    if calls != [{"name": want["name"], "arguments": want["arguments"]}]:
        problems.append(f"{case['name']}: {text!r} holds the calls {calls}, the contract expects one {want}")
    return problems + ids_problems(case, ids)


def contract_problems(model_dir: pathlib.Path, contract: dict, tool_contract: dict | None = None) -> list[str]:
    """Run every text and tool-calling case that names this model directory; a model with no text case fails."""
    cases = [c for c in contract["cases"] if c["model"] == model_dir.name]
    if not cases:
        return [f"{model_dir.name}: no case in {CONTRACT.name}"]
    problems = []
    for case in cases:
        ids, text = decode(model_dir, case["messages"], case["max_new_tokens"])
        print(f"{case['name']}: {text!r} {json.dumps(ids)}")
        problems += case_problems(case, ids, text)
    for case in [c for c in (tool_contract or {"cases": []})["cases"] if c["model"] == model_dir.name]:
        ids, text = decode(model_dir, case["messages"], case["max_new_tokens"], case["tools"])
        print(f"{case['name']}: {text!r} {json.dumps(ids)}")
        problems += tool_case_problems(case, ids, text)
    return problems


def _normalised(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o755 if info.isdir() else 0o644
    return info


def pack(directory: pathlib.Path, archive: pathlib.Path) -> None:
    """A byte-reproducible tar.xz whose one top directory is `directory`'s name."""
    with lzma.open(archive, "wb", preset=9) as xz, tarfile.open(fileobj=xz, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for path in sorted([directory, *directory.rglob("*")]):
            info = _normalised(tar.gettarinfo(str(path), arcname=str(path.relative_to(directory.parent))))
            with path.open("rb") if path.is_file() else contextlib.nullcontext() as data:
                tar.addfile(info, data)


def deb(spec: dict, model_dir: pathlib.Path, notices: list[pathlib.Path], stage: pathlib.Path,
        out: pathlib.Path) -> pathlib.Path:
    """The architecture-independent model package; its copyright file carries every notice."""
    pkg = spec["package"]
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(model_dir, stage / pkg["install_dir"].lstrip("/"))
    doc = stage / "usr" / "share" / "doc" / pkg["name"]
    doc.mkdir(parents=True)
    (doc / "copyright").write_text("\n".join(p.read_text() for p in notices))
    size_kib = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()) // 1024 + 1
    control = stage / "DEBIAN"
    control.mkdir()
    (control / "control").write_text(
        f"Package: {pkg['name']}\nVersion: {spec['release']}\nSection: misc\nPriority: optional\n"
        f"Architecture: all\nMaintainer: {MAINTAINER}\nInstalled-Size: {size_kib}\n"
        f"Homepage: https://github.com/Kataglyphis/ModelANT\nDescription: {spec['summary']}\n")
    for path in [stage, *stage.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)
        os.utime(path, (0, 0))
    target = out / f"{pkg['name']}_{spec['release']}_all.deb"
    env = {**os.environ, "SOURCE_DATE_EPOCH": "0"}
    subprocess.run(["dpkg-deb", "--root-owner-group", "-Zxz", "--build", str(stage), str(target)], check=True, env=env)
    return target


def flatpak_runtime(versions: str) -> str:
    """The family's org.freedesktop.Platform version, from the pinned hub's versions.env."""
    match = re.search(r"^FLATPAK_RUNTIME_VERSION=(\S+)$", versions, re.MULTILINE)
    if match is None:
        raise ValueError("the pinned hub's versions.env names no FLATPAK_RUNTIME_VERSION")
    return match.group(1)


def flatpak(spec: dict, model_dir: pathlib.Path, notices: list[pathlib.Path], stage: pathlib.Path,
            out: pathlib.Path, runtime: str) -> list[pathlib.Path]:
    """The model as an extension of org.kataglyphis.Model, which an app mounts; see docs/models.md."""
    pkg = spec["package"]
    ident = f"org.kataglyphis.Model.{pathlib.PurePosixPath(pkg['install_dir']).name}"
    shutil.rmtree(stage, ignore_errors=True)
    targets = []
    for arch in FLATPAK_ARCHES:
        tree, repo = stage / arch, stage / "repo"
        shutil.copytree(model_dir, tree / "files")
        (tree / "files" / "copyright").write_text("\n".join(p.read_text() for p in notices))
        (tree / "metadata").write_text(
            f"[Runtime]\nname={ident}\n\n[ExtensionOf]\nref=runtime/org.freedesktop.Platform/{arch}/{runtime}\n")
        subprocess.run(["flatpak", "build-export", "--runtime", "--files=files", f"--arch={arch}", repo, tree, "stable"],
                       check=True)
        target = out / f"{pkg['name']}-{spec['release']}-{arch}.flatpak"
        subprocess.run(["flatpak", "build-bundle", "--runtime", f"--arch={arch}", repo, target, ident, "stable"], check=True)
        targets.append(target)
    return targets


def export_problems(src: pathlib.Path, model_dir: pathlib.Path, genai: dict, cache: pathlib.Path) -> list[str]:
    """Export the model and hold it to its contract; what does not hold."""
    export(src, model_dir, genai, cache)
    problems = provider_problems(model_dir, genai["execution_provider"])
    return problems + contract_problems(model_dir, json.loads(CONTRACT.read_text()), json.loads(TOOL_CONTRACT.read_text()))


def in_own_process(work, *args):
    """What `work(*args)` returns, from a process whose memory is free again afterwards."""
    with concurrent.futures.ProcessPoolExecutor(1, multiprocessing.get_context("spawn")) as pool:
        return pool.submit(work, *args).result()


def arguments(usage: str) -> tuple[argparse.Namespace, dict]:
    """The command line that every export script takes, and the spec its model.json holds."""
    parser = argparse.ArgumentParser(description=usage)
    parser.add_argument("--model-json", required=True, type=pathlib.Path)
    parser.add_argument("--work", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()
    return args, json.loads(args.model_json.read_text(encoding="utf-8"))


def failed(problems: list[str]) -> bool:
    """Whether the contract does not hold; every problem is named on stderr."""
    for problem in problems:
        print(f"CONTRACT FAIL: {problem}", file=sys.stderr)
    return bool(problems)


def finish(args: argparse.Namespace, spec: dict, model_dir: pathlib.Path, problems: list[str]) -> int:
    """Pack a model that ships as its archive alone; 1 and no archive when its contract does not hold."""
    if failed(problems):
        return 1
    # An app downloads this archive alone, so the texts its licence asks for lie inside it.
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(args.model_json.parent / name, model_dir / name)
    pack(model_dir, args.out / spec["file"])
    return 0


def main() -> int:
    """Fetch, build, check and pack one model; 1 when its contract does not hold."""
    args, spec = arguments(__doc__)
    model_root = args.model_json.parent
    src = fetch_upstream(spec, args.work)
    model_dir = args.work / spec["genai"]["directory"]
    # The exporter keeps the weights in memory, and a runner with 16 GB then had no room for the packages of a 2B model.
    problems = in_own_process(export_problems, src, model_dir, spec["genai"], args.work / "builder-cache")
    if failed(problems):
        return 1
    pack(model_dir, args.out / spec["file"])
    notices = [model_root / "LICENSE", model_root / "NOTICE"]
    deb(spec, model_dir, notices, args.work / "deb", args.out)
    flatpak(spec, model_dir, notices, args.work / "flatpak", args.out, flatpak_runtime(HUB_VERSIONS.read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
