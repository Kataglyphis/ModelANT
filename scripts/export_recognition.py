# Copyright (c) 2026 Kataglyphis
# SPDX-License-Identifier: Apache-2.0
"""Pack the two pinned models that read a scanned page, after they found and spelled the page of their contract."""
import argparse
import base64
import importlib
import json
import pathlib
import shutil
import sys
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import export_genai

CONTRACT = export_genai.ROOT / "contracts" / "text-recognition-v1.json"
FINDER, SPELLER, LETTERS = "find.onnx", "spell.onnx", "letters.txt"
# What the finder takes from every colour and by what it divides the rest, in the order blue, green, red.
USUAL = ((0.485, 0.229), (0.456, 0.224), (0.406, 0.225))
# The finder halves a picture five times.
STEP = 32
NARROWEST = 320


def letters_of(config: dict, count: int) -> str:
    """The speller's letters, one a line in the order of its numbers from 1 on."""
    letters = config["PostProcess"]["character_dict"]
    if len(letters) != count or any(not letter or letter.splitlines() != [letter] for letter in letters):
        raise SystemExit(f"{len(letters)} letters, not {count}, or one that is no line")
    return "".join(f"{letter}\n" for letter in letters)


def export(speller: pathlib.Path, finder: pathlib.Path, out: pathlib.Path, spec: dict) -> None:
    """The directory an app loads: both published files unchanged, and the letters as a plain list."""
    yaml = importlib.import_module("yaml")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copyfile(finder / spec["finder"]["checkpoint"]["file"], out / FINDER)
    shutil.copyfile(speller / spec["upstream"]["checkpoint"]["file"], out / SPELLER)
    config = yaml.safe_load((speller / spec["upstream"]["files"][0]["file"]).read_text(encoding="utf-8"))
    (out / LETTERS).write_text(letters_of(config, spec["recognition"]["letters"]), encoding="utf-8", newline="\n")


def page_bits(page: dict) -> bytes:
    """The rows of the page, eight points a byte; 1 is white."""
    bits = zlib.decompress(base64.b64decode(page["bits"], validate=True))
    if len(bits) != (page["width"] + 7) // 8 * page["height"]:
        raise SystemExit(f"the page has {len(bits)} bytes, not those of {page['width']} x {page['height']} points")
    return bits


def spelled(numbers: list[int], letters: list[str]) -> str:
    """The text of a line from the best letter of each step: one that goes on over several steps counts once."""
    known = ["", *letters, " "]
    return "".join(known[number] for before, number in zip([0, *numbers], numbers) if number != before).strip()


class Reader:
    """Both models on the CPU, each given what the contract says; finding the boxes on the map is left to the consumer."""

    def __init__(self, model_dir: pathlib.Path, line_height: int):
        self.numpy, self.image = importlib.import_module("numpy"), importlib.import_module("PIL.Image")
        ort = importlib.import_module("onnxruntime")
        self.finder, self.speller = (ort.InferenceSession(str(model_dir / name), providers=["CPUExecutionProvider"])
                                     for name in (FINDER, SPELLER))
        self.letters = (model_dir / LETTERS).read_text(encoding="utf-8").split("\n")[:-1]
        self.line_height = line_height

    def page(self, page: dict):
        """The page of a case as a picture."""
        return self.image.frombytes("1", (page["width"], page["height"]), page_bits(page)).convert("L")

    def run(self, session, picture, usual):
        """One picture through one model, its grey taken for all three colours."""
        grey = self.numpy.asarray(picture, dtype=self.numpy.float32) / 255
        planes = self.numpy.stack([(grey - mean) / spread for mean, spread in usual])[None]
        return session.run(None, {session.get_inputs()[0].name: planes})[0]

    def found(self, picture, longest: int):
        """The finder's map in the size of the page: how sure it is of a letter at every point."""
        shrink = min(1.0, longest / max(picture.size))
        size = [max(1, round(side * shrink / STEP)) * STEP for side in picture.size]
        points = self.run(self.finder, picture.resize(size, self.image.Resampling.BILINEAR), USUAL)[0, 0]
        return self.numpy.asarray(self.image.fromarray(points).resize(picture.size, self.image.Resampling.BILINEAR))

    def line(self, picture, box: list[int]) -> str:
        """The text in a box of the page."""
        cut = picture.crop(box)
        width = max(1, round(cut.width * self.line_height / cut.height))
        strip = self.image.new("L", (max(width, NARROWEST), self.line_height), 255)
        strip.paste(cut.resize((width, self.line_height), self.image.Resampling.BILINEAR), (0, 0))
        steps = self.run(self.speller, strip, [(0.5, 0.5)] * 3)[0]
        if steps.shape[1] != len(self.letters) + 2:
            raise SystemExit(f"the speller knows {steps.shape[1]} letters, the list has {len(self.letters)}")
        return spelled(steps.argmax(1).tolist(), self.letters)


def case_problems(case: dict, found, line) -> list[str]:
    """Why a case does not hold. `found` is the finder's map of its page, `line` gives the text in a box."""
    problems, outside = [], found.copy()
    for wanted in case["lines"]:
        left, top, right, bottom = wanted["box"]
        # The middle half of the line, where the finder must be sure from its first letter to its last.
        quarter = (bottom - top) // 4
        sure = float(found[top + quarter:bottom - quarter, left + quarter:right - quarter].max(0).mean())
        if not sure >= case["min_found"]:
            problems.append(f"{case['name']}: {wanted['text']!r} is found with {sure:.2f}, not {case['min_found']}")
        text = line(wanted["box"])
        if text != wanted["text"]:
            problems.append(f"{case['name']}: {text!r}, not {wanted['text']!r}")
        outside[top:bottom, left:right] = 0
    if not float(outside.max()) < case["min_found"]:
        problems.append(f"{case['name']}: something is found where nothing stands")
    return problems


def contract_problems(model_dir: pathlib.Path, contract: dict, line_height: int, reader=Reader) -> list[str]:
    """Run every case of this model directory; a model without a case fails."""
    cases = [case for case in contract["cases"] if case["model"] == model_dir.name]
    if not cases:
        return [f"{model_dir.name}: no case in {CONTRACT.name}"]
    model, problems = reader(model_dir, line_height), []
    for case in cases:
        page = model.page(case["page"])
        problems += case_problems(case, model.found(page, case["longest"]), lambda box, page=page: model.line(page, box))
    return problems


def main() -> int:
    """Fetch, check and pack one model; 1 when its contract does not hold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-json", required=True, type=pathlib.Path)
    parser.add_argument("--work", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()
    spec = json.loads(args.model_json.read_text(encoding="utf-8"))
    speller = export_genai.fetch_upstream(spec, args.work)
    finder = export_genai.fetch_upstream({"name": f"{spec['name']}-finder", "upstream": spec["finder"]}, args.work)
    model_dir = args.work / spec["recognition"]["directory"]
    export(speller, finder, model_dir, spec)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    problems = contract_problems(model_dir, contract, spec["recognition"]["line_height"])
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
