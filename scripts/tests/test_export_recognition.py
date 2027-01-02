# Copyright (c) 2026 Kataglyphis
# SPDX-License-Identifier: Apache-2.0
import base64
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_recognition

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "models" / "pp_ocrv6" / "model.json").read_text(encoding="utf-8"))
CONTRACT = json.loads(export_recognition.CONTRACT.read_text(encoding="utf-8"))
CASE = {"name": "c", "model": "m", "longest": 64, "min_found": 0.6, "page": {}, "lines": [{"box": [2, 2, 18, 10], "text": "Rechnung"}]}


class Map(list):
    """Enough of a numpy picture for the checks: cuts, the greatest of each column, a mean and a filled box."""

    def __getitem__(self, place):
        if not isinstance(place, tuple):
            return super().__getitem__(place)
        rows, columns = place
        return Map(Map(row[columns]) for row in super().__getitem__(rows))

    def __setitem__(self, place, value):
        if not isinstance(place, tuple):
            return super().__setitem__(place, value)
        for row in super().__getitem__(place[0]):
            row[place[1]] = [value] * len(row[place[1]])

    def copy(self):
        return Map(Map(row) for row in self)

    def max(self, axis=None):
        return max(max(row) for row in self) if axis is None else Map(max(column) for column in zip(*self, strict=True))

    def mean(self):
        return sum(self) / len(self)


def found(sure=0.9, elsewhere=0.1):
    """A page of 20 x 20 points with one line in the box of CASE, and a point elsewhere."""
    rows = Map(Map([0.0] * 20) for _ in range(20))
    for row in range(3, 9):
        rows[row][2:18] = [sure] * 16
    rows[15][15] = elsewhere
    return rows


class LettersTests(unittest.TestCase):
    def config(self, letters):
        return {"PostProcess": {"character_dict": letters}}

    def test_every_letter_has_a_line_of_its_own(self):
        self.assertEqual("a\nß\n\u3000\n", export_recognition.letters_of(self.config(["a", "ß", "\u3000"]), 3))

    def test_a_missing_letter_or_one_that_is_no_line_is_refused(self):
        for letters in (["a"], ["a", ""], ["a", "\n"], ["a", "b\u2028c"]):
            with self.assertRaises(SystemExit):
                export_recognition.letters_of(self.config(letters), 2)

    def test_a_letter_counts_once_for_all_its_steps(self):
        # 0 is no letter, and a letter stands twice only with a 0 between.
        self.assertEqual("Nässe ab", export_recognition.spelled([0, 1, 1, 2, 3, 0, 3, 4, 7, 5, 6, 0, 7], list("Näseab")))


class DirectoryTests(unittest.TestCase):
    def test_the_directory_holds_both_models_unchanged_and_the_letters(self):
        yaml = SimpleNamespace(safe_load=lambda text: {"PostProcess": {"character_dict": text.split()}})
        spec = {**SPEC, "recognition": {**SPEC["recognition"], "letters": 3}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"yaml": yaml}):
            speller, finder, out = (Path(tmp) / name for name in ("speller", "finder", "out"))
            speller.mkdir(), finder.mkdir()
            (speller / "inference.onnx").write_text("spells")
            (speller / "inference.yml").write_text("a ß c", encoding="utf-8")
            (finder / "inference.onnx").write_text("finds")
            export_recognition.export(speller, finder, out, spec)
            self.assertEqual({"find.onnx": b"finds", "spell.onnx": b"spells", "letters.txt": "a\nß\nc\n".encode()},
                             {path.name: path.read_bytes() for path in out.iterdir()})


class ContractTests(unittest.TestCase):
    def problems(self, page=None, text="Rechnung"):
        return export_recognition.case_problems(CASE, page or found(), lambda box: text)

    def test_a_case_holds_when_its_lines_are_found_and_spelled(self):
        self.assertEqual([], self.problems())
        self.assertIn("is found with 0.50, not 0.6", self.problems(found(sure=0.5))[0])
        self.assertEqual(["c: 'Rechnuug', not 'Rechnung'"], self.problems(text="Rechnuug"))
        self.assertEqual(["c: something is found where nothing stands"], self.problems(found(elsewhere=0.7)))
        self.assertEqual(1, len(self.problems(found(sure=float("nan")))), "a NaN finds nothing")

    def test_a_model_without_a_case_fails(self):
        self.assertEqual(["other: no case in text-recognition-v1.json"], export_recognition.contract_problems(Path("other"), CONTRACT, 48))

    def test_each_line_is_read_from_the_page_of_its_case(self):
        asked = []

        class Reader:
            def __init__(self, model_dir, line_height):
                asked.append(line_height)

            def page(self, page):
                return page["name"]

            def found(self, page, longest):
                return found()

            def line(self, page, box):
                asked.append((page, box))
                return "Rechnung"

        cases = [{**CASE, "name": name, "page": {"name": name}} for name in ("one", "two")]
        self.assertEqual([], export_recognition.contract_problems(Path("m"), {"cases": cases}, 48, Reader))
        self.assertEqual([48, ("one", [2, 2, 18, 10]), ("two", [2, 2, 18, 10])], asked)

    def test_the_recorded_page_is_whole_and_its_lines_lie_on_it(self):
        for case in CONTRACT["cases"]:
            page = case["page"]
            export_recognition.page_bits(page)
            for line in case["lines"]:
                left, top, right, bottom = line["box"]
                self.assertTrue(0 <= left < right <= page["width"] and 0 <= top < bottom <= page["height"], line)

    def test_a_page_with_too_few_points_is_refused(self):
        bits = base64.b64encode(zlib.compress(b"\xff" * 3)).decode()
        self.assertEqual(b"\xff" * 3, export_recognition.page_bits({"width": 8, "height": 3, "bits": bits}))
        with self.assertRaisesRegex(SystemExit, "3 bytes, not those of 9 x 3"):
            export_recognition.page_bits({"width": 9, "height": 3, "bits": bits})

    def test_every_reading_model_has_a_case(self):
        specs = [json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "models").glob("*/model.json")]
        directories = {spec["recognition"]["directory"] for spec in specs if spec.get("kind") == "text-recognition"}
        self.assertEqual(directories, {case["model"] for case in CONTRACT["cases"]})


if __name__ == "__main__":
    unittest.main()
