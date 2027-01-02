# Copyright (c) 2026 Kataglyphis
# SPDX-License-Identifier: Apache-2.0
"""Contract and disposable-execution tests for the model release caller."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HUB = ROOT / "third_party/ANTfrastructure"
WORKFLOW = ROOT / ".github/workflows/release.yml"
PREFLIGHT = ROOT / "scripts/release_preflight.py"
BASH = shutil.which("bash") or "bash"
SHA_PIN = re.compile(r"[0-9a-f]{40}\Z")
SPEC = {
    "name": "demo",
    "file": "demo.onnx",
    "summary": "Disposable detector",
    "license": "Apache-2.0",
    "upstream": {"checkpoint": {"file": "demo.bin", "sha256": "a" * 64}},
}


def load_conventions() -> Any:
    """Load the pinned hub YAML parser and its siblings by explicit path."""
    scripts = HUB / "linux/scripts"
    path = scripts / "verify_workflow_conventions.py"
    name = "_modelant_verify_workflow_conventions"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load workflow conventions: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


conventions = load_conventions()


def plain(node: Any) -> Any:
    """Drop the convention parser's source-line metadata."""
    if isinstance(node, dict):
        return {key: plain(value) for key, (value, _) in node.items()}
    return [plain(item) for item in node] if isinstance(node, list) else node


def identity_run() -> str:
    """Extract the executable prebuild block without running a model build."""
    text = WORKFLOW.read_text(encoding="utf-8")
    marker = "      - name: Resolve the build identity\n"
    next_marker = "      - name: Build the ONNX from the pinned upstream\n"
    block = text.split(marker, 1)[1].split(next_marker, 1)[0]
    return textwrap.dedent(block.split("        run: |\n", 1)[1])


IDENTITY_RUN = identity_run()


class WorkflowContractTest(unittest.TestCase):
    """The caller builds and uploads; only the reusable tag job publishes."""

    def setUp(self) -> None:
        self.text = WORKFLOW.read_text(encoding="utf-8")
        self.data = plain(conventions.load_yaml(WORKFLOW))
        self.build = self.data["jobs"]["build"]
        self.finalization = self.data["jobs"]["finalization"]
        self.steps = self.build["steps"]

    def step(self, action: str) -> dict[str, Any]:
        """Find one step by its action prefix."""
        matches = [step for step in self.steps if step.get("uses", "").startswith(action + "@")]
        self.assertEqual(len(matches), 1)
        return matches[0]

    def test_triggers_and_manual_input_are_exact(self) -> None:
        self.assertEqual(set(self.data["on"]), {"push", "workflow_dispatch"})
        self.assertEqual(self.data["on"]["push"], {"tags": ["*-v*"]})
        inputs = self.data["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(set(inputs), {"model"})
        self.assertIn(inputs["model"]["required"], (True, "true"))
        self.assertEqual(inputs["model"]["type"], "string")

    def test_least_privilege_and_job_split(self) -> None:
        self.assertEqual(self.data["permissions"], {})
        self.assertEqual(set(self.data["jobs"]), {"build", "finalization"})
        self.assertEqual(self.build["permissions"], {"contents": "read"})
        self.assertEqual(self.finalization["permissions"], {"contents": "write"})
        self.assertEqual(
            self.finalization["uses"],
            "Kataglyphis/ANTfrastructure/.github/workflows/release-data-item.yml@develop",
        )
        self.assertNotIn("steps", self.finalization)
        self.assertNotIn("runs-on", self.finalization)

    def test_per_item_concurrency_never_cancels(self) -> None:
        concurrency = self.data["concurrency"]
        self.assertIn(concurrency["cancel-in-progress"], (False, "false"))
        group = concurrency["group"]
        self.assertIn("github.event_name == 'workflow_dispatch' && inputs.model || github.ref_name", group)
        self.assertNotIn("concurrency", self.build)
        self.assertNotIn("concurrency", self.finalization)

    def test_identity_precedes_the_unchanged_family_image_build(self) -> None:
        self.assertEqual(self.build["outputs"], {
            "name": "${{ steps.identity.outputs.name }}",
            "revision": "${{ steps.identity.outputs.revision }}",
        })
        identity = next(step for step in self.steps if step.get("id") == "identity")
        build = self.step("Kataglyphis/ANTfrastructure/.github/actions/run-in-linux-container")
        self.assertLess(self.steps.index(identity), self.steps.index(build))
        run = IDENTITY_RUN
        self.assertIn('revision="$(git rev-parse HEAD)"', run)
        self.assertIn("third_party/ANTfrastructure/shared/python/release_data_item.py", run)
        self.assertIn('--kind model --root . --tag "${DATA_ITEM_TAG}"', run)
        self.assertIn('--revision "${revision}" --identity-only', run)
        self.assertIn('scripts/release_preflight.py --root . --model "${MODEL}"', run)
        self.assertIn('scripts/release_preflight.py --root . --tag "${DATA_ITEM_TAG}"', run)
        self.assertEqual(identity["env"]["MODEL"], "${{ inputs.model }}")
        self.assertEqual(identity["env"]["DATA_ITEM_TAG"], "${{ github.ref_name }}")
        self.assertEqual(build["env"]["MODEL_NAME"], "${{ steps.identity.outputs.name }}")
        self.assertEqual(build["with"]["extra-args"], "-e MODEL_NAME")
        self.assertEqual(build["with"]["script"], "bash -c 'bash scripts/build.sh \"${MODEL_NAME}\" dist'")

    def test_flat_artifact_and_finalizer_use_the_actual_build_outputs(self) -> None:
        upload = self.step("actions/upload-artifact")
        pin = upload["uses"].partition("@")[2].split()[0]
        self.assertRegex(pin, SHA_PIN)
        self.assertNotIn("if", upload)
        self.assertEqual(upload["with"], {
            "name": "model-${{ steps.identity.outputs.name }}",
            "path": "dist/",
            "if-no-files-found": "error",
        })
        self.assertEqual(self.finalization["with"], {
            "kind": "model",
            "artifact": "model-${{ needs.build.outputs.name }}",
            "revision": "${{ needs.build.outputs.revision }}",
        })

    def test_finalization_is_tag_only_and_the_reusable_workflow_also_guards(self) -> None:
        self.assertEqual(self.finalization["if"], "github.event_name == 'push' && github.ref_type == 'tag'")
        self.assertEqual(self.finalization["needs"], "build")
        self.assertEqual(self.text.count("release-data-item.yml@develop"), 1)
        reusable_path = HUB / ".github/workflows/release-data-item.yml"
        reusable = plain(conventions.load_yaml(reusable_path))
        steps = reusable["jobs"]["finalization"]["steps"]
        self.assertEqual(steps[0]["env"]["REF_TYPE"], "${{ github.ref_type }}")
        self.assertIn('[[ "${REF_TYPE}" != "tag" ]]', reusable_path.read_text(encoding="utf-8"))
        self.assertTrue(steps[1]["uses"].startswith("actions/checkout@"))

    def test_no_inline_notes_direct_publication_or_repair_commands(self) -> None:
        lowered = (self.text + PREFLIGHT.read_text(encoding="utf-8")).lower()
        for forbidden in (
            "gh release", "gh api", "release upload", "release delete", "release edit",
            "--clobber", "--publish", "notes.md", "jq -r",
        ):
            self.assertNotIn(forbidden, lowered)
        self.assertNotRegex(self.text, r"(?m)^\s*gh\s")


class PreflightExecutionTest(unittest.TestCase):
    """Execute the real prebuild shell and pinned identity check on fixtures."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "repo"
        self.root.mkdir()
        for relative in (
            "scripts/release_preflight.py",
            "third_party/ANTfrastructure/shared/python/release_data_item.py",
            "third_party/ANTfrastructure/shared/python/release_data_item_common.py",
            "third_party/ANTfrastructure/shared/python/attach_release_assets.py",
        ):
            destination = self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, destination)
        self.spec_path = self.root / "models/demo/model.json"
        self.spec_path.parent.mkdir(parents=True)
        self.write_spec(SPEC)
        self.git("init", "-q")
        self.git("config", "user.name", "Disposable Test")
        self.git("config", "user.email", "disposable@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        self.git("add", "--", "models/demo/model.json")
        self.git("commit", "-q", "-m", "fixture")
        self.head = self.git("rev-parse", "HEAD")

    def write_spec(self, spec: dict[str, Any]) -> None:
        self.spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    def git(self, *arguments: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.root), *arguments],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    def preflight(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", str(PREFLIGHT), "--root", str(self.root), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )

    def identity(self, event: str, ref_type: str, model: str, tag: str) -> tuple[subprocess.CompletedProcess[str], str]:
        output = self.root / "github-output"
        output.unlink(missing_ok=True)
        environment = os.environ.copy()
        for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
            environment.pop(name, None)
        environment.update({
            "EVENT_NAME": event,
            "REF_TYPE": ref_type,
            "MODEL": model,
            "DATA_ITEM_TAG": tag,
            "GITHUB_OUTPUT": output.name,
        })
        completed = subprocess.run(
            [BASH],
            input=IDENTITY_RUN.encode("utf-8"),
            cwd=self.root,
            env=environment,
            capture_output=True,
            check=False,
        )
        result = subprocess.CompletedProcess(
            completed.args,
            completed.returncode,
            completed.stdout.decode("utf-8", "replace"),
            completed.stderr.decode("utf-8", "replace"),
        )
        contents = output.read_text(encoding="utf-8") if output.exists() else ""
        return result, contents

    def test_manual_dispatch_checks_the_name_without_a_tag_and_outputs_head(self) -> None:
        result, output = self.identity("workflow_dispatch", "branch", "demo", "")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertRegex(self.head, r"[0-9a-f]{40}\Z")
        self.assertEqual(output, f"name=demo\nrevision={self.head}\n")

    def test_tag_push_runs_shared_identity_before_outputting_name_and_head(self) -> None:
        result, output = self.identity("push", "tag", "", "demo-v2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"demo-v2 {self.head}", result.stdout)
        self.assertEqual(output, f"name=demo\nrevision={self.head}\n")

    def test_manual_dispatch_rejects_unsafe_names_and_metadata_mismatch(self) -> None:
        for name in ("", "../demo", "bad name", "demo+plus", "-demo", "CON", "demo."):
            with self.subTest(name=name):
                result = self.preflight("--model", name)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
        self.write_spec({**SPEC, "name": "other"})
        result = self.preflight("--model", "demo")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("metadata name", result.stderr)

    def test_manual_dispatch_rejects_a_kind_that_no_tag_could_release(self) -> None:
        self.write_spec({**SPEC, "kind": "text-unheard-of", "release": 1})
        result = self.preflight("--model", "demo")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsupported model kind", result.stderr)

    def test_every_model_of_this_repository_could_be_released(self) -> None:
        for spec in sorted((ROOT / "models").glob("*/model.json")):
            with self.subTest(model=spec.parent.name):
                result = subprocess.run(
                    [sys.executable, "-I", str(PREFLIGHT), "--root", str(ROOT), "--model", spec.parent.name],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_tag_identity_failure_writes_no_build_outputs(self) -> None:
        self.write_spec({**SPEC, "name": "other"})
        self.git("add", "--", "models/demo/model.json")
        self.git("commit", "-q", "-m", "mismatch")
        result, output = self.identity("push", "tag", "", "demo-v1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("metadata name", result.stderr)
        self.assertEqual(output, "")

    def test_non_tag_push_is_rejected_by_the_prebuild_shell(self) -> None:
        result, output = self.identity("push", "branch", "", "demo")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unsupported release event", result.stderr)
        self.assertEqual(output, "")


if __name__ == "__main__":
    unittest.main()
