# Copyright (c) 2026 Kataglyphis
# SPDX-License-Identifier: Apache-2.0
"""Resolve a model name without selecting a release version."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any


def load_finalizer(root: Path) -> Any:
    """Load the pinned shared module by path, including under isolated Python."""
    path = root / "third_party/ANTfrastructure/shared/python/release_data_item.py"
    name = "_modelant_release_data_item"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load shared finalizer: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def manual_name(root: Path, name: str) -> str:
    """Check a dispatch name and its metadata without inventing a tag or version."""
    finalizer = load_finalizer(root)
    if not finalizer.NAME.fullmatch(name):
        raise finalizer.ReleaseError("model name must be a safe family item name")
    finalizer.validate_flat_name(name)
    spec = finalizer.read_json(root / "models" / name / "model.json")
    if spec.get("name") != name:
        raise finalizer.ReleaseError(f"metadata name {spec.get('name')!r} does not match model {name!r}")
    # What a tag would be refused for, a trial build says already.
    finalizer._metadata_variant("model", spec, name, spec.get("release", 1))
    return name


def tag_name(root: Path, tag: str) -> str:
    """Parse a tag after the shared identity-only command has checked it."""
    return load_finalizer(root).parse_tag(tag)[0]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse one manual name or one already checked tag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    identity = parser.add_mutually_exclusive_group(required=True)
    identity.add_argument("--model")
    identity.add_argument("--tag")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Print the checked item name, or return nonzero on invalid identity."""
    args = parse_args(argv)
    try:
        root = args.root.resolve()
        if args.model is not None:
            name = manual_name(root, args.model)
        else:
            name = tag_name(root, args.tag)
    except (ImportError, OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
        print(f"release preflight: {error}", file=sys.stderr)
        return 1
    print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
