#!/usr/bin/env python3
"""Check llamacpp.pin against the digests GitHub publishes for the release.

Every checksum in the pin is what `huddle setup` will demand of a download on
some user's PC; a wrong one fails every install on that architecture. GitHub
records a sha256 for each release asset, so the pin can be checked without
downloading (or running) anything:

    gh api repos/ggml-org/llama.cpp/releases/tags/b10976 > release.json
    uv run python scripts/check-pin.py release.json

Exits 1, naming each mismatch, if any pinned checksum differs or its asset is
missing from the release.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from huddle.pin import load_pin


def main(release_json: Path) -> int:
    pin = load_pin()
    if pin is None or pin.release is None:
        print("llamacpp.pin names no release", file=sys.stderr)
        return 1
    release = json.loads(release_json.read_text())
    if release.get("tag_name") != pin.release:
        print(f"release JSON is {release.get('tag_name')}, pin is {pin.release}", file=sys.stderr)
        return 1
    published = {
        asset["name"]: str(asset.get("digest") or "").removeprefix("sha256:")
        for asset in release.get("assets", [])
    }

    problems = []
    for key, pinned in sorted(pin.sha256.items()):
        backend, _, arch = key.rpartition("-")
        name = pin.asset(arch, backend)
        actual = published.get(name)
        if actual is None:
            problems.append(f"{name}: not in release {pin.release}")
        elif not actual:
            problems.append(f"{name}: GitHub publishes no digest for it")
        elif actual != pinned:
            problems.append(f"{name}: pinned {pinned}, published {actual}")
        else:
            print(f"ok  {name}  {pinned}")
    for problem in problems:
        print(f"MISMATCH  {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1])))
