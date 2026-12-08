"""Launch the editable PowerPoint generator with the Codex presentation runtime."""

import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    bundled_node = (
        Path.home()
        / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node"
    )
    node = os.environ.get("ARTIFACT_TOOL_NODE", str(bundled_node) if bundled_node.exists() else "node")
    builder = Path(__file__).resolve().with_suffix(".mjs")
    return subprocess.run([node, str(builder), *sys.argv[1:]], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
