"""Keeps the core install light: what it requires, and what importing it loads."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

_CORE = {"pydantic", "faker", "numpy", "httpx", "typer", "fastapi", "uvicorn", "pyyaml"}

# Packages that belong to an extra, and the ones that were removed for their size.
_NOT_IN_CORE = {
    "datasets",
    "huggingface_hub",
    "litellm",
    "pandas",
    "psycopg",
    "pyarrow",
    "scipy",
    "sentence_transformers",
    "sqlalchemy",
    "torch",
}


def test_the_core_install_requires_only_the_expected_packages() -> None:
    """Adding one is a decision about every install: change this list on purpose, or use an extra."""
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    names = {re.split(r"[^\w.-]", entry, maxsplit=1)[0] for entry in project["dependencies"]}

    assert names == _CORE


def test_importing_every_interface_loads_nothing_from_an_extra() -> None:
    """Checked in a new process, because other tests import the extras into this one."""
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(_ROOT / 'src')!r})\n"
        "import schemaloom, schemaloom.interfaces.api, schemaloom.interfaces.cli\n"
        "print(json.dumps(sorted({name.split('.')[0] for name in sys.modules})))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    loaded = set(json.loads(result.stdout.splitlines()[-1]))
    assert "schemaloom" in loaded
    assert loaded & _NOT_IN_CORE == set()
