"""Enable ``python -m schemaloom`` to invoke the CLI (mirrors the packaged script)."""

from .interfaces.cli import app

if __name__ == "__main__":
    app()
