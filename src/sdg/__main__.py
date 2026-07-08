"""Enable ``python -m sdg`` to invoke the CLI (mirrors the packaged ``sdg`` script)."""

from .interfaces.cli import app

if __name__ == "__main__":
    app()
