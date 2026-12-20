"""Run the same CLI with python -m atlas_dl_lean."""

from .cli import entrypoint

if __name__ == "__main__":
    raise SystemExit(entrypoint())
