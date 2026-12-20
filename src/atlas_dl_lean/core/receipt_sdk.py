"""Record an evaluation while it runs. Nothing here attests to independent review."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from .documents import loads
from .integrity import PRIVATE, atomic, digest, directory_lock, local, require


def output(root, path):
    requested = root / path
    name = requested.relative_to(root)
    require(requested.absolute() == requested.resolve() and not requested.exists()
            and not requested.is_symlink() and name.parts and not PRIVATE.search(str(name))
            and all(not s.startswith(".") for s in name.parts), "unsafe or pre-existing output")
    return requested


def hashes(root, names):
    return {str(name): digest(local(root, name)) for name in names}


@contextmanager
def record_eval(project, panel, predictions_path, *, baseline_path=None, adapter=None):
    """Wrap an evaluation on a new panel. One entry consumes one access even on failure.

    The yielded Path is the exact output expected. All source inputs and the
    optional comparison are pinned before the caller measures predictions.
    """
    if adapter is None:
        from ..plugins.atlas_platform import receipts as adapter
    root = Path(project).absolute()
    require(root == root.resolve() and root.is_dir(), "need a direct project directory")
    if isinstance(panel, (str, Path)):
        panel = loads(local(root, panel).read_bytes())
    require(type(panel) is dict, "provide a protocol recipe or a local JSON file")
    path = output(root, predictions_path)
    rel = str(path.relative_to(root))
    marker = root / "run_receipt.json"
    require(path != marker, "reserved receipt filename")
    if baseline_path is not None:
        baseline_path = str(local(root, baseline_path).relative_to(root))
    # Serialize setup and commit, but do not hold a lock while the caller evaluates.
    with directory_lock(root, writer=True):
        output(root, marker)
        plan = adapter.prepare(root, panel, rel)
        state = adapter.begin(root, plan, baseline_path)
    try:
        yield path
        with directory_lock(root, writer=True):
            output(root, marker)
            receipt = adapter.finish(root, plan, state, baseline_path)
            require(receipt["verified"] is False, "a measurement cannot grant release")
            atomic(marker, receipt)
            adapter.publish(root, state, receipt)
    except BaseException:
        adapter.failed(root, state)
        raise


run_receipt = record_eval
