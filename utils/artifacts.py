"""Publish complete generated directories while inheriting the output parent's ACL."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from shutil import rmtree
from uuid import uuid4


@contextmanager
def staged_output(output: Path) -> Iterator[Path]:
    """Build in a sibling directory, then publish to a new destination."""
    output.parent.mkdir(parents=True, exist_ok=True)
    parent = output.parent.resolve()
    destination = parent / output.name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}.")
    stage = parent / f".artifact-{uuid4().hex}"
    # TemporaryDirectory uses a private ACL on Windows. A same-volume rename
    # would carry that ACL into the published artifact.
    stage.mkdir()
    try:
        yield stage
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Choose a new output directory: {output}.")
        stage.rename(destination)
    finally:
        if stage.exists() and stage.resolve().parent == parent:
            rmtree(stage)
