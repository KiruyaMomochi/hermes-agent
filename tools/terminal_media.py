"""Call-scoped image handoff: direct terminal_tool callers still receive JSON text."""
import contextlib
from contextvars import ContextVar
from pathlib import Path

from terminal_backends.media import DROP_MARKER_RE

_image_paths: ContextVar[list[str] | None] = ContextVar("terminal_image_paths", default=None)


@contextlib.contextmanager
def capture_terminal_images():
    paths: list[str] = []
    token = _image_paths.set(paths)
    try:
        yield paths
    finally:
        _image_paths.reset(token)


def render_terminal_media(output: str, result: dict) -> str:
    """Resolve only parsed drop references in this execution's own directory."""
    raw_drop = result.get("hitomi_drop")
    if not raw_drop:
        return output
    drop = Path(raw_drop)
    names = set(result.get("hitomi_names", ()))
    paths: list[str] = []

    def replace(match):
        name = match[1]
        path = drop / name
        try:
            valid = (name in names and not drop.is_symlink() and not path.is_symlink()
                     and path.is_file() and path.resolve().parent == drop.resolve())
        except OSError:
            valid = False
        if not valid:
            return "[hitomi: invalid drop reference]"
        source = str(path)
        if source not in paths:
            paths.append(source)
        return f"[hitomi://{drop.name}/{paths.index(source) + 1} | {path}]"

    output = DROP_MARKER_RE.sub(replace, output)
    captured = _image_paths.get()
    if captured is not None:
        captured.extend(paths)
    return output
