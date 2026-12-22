"""Call-scoped image handoff: direct terminal_tool / execute_code callers still get JSON text."""
import codecs
import contextlib
import logging
from contextvars import ContextVar
from pathlib import Path

from terminal_backends.media import DROP_MARKER_RE, StreamingMediaEater, drop_marker, new_drop_path
from tools.builtin.files.tracking import is_programmatic_read

logger = logging.getLogger(__name__)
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
        except (OSError, RuntimeError):  # Path.resolve can raise RuntimeError on a symlink loop.
            valid = False
        if not valid:
            return "[hitomi: invalid drop reference]"
        source = str(path)
        if source not in paths:
            paths.append(source)
        return f"[hitomi://{drop.name}/{paths.index(source) + 1} | {path}]"

    output = DROP_MARKER_RE.sub(replace, output)
    captured = _image_paths.get()
    # CellAuthority copies the outer capture into its RPC context. A nested terminal's
    # images belong to the script, not to the cell result (even when the script prints it).
    if captured is not None and not is_programmatic_read():
        captured.extend(paths)
    return output


class CellMedia:
    """One local cell's two stdout streams, with a single bounded list of OSC drops.

    hitomi.see writes fd 1, bypassing the runner's StringIO. The streams have independent
    caps and no common ordering; keep handles together after the text window so even a
    text-only model can use a drop emitted beyond either cap.
    """

    def __init__(self):
        try:
            self.drop = str(new_drop_path())
        except (OSError, RuntimeError):
            logger.debug("No local cell media directory", exc_info=True)
            self.drop = ""
        self._names: dict[str, None] = {}
        self._overflow = False
        self._fd = StreamingMediaEater(on_drop=self._remember)
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def _remember(self, name: str) -> None:
        # fd 1 can stream indefinitely after the text buffer fills.
        if len(self._names) < 32:
            self._names[name] = None
        elif name not in self._names:
            self._overflow = True

    def feed_fd(self, data: bytes) -> bytes:
        return self._fd.feed(self._decoder.decode(data)).encode("utf-8")

    def finish_fd(self) -> str:
        return self._fd.feed(self._decoder.decode(b"", final=True)) + self._fd.finish()

    def filter_python(self, text: str) -> str:
        if "\x1b" not in text:
            return text
        eater = StreamingMediaEater(on_drop=self._remember)
        # Keep the parser's lookahead bounded even when processing a multi-MB runner spill.
        return "".join(eater.feed(text[i:i + 4096]) for i in range(0, len(text), 4096)) + eater.finish()

    def handles(self) -> str:
        if not self.drop:
            return ""
        with contextlib.suppress(OSError):
            Path(self.drop).rmdir()  # Empty drops only; real snapshots must outlive the kernel.
        if not self._names:
            return ""
        markers = "\n".join(map(drop_marker, self._names))
        handles = render_terminal_media(markers, {"hitomi_drop": self.drop, "hitomi_names": self._names})
        if self._overflow:
            handles += "\n[hitomi: additional drop references omitted]"
        return handles
