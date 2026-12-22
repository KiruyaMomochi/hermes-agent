"""Bounded streaming filter for terminal image protocols; payloads never reach capture."""
import re
import secrets
import time
from collections.abc import Callable
from pathlib import Path

DROP_MARKER_RE = re.compile(r"⟦hitomi:drop=([A-Za-z0-9._-]+)⟧")
_PREFIXES = ("\x1b]1337;", "\x1b_G")


def drop_marker(name: str) -> str:
    return f"⟦hitomi:drop={name}⟧"


def new_drop_path() -> Path:
    """Emitters create the directory, so ordinary commands leave nothing on disk."""
    root = Path.home() / "scratch" / "hitomi" / "runs"
    while True:
        path = root / f"{time.strftime('%m%d-%H%M')}-{secrets.token_hex(3)}"
        if not path.exists():
            return path


class StreamingMediaEater:
    """Keep only a short header and a character count, even for unfinished media."""

    def __init__(self, *, on_drop: Callable[[str], None] | None = None):
        self.hold = ""
        self.mode = ""
        self.header = ""
        self.count = 0
        self.esc = False
        self._on_drop = on_drop
        self.drops: set[str] = set()

    def feed(self, text: str) -> str:
        data, self.hold = self.hold + text, ""
        out = []
        i = 0
        while i < len(data):
            if not self.mode:
                at = data.find("\x1b", i)
                if at == -1:
                    out.append(data[i:])
                    break
                out.append(data[i:at])
                rest = data[at:]
                if any(p.startswith(rest) and p != rest for p in _PREFIXES):
                    self.hold = rest
                    break
                prefix = next((p for p in _PREFIXES if rest.startswith(p)), "")
                if prefix:
                    self.mode = "osc" if prefix == _PREFIXES[0] else "kitty"
                    self.header, self.count = "", len(prefix)
                    i = at + len(prefix)
                else:
                    out.append("\x1b")
                    i = at + 1
                continue
            if self.esc:
                self.esc = False
                if data[i] == "\\":
                    out.append(self._finish(True))
                    i += 1
                else:
                    out.append(self._finish(False))
                    data, i = "\x1b" + data[i:], 0
                continue
            match = re.search("[\x1b\x07]" if self.mode == "osc" else "\x1b", data[i:])
            end = i + match.start() if match else len(data)
            self.header += data[i:end][:max(0, 512 - len(self.header))]
            self.count += end - i
            i = end
            if match:
                if data[i] == "\x07":
                    out.append(self._finish(True))
                else:
                    self.esc = True
                i += 1
        return "".join(out)

    def _finish(self, clean: bool) -> str:
        mode, header, count = self.mode, self.header, self.count
        self.mode, self.header, self.count = "", "", 0
        kb = (count + 1023) // 1024
        if not clean:
            return f"[hitomi: truncated media sequence ({kb} KB dropped)]"
        if mode == "osc":
            if not header.startswith("File="):
                return ""
            spec = header[5:].split(":", 1)[0]
            opts = dict(part.split("=", 1) for part in spec.split(";") if "=" in part)
            if opts.get("inline") == "0":
                return ""
            name = opts.get("drop", "")
            if (count <= len(_PREFIXES[0]) + 512
                    and re.fullmatch(r"[A-Za-z0-9._-]+", name) and name not in (".", "..")):
                # A session cell carries references outside its independently clipped streams.
                if self._on_drop is not None:
                    self._on_drop(name)
                    return ""
                self.drops.add(name)
                return drop_marker(name)
        elif not header.partition(";")[2]:
            return ""
        return f"[hitomi: inline media sequence omitted ({kb} KB)]"

    def finish(self) -> str:
        tail = self._finish(False) if self.mode else self.hold
        self.hold, self.esc = "", False
        return tail
