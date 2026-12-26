"""File-path skill hints, using the same catalog and load names as skill_view.

``skills.advisory_doc_dirs`` adds directories whose ``*.md`` files carry the same ``covers:``
frontmatter; a match advises reading that document by its ``~/``-relative label.
``skills.advisory_workspace_roots`` adds roots, beside the workspace and home, that absolute
paths are made relative to before matching.
"""
from collections import OrderedDict
from functools import wraps
import json
import logging
from pathlib import Path
import re
import threading

from pathspec import PathSpec

logger = logging.getLogger(__name__)
_seen = OrderedDict()
_seen_lock = threading.Lock()
_doc_cache: dict[Path, tuple[int, tuple[str, ...]]] = {}
_MAX_HINTS = 5


def _configured_paths(key):
    from hermes_cli.config import load_config_readonly
    value = (load_config_readonly().get("skills") or {}).get(key) or []
    if isinstance(value, str):
        value = [value]
    return tuple(Path(item).expanduser() for item in value if isinstance(item, str) and item.strip())


def _relative_paths(paths, workspace):
    # Match logical paths, not symlink targets; /etc and /tmp stay outside this scope.
    roots = tuple(dict.fromkeys((Path(workspace), Path.home(),
                                 *_configured_paths("advisory_workspace_roots"))))
    relative = []
    for value in paths[:10]:
        path = Path(str(value)).expanduser()
        if ".." in path.parts:
            continue
        if path.is_absolute():
            for root in roots:
                if path.is_relative_to(root):
                    path = path.relative_to(root)
                    break
            else:
                continue
        relative.append(path.as_posix())
    return relative


def _doc_label(path):
    home = Path.home()
    return f"~/{path.relative_to(home).as_posix()}" if path.is_relative_to(home) else path.as_posix()


def advisory_docs():
    """(label, resolved path, covers) for each covering markdown doc in the configured dirs."""
    from agent.skill_utils import parse_frontmatter
    docs = []
    for directory in _configured_paths("advisory_doc_dirs"):
        for doc in sorted(directory.glob("*.md")):
            try:
                stamp = doc.stat().st_mtime_ns
                cached = _doc_cache.get(doc)
                if cached is None or cached[0] != stamp:
                    frontmatter, _ = parse_frontmatter(doc.read_text(encoding="utf-8", errors="replace"))
                    cached = _doc_cache[doc] = (stamp, tuple(frontmatter.get("covers") or ()))
            except OSError:
                continue
            if cached[1]:
                docs.append((_doc_label(doc), doc.resolve(), cached[1]))
    return docs


def matching_skills(paths, workspace, *, enabled_tools=None, enabled_toolsets=None):
    from agent.prompt_builder import _current_session_platform_hint, _skill_should_show
    from tools.skills_tool import _skill_catalog

    relative = _relative_paths(paths, workspace)
    found = []
    for skill in _skill_catalog():
        name = skill.get("load_name")
        if not name or not skill.get("covers"):
            continue
        if not _skill_should_show(skill.get("conditions", {}), enabled_tools,
                                  enabled_toolsets, _current_session_platform_hint()):
            continue
        patterns = PathSpec.from_lines("gitignore", skill["covers"])
        if any(patterns.match_file(path) for path in relative):
            found.append(name)
            if len(found) == _MAX_HINTS:
                break
    return found


def matching_docs(paths, workspace, docs=None):
    relative = _relative_paths(paths, workspace)
    found = []
    for label, _, covers in (advisory_docs() if docs is None else docs):
        if any(PathSpec.from_lines("gitignore", covers).match_file(path) for path in relative):
            found.append(label)
            if len(found) == _MAX_HINTS:
                break
    return found


def _opened_docs(path, workspace, docs):
    """Docs the call itself targets: advising the agent to read them would be noise."""
    target = Path(str(path)).expanduser()
    target = (target if target.is_absolute() else Path(workspace) / target).resolve()
    return {label for label, resolved, _ in docs if resolved == target}


def _advisory_text(names, docs):
    from tools.prompt_text import tool_text
    parts = []
    if names:
        parts.append(tool_text("tool_results.file_skill_advisory",
            "Relevant skills available: {names}. "
            "Load one with `skill_view` if applicable.").format(names=", ".join(names)))
    if docs:
        parts.append(tool_text("tool_results.file_doc_advisory",
            "Relevant docs available: {names}. "
            "Read one with `read_file` if applicable.").format(names=", ".join(docs)))
    return " ".join(parts)


def with_skill_advisory(handler):
    """Keep hints inside JSON: RPC and strict-provider consumers parse these results."""
    @wraps(handler)
    def wrapped(args, **kw):
        result = handler(args, **kw)
        from terminal_backends.hosted_scope import hosted_scope
        if hosted_scope() is not None:
            return result  # A sandbox path must never trigger discovery against host workspaces.
        try:
            payload = json.loads(result)
            if not isinstance(payload, dict) or payload.get("error") or payload.get("success") is False:
                return result
            paths = [args.get("path") or args.get("file_path") or "."]
            paths += payload.get("files", [])
            paths += list(payload.get("counts", {}))
            paths += [m["path"] for m in payload.get("matches", []) if "path" in m]
            # This is SearchResult's documented path-grouped representation.
            paths += [line for line in payload.get("matches_text", "").splitlines()
                      if line and not line.startswith("  ")]
            paths += re.findall(r"^\*\*\* (?:Update|Add|Delete) File: (.+)$",
                                args.get("patch") or "", re.MULTILINE)
            for old, new in re.findall(r"^\*\*\* Move File: (.+?) -> (.+)$",
                                       args.get("patch") or "", re.MULTILINE):
                paths.extend((old, new))
            from terminal_backends.workspace_paths import _resolve_base_dir
            from hermes_constants import get_hermes_home
            workspace = str(_resolve_base_dir(kw.get("task_id") or "default"))
            names = matching_skills(paths, workspace, enabled_tools=kw.get("enabled_tools"),
                                    enabled_toolsets=kw.get("enabled_toolsets"))
            catalog = advisory_docs()
            opened = _opened_docs(paths[0], workspace, catalog)
            docs = [label for label in matching_docs(paths, workspace, catalog) if label not in opened]
            session = kw.get("session_id") or kw.get("task_id")
            if session:
                key = (str(get_hermes_home()), workspace, session)
                with _seen_lock:
                    seen = _seen.setdefault(key, set())
                    seen.update(opened)
                    names = [name for name in names if name not in seen]
                    docs = [label for label in docs if label not in seen]
                    seen.update(names, docs)
                    _seen.move_to_end(key)
                    while len(_seen) > 128:
                        _seen.popitem(last=False)
            if names or docs:
                payload["_skill_advisory"] = _advisory_text(names, docs)
                return json.dumps(payload, ensure_ascii=False)
        except Exception:
            logger.debug("Could not add file-path skill advisory", exc_info=True)
        return result
    return wrapped
