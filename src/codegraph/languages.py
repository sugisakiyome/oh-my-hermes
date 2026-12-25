"""Stdlib-only language extractors for `omh codegraph` (#4185).

Python keeps exact `ast` parsing in `scanner.py`. TypeScript and JavaScript
get deterministic regular-expression extractors behind this registry; each
extractor returns `(imports, symbols)` in the same shapes the Python scanner
records, so the graph schema, the parse cache and the renderers stay
language-neutral.

These extractors read text only: no subprocess, no Node, no tree-sitter, no
type checker. Known limits, kept visible instead of hidden:

- comments are not stripped, so a declaration that starts at column 0 inside a
  block comment can be read as one;
- internal import edges resolve relative specifiers (`./`, `../`) only; path
  aliases from `tsconfig.json` or `package.json` are recorded as imports but
  never become `imports_internal` edges.
"""

from __future__ import annotations

import bisect
import posixpath
import re
from dataclasses import dataclass
from typing import Any, Callable

SCRIPT_EXTENSIONS = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
_TS_EXTENSIONS = frozenset({".ts", ".tsx", ".mts", ".cts"})

_HORIZONTAL = r"[ \t]"
_IDENT = r"[A-Za-z_$][\w$]*"


@dataclass(frozen=True)
class LanguageExtractor:
    name: str
    extensions: tuple[str, ...]
    extract: Callable[[str, str], tuple[list[dict[str, Any]], list[dict[str, Any]]]]


def language_for_path(path: str) -> str | None:
    lowered = path.lower()
    for extension in SCRIPT_EXTENSIONS:
        if lowered.endswith(extension):
            return "typescript" if extension in _TS_EXTENSIONS else "javascript"
    return None


def module_name_for_script_path(rel_path: str) -> str:
    """`src/lib/store.ts` -> `src.lib.store`; a trailing `index` is dropped."""
    stem = rel_path
    for extension in sorted(SCRIPT_EXTENSIONS, key=len, reverse=True):
        if stem.lower().endswith(extension):
            stem = stem[: -len(extension)]
            break
    parts = [part for part in stem.split("/") if part]
    if parts and parts[-1] == "index":
        parts = parts[:-1]
    return ".".join(parts)


def resolve_script_import(rel_path: str, specifier: str, scanned_paths: set[str]) -> list[str]:
    """Map a relative TS/JS specifier onto scanned files, with common suffixes.

    `./store`, `./store.ts` and `./store/index.ts` all reach `src/lib/store.ts`.
    A bare specifier (`react`, `@scope/pkg`) or one escaping the repository
    root resolves to nothing: it has no internal edge to record.
    """
    if not specifier.startswith("."):
        return []
    base_dir = posixpath.dirname(rel_path)
    base = posixpath.normpath(posixpath.join(base_dir, specifier))
    if base.startswith(".."):
        return []
    candidates = [base]
    for extension in SCRIPT_EXTENSIONS:
        candidates.append(base + extension)
        candidates.append(posixpath.join(base, "index" + extension))
    return sorted({candidate for candidate in candidates if candidate in scanned_paths})


_SIDE_EFFECT_IMPORT = re.compile(rf"^{_HORIZONTAL}*import{_HORIZONTAL}*['\"]([^'\"]+)['\"]", re.MULTILINE)
_FROM_IMPORT = re.compile(
    rf"^{_HORIZONTAL}*import{_HORIZONTAL}+(?:type{_HORIZONTAL}+)?"
    rf"(?P<clause>(?:[^'\"\n]|\{{[^}}]*\}})*?){_HORIZONTAL}*from{_HORIZONTAL}*['\"](?P<spec>[^'\"]+)['\"]",
    re.MULTILINE,
)
_EXPORT_FROM = re.compile(
    rf"^{_HORIZONTAL}*export{_HORIZONTAL}+(?:type{_HORIZONTAL}+)?"
    rf"(?P<clause>\*|\{{[^}}]*\}})(?:{_HORIZONTAL}+as{_HORIZONTAL}+{_IDENT})?"
    rf"{_HORIZONTAL}+from{_HORIZONTAL}*['\"](?P<spec>[^'\"]+)['\"]",
    re.MULTILINE,
)
_REQUIRE = re.compile(r"\brequire\([ \t]*['\"]([^'\"]+)['\"][ \t]*\)")
_DYNAMIC_IMPORT = re.compile(r"\bimport\([ \t]*['\"]([^'\"]+)['\"][ \t]*\)")

_DECLARATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            rf"^{_HORIZONTAL}*(?:export{_HORIZONTAL}+)?(?:declare{_HORIZONTAL}+)?"
            rf"(?:default{_HORIZONTAL}+)?(?:abstract{_HORIZONTAL}+)?class{_HORIZONTAL}+(?P<name>{_IDENT})",
            re.MULTILINE,
        ),
        "class",
    ),
    (
        re.compile(
            rf"^{_HORIZONTAL}*(?:export{_HORIZONTAL}+)?(?:declare{_HORIZONTAL}+)?"
            rf"(?:default{_HORIZONTAL}+)?(?:async{_HORIZONTAL}+)?"
            rf"function{_HORIZONTAL}*\*?{_HORIZONTAL}*(?P<name>{_IDENT}){_HORIZONTAL}*\(",
            re.MULTILINE,
        ),
        "function",
    ),
    (
        re.compile(
            rf"^{_HORIZONTAL}*(?:export{_HORIZONTAL}+)?(?:declare{_HORIZONTAL}+)?"
            rf"interface{_HORIZONTAL}+(?P<name>{_IDENT})",
            re.MULTILINE,
        ),
        "interface",
    ),
    (
        re.compile(
            rf"^{_HORIZONTAL}*(?:export{_HORIZONTAL}+)?(?:declare{_HORIZONTAL}+)?"
            rf"type{_HORIZONTAL}+(?P<name>{_IDENT}){_HORIZONTAL}*(?:<[^=\n]*>)?{_HORIZONTAL}*=",
            re.MULTILINE,
        ),
        "type",
    ),
    (
        re.compile(
            rf"^{_HORIZONTAL}*(?:export{_HORIZONTAL}+)?(?:declare{_HORIZONTAL}+)?"
            rf"(?:const{_HORIZONTAL}+)?enum{_HORIZONTAL}+(?P<name>{_IDENT})",
            re.MULTILINE,
        ),
        "enum",
    ),
    (
        # `const name = (...) =>` / `const name: Type = async (x) =>`
        re.compile(
            rf"^{_HORIZONTAL}*(?:export{_HORIZONTAL}+)?(?:const|let|var){_HORIZONTAL}+(?P<name>{_IDENT})"
            rf"{_HORIZONTAL}*(?::[^=\n]+)?={_HORIZONTAL}*(?:async{_HORIZONTAL}+)?"
            rf"(?:\([^)]*\)|{_IDENT}){_HORIZONTAL}*(?::[^=\n]+)?=>",
            re.MULTILINE,
        ),
        "function",
    ),
    (
        # `const name = function ...`
        re.compile(
            rf"^{_HORIZONTAL}*(?:export{_HORIZONTAL}+)?(?:const|let|var){_HORIZONTAL}+(?P<name>{_IDENT})"
            rf"{_HORIZONTAL}*(?::[^=\n]+)?={_HORIZONTAL}*(?:async{_HORIZONTAL}+)?function\b",
            re.MULTILINE,
        ),
        "function",
    ),
)


def extract_typescript(source: str, rel_path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract top-level symbols and import specifiers from TS/JS source."""
    line_starts = [0] + [match.end() for match in re.finditer("\n", source)]

    def _line_of(source_text: str, offset: int) -> int:
        return bisect.bisect_right(line_starts, offset)

    imports: list[dict[str, Any]] = []
    for match in _SIDE_EFFECT_IMPORT.finditer(source):
        imports.append(
            {
                "kind": "import",
                "module": match.group(1),
                "name": None,
                "line": _line_of(source, match.start()),
            }
        )
    for match in _FROM_IMPORT.finditer(source):
        specifier = match.group("spec")
        line = _line_of(source, match.start())
        for item in _binding_items(match.group("clause").strip(), specifier, line):
            imports.append(item)
    for match in _EXPORT_FROM.finditer(source):
        specifier = match.group("spec")
        line = _line_of(source, match.start())
        clause = match.group("clause").strip()
        if clause == "*":
            imports.append({"kind": "from_import", "module": specifier, "name": "*", "line": line})
        else:
            for name, alias in _brace_bindings(clause):
                item: dict[str, Any] = {"kind": "from_import", "module": specifier, "name": name, "line": line}
                if alias:
                    item["alias"] = alias
                imports.append(item)
    for pattern in (_REQUIRE, _DYNAMIC_IMPORT):
        for match in pattern.finditer(source):
            imports.append(
                {
                    "kind": "import",
                    "module": match.group(1),
                    "name": None,
                    "line": _line_of(source, match.start()),
                }
            )

    module_name = module_name_for_script_path(rel_path)
    symbols: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for pattern, kind in _DECLARATIONS:
        for match in pattern.finditer(source):
            name = match.group("name")
            line = _line_of(source, match.start())
            if (name, line) in seen:
                continue
            seen.add((name, line))
            symbols.append(
                {
                    "name": name,
                    "qualified_name": ".".join(part for part in (module_name, name) if part),
                    "kind": kind,
                    "path": rel_path,
                    "line": line,
                }
            )

    imports.sort(key=lambda item: (int(item["line"]), str(item["kind"]), str(item["module"]), str(item["name"])))
    symbols.sort(key=lambda item: (item["path"], item["line"], item["qualified_name"]))
    return imports, symbols


def _binding_items(clause: str, specifier: str, line: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for part in _split_top_level(clause):
        part = part.strip()
        if part.startswith("type ") and not part.startswith("type {"):
            part = part[len("type ") :].strip()
        if not part:
            continue
        if part.startswith("{"):
            for name, alias in _brace_bindings(part):
                item: dict[str, Any] = {"kind": "from_import", "module": specifier, "name": name, "line": line}
                if alias:
                    item["alias"] = alias
                items.append(item)
            continue
        if part.startswith("*"):
            alias = part.split(" as ", 1)[1].strip() if " as " in part else ""
            item = {"kind": "import", "module": specifier, "name": None, "line": line}
            if alias:
                item["alias"] = alias
            items.append(item)
            continue
        name, alias = _as_pair(part)
        if not re.fullmatch(_IDENT, name):
            continue
        item = {"kind": "import", "module": specifier, "name": None, "line": line}
        if alias or name != "default":
            item["alias"] = alias or name
        items.append(item)
    return items


def _split_top_level(clause: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in clause:
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    if current:
        parts.append("".join(current))
    return parts


def _brace_bindings(clause: str) -> list[tuple[str, str]]:
    inner = clause.strip()
    if inner.startswith("{"):
        inner = inner[1:]
    if inner.endswith("}"):
        inner = inner[:-1]
    pairs: list[tuple[str, str]] = []
    for part in inner.split(","):
        part = part.strip()
        if not part:
            continue
        if part.startswith("type "):
            part = part[len("type ") :].strip()
        name, alias = _as_pair(part)
        if re.fullmatch(_IDENT, name):
            pairs.append((name, alias))
    return pairs


def _as_pair(part: str) -> tuple[str, str]:
    if " as " in part:
        name, _, alias = part.partition(" as ")
        return name.strip(), alias.strip()
    return part.strip(), ""


TYPESCRIPT_EXTRACTOR = LanguageExtractor(
    name="typescript",
    extensions=SCRIPT_EXTENSIONS,
    extract=extract_typescript,
)

LANGUAGE_REGISTRY: dict[str, LanguageExtractor] = {
    extension: TYPESCRIPT_EXTRACTOR for extension in SCRIPT_EXTENSIONS
}


def extractor_for_path(path: str) -> LanguageExtractor | None:
    lowered = path.lower()
    for extension, extractor in LANGUAGE_REGISTRY.items():
        if lowered.endswith(extension):
            return extractor
    return None
