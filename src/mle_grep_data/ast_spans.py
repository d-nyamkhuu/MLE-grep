"""AST span snapping using tree-sitter (with PyYAML block and window fallbacks)."""

from __future__ import annotations

import dataclasses
import importlib
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Any

import yaml

logger = logging.getLogger(__name__)

EXT_TO_LANGUAGE: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hh": "cpp", ".hpp": "cpp", ".hxx": "cpp", ".cu": "cpp", ".cuh": "cpp",
    ".go": "go", ".rs": "rust",
    ".ts": "typescript", ".tsx": "tsx",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".yaml": "yaml", ".yml": "yaml", ".sh": "shell",
}

_TS_GRAMMARS: dict[str, tuple[str, str]] = {
    "python": ("tree_sitter_python", "language"),
    "cpp": ("tree_sitter_cpp", "language"),
    "c": ("tree_sitter_c", "language"),
    "go": ("tree_sitter_go", "language"),
    "rust": ("tree_sitter_rust", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "javascript": ("tree_sitter_javascript", "language"),
}

FUNCTION_NODES: dict[str, tuple[str, ...]] = {
    "python": ("function_definition",),
    "c": ("function_definition",),
    "cpp": ("function_definition",),
    "go": ("function_declaration", "method_declaration"),
    "rust": ("function_item",),
    "typescript": ("function_declaration", "method_definition", "arrow_function"),
    "tsx": ("function_declaration", "method_definition", "arrow_function"),
    "javascript": ("function_declaration", "method_definition", "arrow_function"),
}

CONTAINER_NODES: dict[str, tuple[str, ...]] = {
    "python": ("class_definition",),
    "c": ("struct_specifier", "enum_specifier"),
    "cpp": ("class_specifier", "struct_specifier", "namespace_definition"),
    "go": ("type_declaration", "type_spec"),
    "rust": ("impl_item", "struct_item", "enum_item", "trait_item", "mod_item"),
    "typescript": ("class_declaration", "interface_declaration", "type_alias_declaration"),
    "tsx": ("class_declaration", "interface_declaration", "type_alias_declaration"),
    "javascript": ("class_declaration",),
}


@dataclass(frozen=True)
class CodeSpan:
    file: str
    start: int  # 1-indexed inclusive
    end: int  # 1-indexed inclusive
    symbol: str

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def detect_language(file_path: str) -> str:
    return EXT_TO_LANGUAGE.get(PurePosixPath(file_path).suffix.lower(), "unknown")


@lru_cache(maxsize=16)
def _load_ts_parser(language: str) -> Any | None:
    spec = _TS_GRAMMARS.get(language)
    if spec is None:
        return None
    try:
        from tree_sitter import Language, Parser

        mod = importlib.import_module(spec[0])
        return Parser(Language(getattr(mod, spec[1])()))
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.debug("tree-sitter unavailable for %s: %s", language, exc)
        return None


class ASTSpanSnapper:
    """Snaps raw base-commit diff hunks to enclosing AST symbol spans."""

    def snap_file_hunks(
        self,
        file_path: str,
        source_bytes: bytes,
        hunks: list[tuple[int, int]],
        language: str | None = None,
    ) -> list[CodeSpan]:
        """Snap 1-indexed inclusive hunks in `source_bytes` to merged AST symbol spans."""
        if not hunks:
            return []

        lang = language or detect_language(file_path)
        lines = source_bytes.splitlines()
        total_lines = max(1, len(lines))
        clamped_hunks = [(max(1, min(s, total_lines)), max(1, min(max(s, e), total_lines))) for s, e in hunks]

        if (parser := _load_ts_parser(lang)) is not None:
            tree = parser.parse(source_bytes)
            raw_spans = [
                self._snap_with_tree_sitter(file_path, source_bytes, lines, tree.root_node, lang, s, e, total_lines)
                for s, e in clamped_hunks
            ]
        elif lang == "yaml":
            raw_spans = self._snap_yaml_blocks(file_path, source_bytes, clamped_hunks, total_lines)
        else:
            raw_spans = [self._fallback_window(file_path, s, e, total_lines) for s, e in clamped_hunks]

        return [sp for sp in merge_spans(raw_spans) if not is_inline_test_span(sp, lang)]

    def _snap_with_tree_sitter(
        self,
        file_path: str,
        source_bytes: bytes,
        lines: list[bytes],
        root: Any,
        lang: str,
        start_line: int,
        end_line: int,
        total_lines: int,
    ) -> CodeSpan:
        s_row, e_row = start_line - 1, end_line - 1
        while s_row < e_row and s_row < len(lines) and not lines[s_row].strip():
            s_row += 1
        while e_row > s_row and e_row < len(lines) and not lines[e_row].strip():
            e_row -= 1

        s_line_bytes = lines[s_row] if s_row < len(lines) else b""
        e_line_bytes = lines[e_row] if e_row < len(lines) else b""
        s_col = len(s_line_bytes) - len(s_line_bytes.lstrip())
        e_col = len(e_line_bytes.rstrip())
        if s_row == e_row and e_col <= s_col:
            e_col = s_col

        fn_types = FUNCTION_NODES.get(lang, ())
        container_types = CONTAINER_NODES.get(lang, ())
        best_fn = best_container = top_stmt = None

        cur = root.descendant_for_point_range((s_row, s_col), (e_row, e_col))
        while cur is not None:
            if best_fn is None and cur.type in fn_types:
                best_fn = cur
            if best_container is None and cur.type in container_types:
                best_container = cur
            if cur.parent is not None and cur.parent == root:
                top_stmt = cur
            cur = cur.parent

        if (chosen := best_fn or best_container) is not None:
            span_node = _expand_decorated_or_decl_wrapper(chosen, lang)
            symbol = _extract_symbol_name(chosen, best_container, source_bytes, lang)
            s_out = max(1, span_node.start_point[0] + 1)
            e_out = min(total_lines, span_node.end_point[0] + 1)
            if best_fn is None and (e_out - s_out) > 120:
                s_out = max(s_out, start_line - 15)
                e_out = min(e_out, end_line + 15)
            return CodeSpan(file=file_path, start=s_out, end=e_out, symbol=symbol)

        if top_stmt is not None:
            s_out = max(1, top_stmt.start_point[0] + 1)
            e_out = min(total_lines, top_stmt.end_point[0] + 1)
            if (e_out - s_out) <= 80:
                return CodeSpan(file=file_path, start=s_out, end=e_out, symbol="<module>")

        return self._fallback_window(file_path, start_line, end_line, total_lines)

    def _snap_yaml_blocks(
        self,
        file_path: str,
        source_bytes: bytes,
        hunks: list[tuple[int, int]],
        total_lines: int,
    ) -> list[CodeSpan]:
        """Snap YAML hunks to their enclosing top-level key section via PyYAML `compose_all`."""
        blocks: list[tuple[int, int, str]] = []
        try:
            for doc in yaml.compose_all(source_bytes.decode("utf-8", errors="replace")):
                if isinstance(doc, yaml.MappingNode):
                    for key_node, val_node in doc.value:
                        s = key_node.start_mark.line + 1
                        em = val_node.end_mark
                        e = em.line if em.column == 0 else em.line + 1
                        blocks.append((max(1, s), max(s, min(total_lines, e)), str(key_node.value)))
        except yaml.YAMLError:
            pass

        spans: list[CodeSpan] = []
        for s_line, e_line in hunks:
            if matched := next((b for b in blocks if b[0] <= s_line and b[1] >= e_line), None):
                if (matched[1] - matched[0]) <= 80:
                    spans.append(CodeSpan(file=file_path, start=matched[0], end=matched[1], symbol=matched[2]))
                else:
                    spans.append(
                        CodeSpan(
                            file=file_path,
                            start=max(matched[0], s_line - 10),
                            end=min(matched[1], e_line + 10),
                            symbol=matched[2],
                        )
                    )
            else:
                spans.append(self._fallback_window(file_path, s_line, e_line, total_lines))
        return spans

    @staticmethod
    def _fallback_window(file_path: str, start_line: int, end_line: int, total_lines: int) -> CodeSpan:
        return CodeSpan(file=file_path, start=max(1, start_line - 5), end=min(total_lines, end_line + 5), symbol="<module>")


def _expand_decorated_or_decl_wrapper(node: Any, lang: str) -> Any:
    parent = getattr(node, "parent", None)
    if parent is None:
        return node
    if lang == "python" and parent.type == "decorated_definition":
        return parent
    if lang in {"typescript", "tsx", "javascript"} and node.type == "arrow_function":
        if parent.type == "variable_declarator" and parent.parent is not None:
            return parent.parent
    return node


def _node_text(node: Any | None, source_bytes: bytes) -> str:
    if node is None:
        return ""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()


def _extract_node_name(node: Any, source_bytes: bytes) -> str:
    if (name_node := node.child_by_field_name("name")) is not None:
        return _node_text(name_node, source_bytes)

    declarator = node.child_by_field_name("declarator")
    while declarator is not None:
        inner = declarator.child_by_field_name("declarator")
        if inner is None:
            return _node_text(declarator, source_bytes).split("(", 1)[0].strip()
        declarator = inner

    if (type_node := node.child_by_field_name("type")) is not None:
        return _node_text(type_node, source_bytes)

    parent = getattr(node, "parent", None)
    if parent is not None and parent.type == "variable_declarator":
        return _node_text(parent.child_by_field_name("name"), source_bytes)
    return ""


def _extract_symbol_name(chosen: Any, container: Any | None, source_bytes: bytes, lang: str) -> str:
    chosen_name = _extract_node_name(chosen, source_bytes)
    if container is not None and container != chosen:
        if container_name := _extract_node_name(container, source_bytes):
            if chosen_name:
                sep = "::" if lang in {"cpp", "rust"} else "."
                return f"{container_name}{sep}{chosen_name}"
    return chosen_name or f"<{chosen.type}>"


def is_inline_test_span(span: CodeSpan, lang: str) -> bool:
    """Filter out inline unit-test spans (e.g. Rust `#[cfg(test)] mod tests { ... }`)."""
    if lang == "rust":
        sym = span.symbol.lower()
        return sym == "tests" or sym.startswith(("tests::", "test::"))
    return False


def merge_spans(spans: list[CodeSpan]) -> list[CodeSpan]:
    """Deduplicate and merge overlapping spans within the same file."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda sp: (sp.file, sp.start, sp.end, sp.symbol))
    merged: list[CodeSpan] = [ordered[0]]
    for sp in ordered[1:]:
        prev = merged[-1]
        if sp.file == prev.file and sp.start <= prev.end:
            sym = prev.symbol
            if (prev.symbol == "<module>" and sp.symbol != "<module>") or (
                sp.symbol != prev.symbol
                and sp.symbol != "<module>"
                and prev.symbol != "<module>"
                and (sp.end - sp.start) > (prev.end - prev.start)
            ):
                sym = sp.symbol
            merged[-1] = CodeSpan(file=prev.file, start=prev.start, end=max(prev.end, sp.end), symbol=sym)
        else:
            merged.append(sp)
    return merged
