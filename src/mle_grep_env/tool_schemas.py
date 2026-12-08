"""Multi-harness read-only tool schemas for cross-harness RL training.

Supports 7 authentic coding-agent harness profiles:
  1. `claude_code` : Grep / Glob / Read / SubmitSpans (`file_path`, `offset`/`limit`, `output_mode`)
  2. `codex`       : grep_files / list_dir / read_file / finish (`path`, `offset`/`limit`, `include`)
  3. `opencode`    : grep / glob / list / read / submit_results (`filePath`, `offset`/`limit`)
  4. `swe_grep`    : grep / glob_files / list_dir / read_file / submit_spans (`path`, `start_line`/`end_line`)
  5. `pi`          : grep / find / ls / read / submit_spans (`path`, `ignoreCase`, `literal`, `limit`)
  6. `hermes`      : search_files (`target: "content"|"files"`) / list_dir / read_file / submit_answer
  7. `deepseek`    : grep / glob / read_file / submit_spans (`output_mode`, `-i`, `limit`)
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

from mle_grep_env.utils import normalize_rel_path, parse_confidence

NUM_SYSTEM_PROMPT_VARIANTS = 6


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _opt_int(val: Any, min_val: int, err_msg: str) -> tuple[int | None, str | None]:
    if val is None:
        return None, None
    if not _is_strict_int(val) or val < min_val:
        return None, err_msg
    return val, None


def _make_call(op: str, norm: dict[str, Any], sig_payload: dict[str, Any] | None = None) -> tuple[CanonicalCall, None]:
    sig = f"{op}:{json.dumps(norm if sig_payload is None else sig_payload, sort_keys=True)}"
    return CanonicalCall(op=op, args=norm, canonical_signature=sig), None


@dataclass(frozen=True)
class CanonicalCall:
    """Normalized internal representation of any harness tool call."""

    op: str  # "grep" | "glob" | "list_dir" | "read_file" | "submit"
    args: dict[str, Any]
    canonical_signature: str


@dataclass(frozen=True)
class HarnessProfile:
    name: str
    description: str
    submit_tool_name: str
    openai_tools: tuple[dict[str, Any], ...]
    tool_map: dict[str, str]  # harness tool name -> canonical op

    def build_system_prompt(
        self,
        max_turns: int = 5,
        max_parallel_calls: int = 8,
        max_total_calls: int | None = None,
        prompt_variant: int = 0,
        stage3: bool = False,
        max_submit_files: int | None = None,
    ) -> str:
        """System prompt for this harness.

        `stage3=True` gives the Stage 3 prompt: the base prompt plus read-before-submit and abstention rules.
        Otherwise `prompt_variant` picks one of `NUM_SYSTEM_PROMPT_VARIANTS` phrasings (teacher rollouts).
        """
        tool_names = ", ".join(t["function"]["name"] for t in self.openai_tools)
        explore_turns = max(1, max_turns - 1)
        sub = self.submit_tool_name
        search_tools = [n for n, op in self.tool_map.items() if op in ("grep", "glob", "list_dir", "search_files")]
        read_tools = [n for n, op in self.tool_map.items() if op == "read_file"]
        search_str = "/".join(search_tools) if search_tools else "search"
        read_str = read_tools[0] if read_tools else "read"
        v = 0 if stage3 else int(prompt_variant) % NUM_SYSTEM_PROMPT_VARIANTS
        lo_par, hi_par = min(3, max_parallel_calls), min(6, max_parallel_calls)
        batch_rng = f"{lo_par}-{hi_par}" if lo_par < hi_par else str(hi_par)

        if v == 1:
            cap_str = f" Max {max_total_calls} total tool calls (incl. `{sub}`)." if max_total_calls is not None else ""
            par_str = (
                "1 call/turn."
                if max_parallel_calls == 1
                else f"ALWAYS emit {batch_rng} parallel tool calls per exploration turn (up to {max_parallel_calls}/turn; never waste a turn on 1 call)."
            )
            return (
                f"Role: fast parallel read-only codebase search subagent. Find exact production source files & 1-indexed inclusive line ranges.\n"
                f"Tools: {tool_names}.\n"
                f"Budget: <= {max_turns} turns total (incl. `{sub}`). {par_str}{cap_str}\n"
                f"Rules:\n"
                f"- Always emit tool calls (no prose-only replies); ONLY invoke tools from [{tool_names}].\n"
                f"- Turn 1: fire parallel `{search_str}` calls using short code identifiers/regexes (e.g. snake_case symbols, not English phrases or `--cli-flags`).\n"
                f"- Turn 2+: for large files, grep inside the file first for exact line numbers before batching parallel `{read_str}` calls (avoid blind offset=1 or duplicate reads).\n"
                f"- Exclude unit tests under `tests/` and docs unless asked; use remaining turns to verify ALL relevant files and complete enclosing functions/blocks before calling `{sub}`."
            )
        if v == 2:
            cap_tag = f"\n  <max_total_calls>{max_total_calls}</max_total_calls>" if max_total_calls is not None else ""
            par_tag = (
                "1 tool call per turn"
                if max_parallel_calls == 1
                else f"REQUIRED: batch {batch_rng} parallel tool calls in a single response on every exploration turn (up to {max_parallel_calls}/turn)"
            )
            return (
                "<role>\n"
                "You are a fast, parallel read-only code navigation assistant. Pinpoint the exact production source code locations "
                "needed to address the user's question or task.\n"
                "</role>\n"
                "<constraints>\n"
                f"  <tools>{tool_names}</tools>\n"
                f"  <turn_limit>{max_turns} turns max (must call `{sub}` on or before turn {max_turns})</turn_limit>\n"
                f"  <parallelism>{par_tag}</parallelism>{cap_tag}\n"
                "  <no_prose>Every response must invoke at least one valid tool from the list above; plain-text answers receive 0 score.</no_prose>\n"
                "</constraints>\n"
                "<guidelines>\n"
                f"- Do NOT explore one call at a time: issue parallel `{search_str}` calls with short code identifiers/snake_case symbols (not English phrases or `--flags`) on turn 1.\n"
                f"- On large files, search inside the file first to find exact line numbers, then batch parallel `{read_str}` calls (never read blindly from line 1 or repeat identical calls).\n"
                f"- Trace callers/implementations across all relevant production files (exclude `tests/` and docs unless asked), then call `{sub}` with complete, verified 1-indexed inclusive `spans` (`file`, `start`, `end`).\n"
                "</guidelines>"
            )
        if v == 3:
            cap_note = f" You also have a hard cap of {max_total_calls} total tool calls across the session." if max_total_calls is not None else ""
            par_note = (
                "You can make 1 tool call each turn."
                if max_parallel_calls == 1
                else (
                    f"IMPORTANT: Because turns are scarce, ALWAYS batch {batch_rng} parallel tool calls "
                    f"in every exploration turn (up to {max_parallel_calls}/turn) — e.g. run multiple `{search_str}` "
                    f"lookups together first, then call `{read_str}` on several candidate files in parallel on the next turn."
                )
            )
            return (
                "Help locate the exact source code responsible for the user's request. You have read-only access to the repository "
                f"via: {tool_names}.\n\n"
                f"You have at most {max_turns} turns total, and your final turn must call `{sub}` (so at most {explore_turns} turns to search and read). "
                f"{par_note}{cap_note}\n\n"
                "Always respond with valid tool calls from the list above rather than plain text. Use short symbol/identifier regexes (snake_case rather than English phrases or `--flags`), "
                "grep inside large files before reading instead of guessing offsets or repeating reads, skip `tests/` unit-test files and docs unless requested, "
                f"and use your turns to trace all relevant production files and submit complete enclosing function/block `spans` (`file`, `start`, `end`, 1-indexed inclusive) via `{sub}`."
            )
        if v == 4:
            cap_line = f"4. Total tool-call limit: {max_total_calls} calls (including `{sub}`).\n" if max_total_calls is not None else ""
            par_line = (
                "single-call turns only"
                if max_parallel_calls == 1
                else f"emit {batch_rng} parallel read-only calls per exploration turn (max {max_parallel_calls}/turn; avoid serial 1-call turns)"
            )
            return (
                f"Task: High-precision parallel code localization (read-only). Identify all relevant production source files and line spans answering the query.\n\n"
                f"1. Tools available: {tool_names}.\n"
                f"2. Turn limit: {max_turns} turns maximum including final `{sub}`.\n"
                f"3. Parallel batching: {par_line}.\n"
                f"{cap_line}"
                f"5. Output contract: valid tool calls from [{tool_names}] only — never respond with text alone.\n"
                f"6. Workflow: launch parallel `{search_str}` queries using short code identifiers/snake_case symbols (not English sentences or `--flags`), grep inside large files to pinpoint line numbers, then batch parallel `{read_str}` calls (avoid blind offset=1 or duplicate calls).\n"
                f"7. Completeness & precision: omit `tests/` unit tests and docs unless explicitly asked; verify all relevant files and submit complete enclosing functions/blocks via `{sub}`."
            )
        if v == 5:
            cap_clause = f", {max_total_calls} total calls max" if max_total_calls is not None else ""
            par_clause = (
                "1 call/turn"
                if max_parallel_calls == 1
                else f"ALWAYS batch {batch_rng} parallel calls per exploration turn (up to {max_parallel_calls}/turn)"
            )
            return (
                f"Locate the exact production source code for the request using parallel read-only tools ({tool_names}).\n"
                f"Limits: {max_turns} turns max (final call must be `{sub}`), {par_clause}{cap_clause}.\n"
                f"Workflow: NEVER waste an exploration turn on a single tool call — fire several complementary `{search_str}` calls with short code identifiers/snake_case symbols (not English phrases or `--flags`) in one turn, "
                f"grep inside large files to get exact lines instead of blind offset=1 reads, batch parallel `{read_str}` calls across all candidates without duplicates, "
                f"trace related callers/implementations while turns remain, then call `{sub}` with complete enclosing production `spans` (`file`, `start`, `end`, 1-indexed inclusive). "
                "Only use the listed tools, never emit prose-only turns, do not guess unread paths/lines, and skip `tests/` and docs unless requested."
            )

        timeout_str = "0 score"
        parallel_line = (
            "- Concurrency: at most 1 tool call per turn.\n"
            if max_parallel_calls == 1
            else (
                f"- Parallel batching (CRITICAL): emit {batch_rng} parallel tool calls in a single response "
                f"on EVERY exploration turn (up to {max_parallel_calls} parallel tool calls per turn). Do NOT search one call at a time — e.g., run "
                f"multiple complementary `{search_str}` calls together on turn 1, then batch parallel `{read_str}` calls on turn 2.\n"
            )
        )
        total_calls_line = (
            f"- Hard tool-call cap: at most {max_total_calls} total tool calls across the entire episode INCLUDING `{sub}` "
            f"(exhausting {max_total_calls} calls without submitting ends the episode immediately with {timeout_str}).\n"
            if max_total_calls is not None
            else ""
        )
        stage3_block = ""
        if stage3:
            max_f_clause = f" (at most {max_submit_files} unique files)" if max_submit_files is not None else ""
            stage3_block = (
                f"\n- Read-before-submit: ONLY line ranges covered by `{read_str}` output returned on an EARLIER turn receive credit (unread spans hurt precision{max_f_clause}). "
                f"If `{search_str}` returns candidate hits, inspect them with `{read_str}` before submitting or ruling them out.\n"
                f"- Absent / unanswerable queries: if after searching and inspecting candidates the specifically requested feature, flag, symbol, or behavior does NOT exist in this repository"
                f"—even if you found a surrounding module, caller, TODO/stub, or alternative—do NOT substitute those files; call `{sub}(spans=[])`."
            )
        return (
            "You are a fast, parallel read-only code localization agent. Your job is to locate the exact "
            "production source files and line ranges relevant to the user's query.\n\n"
            f"Available tools ({self.name} harness): {tool_names}.\n"
            f"- Hard turn budget: at most {max_turns} total turns INCLUDING your final `{sub}` call "
            f"(at most {explore_turns} exploration turns; calling a search/read tool on turn {max_turns} ends the episode immediately with {timeout_str}).\n"
            f"{parallel_line}"
            f"{total_calls_line}"
            "- Tool-only responses: EVERY turn MUST include at least one tool call. NEVER reply with plain text alone (prose answers are not graded).\n"
            "- Search strategy: grep for short code identifiers / snake_case symbols / regexes (NOT multi-word English phrases or `--cli-flags`); narrow broad searches with path/glob filters. On large files, grep inside the file first to get exact line numbers before calling `"
            + read_str
            + "` (never read blindly from line 1, guess offsets, or repeat identical calls).\n"
            "- Thoroughness: do NOT stop after finding only the first partial match if turns remain — trace callers/implementations to cover ALL relevant production files and verify exact lines before submitting.\n"
            f"- Submission: when ready (on or before turn {max_turns}), call `{sub}` with complete, verified enclosing "
            "production source `spans` (`file`, `start`, `end` — 1-indexed inclusive line numbers; exclude unit tests under `tests/`, docs, and benchmarks unless explicitly requested)."
            + stage3_block
        )

    def normalize_call(
        self,
        tool_name: str,
        raw_arguments: Any,
        *,
        max_submit_files: int | None = None,
    ) -> tuple[CanonicalCall | None, str | None]:
        """Validate & normalize a harness-specific tool call into a `CanonicalCall`."""
        op = self.tool_map.get(tool_name)
        if op is None:
            return None, f"Unknown tool '{tool_name}' for harness profile '{self.name}'"

        if isinstance(raw_arguments, str):
            try:
                args = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                return None, f"Malformed JSON arguments for '{tool_name}': {exc}"
        elif isinstance(raw_arguments, dict):
            args = dict(raw_arguments)
        else:
            return None, f"Arguments for '{tool_name}' must be a JSON object"
        if not isinstance(args, dict):
            return None, f"Arguments for '{tool_name}' must decode to a JSON object"

        if op == "submit":
            return self._norm_submit(args, max_submit_files=max_submit_files)
        handlers = {
            "grep": self._norm_grep,
            "search_files": self._norm_search_files,
            "glob": self._norm_glob,
            "list_dir": self._norm_list_dir,
            "read_file": self._norm_read_file,
        }
        handler = handlers.get(op)
        return handler(args) if handler else (None, f"Unsupported canonical op: {op}")

    def _norm_search_files(self, args: dict[str, Any]) -> tuple[CanonicalCall | None, str | None]:
        target = args.get("target", "content")
        if target not in {"content", "files"}:
            return None, f"search_files 'target' must be 'content' or 'files', got {target!r}"
        if target == "files":
            return self._norm_glob(args)
        grep_args = dict(args)
        if "file_glob" in grep_args and "glob" not in grep_args:
            grep_args["glob"] = grep_args["file_glob"]
        return self._norm_grep(grep_args)

    def _norm_grep(self, args: dict[str, Any]) -> tuple[CanonicalCall | None, str | None]:
        pattern = args.get("pattern") if "pattern" in args else args.get("query")
        if not isinstance(pattern, str) or not pattern.strip():
            return None, "grep requires non-empty string 'pattern'"
        path = args.get("path") or "."
        if not isinstance(path, str):
            return None, "grep 'path' must be a string"
        glob_filter = args.get("glob") or args.get("include") or args.get("file_glob")
        if glob_filter is not None and not isinstance(glob_filter, str):
            return None, "grep glob/include filter must be a string"
        output_mode = args.get("output_mode") or ("files_with_matches" if self.name == "claude_code" else "content")
        if output_mode not in {"content", "files_with_matches", "count"}:
            return None, f"Invalid output_mode: {output_mode!r}"
        head_limit, err = _opt_int(
            args.get("head_limit", args.get("limit")), 1, "grep head_limit/limit must be a positive integer"
        )
        if err:
            return None, err
        return _make_call(
            "grep",
            {
                "pattern": pattern,
                "path": path.strip() or ".",
                "glob": glob_filter.strip() if isinstance(glob_filter, str) and glob_filter.strip() else None,
                "output_mode": output_mode,
                "case_insensitive": bool(args.get("case_insensitive", args.get("ignoreCase", args.get("-i", False)))),
                "literal": bool(args.get("literal", False)),
                "head_limit": head_limit,
            },
        )

    def _norm_glob(self, args: dict[str, Any]) -> tuple[CanonicalCall | None, str | None]:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            return None, "glob requires non-empty string 'pattern'"
        path = args.get("path") or "."
        if not isinstance(path, str):
            return None, "glob 'path' must be a string"
        limit, err = _opt_int(args.get("limit"), 1, "glob/find 'limit' must be a positive integer")
        if err:
            return None, err
        return _make_call("glob", {"pattern": pattern.strip(), "path": path.strip() or ".", "limit": limit})

    def _norm_list_dir(self, args: dict[str, Any]) -> tuple[CanonicalCall | None, str | None]:
        path = args.get("path") or "."
        if not isinstance(path, str):
            return None, "list_dir 'path' must be a string"
        max_depth, err = _opt_int(args.get("max_depth"), 1, "list_dir 'max_depth' must be an integer >= 1")
        if err:
            return None, err
        if max_depth is None:
            max_depth = 3 if bool(args.get("recursive", False)) else 1
        limit, err = _opt_int(args.get("limit"), 1, "ls/list_dir 'limit' must be a positive integer")
        if err:
            return None, err
        return _make_call("list_dir", {"path": path.strip() or ".", "max_depth": min(max_depth, 5), "limit": limit})

    def _norm_read_file(self, args: dict[str, Any]) -> tuple[CanonicalCall | None, str | None]:
        expected_key = {"claude_code": "file_path", "opencode": "filePath"}.get(self.name, "path")
        fpath = args.get(expected_key)
        if not isinstance(fpath, str) or not fpath.strip():
            return None, f"read tool for '{self.name}' requires non-empty string '{expected_key}'"

        is_range = self.name == "swe_grep"
        allowed = {expected_key, *({"start_line", "end_line"} if is_range else {"offset", "limit"})}
        if extra := set(args) - allowed:
            return None, f"Unknown parameter(s) {sorted(extra)} for read tool in '{self.name}' harness; use {sorted(allowed)}"

        if is_range:
            start_raw, err = _opt_int(args.get("start_line", 1), 0, "read_file 'start_line' must be an integer >= 1")
            if err or start_raw is None:
                return None, err or "read_file 'start_line' must be an integer >= 1"
            start_line = max(1, start_raw)
            end_line, err = _opt_int(args.get("end_line"), start_line, "read_file 'end_line' must be an integer >= start_line")
            if err:
                return None, err
            limit = (end_line - start_line + 1) if end_line is not None else 65
        else:
            offset_raw, err = _opt_int(args.get("offset", 1), 0, "read tool 'offset' must be an integer >= 1")
            if err or offset_raw is None:
                return None, err or "read tool 'offset' must be an integer >= 1"
            limit_raw, err = _opt_int(args.get("limit", 65), 1, "read tool 'limit' must be an integer >= 1")
            if err or limit_raw is None:
                return None, err or "read tool 'limit' must be an integer >= 1"
            start_line, limit = max(1, offset_raw), limit_raw

        return _make_call("read_file", {"path": fpath.strip(), "start_line": start_line, "limit": min(limit, 65)})

    def get_openai_tools(self, stage3: bool = False) -> list[dict[str, Any]]:
        """OpenAI tool schemas; `stage3=True` adds abstention guidance to the submit tool's description."""
        tools = copy.deepcopy(list(self.openai_tools))
        if stage3:
            for t in tools:
                fn = t.get("function", {})
                if fn.get("name") == self.submit_tool_name:
                    fn["description"] = (
                        "Submit the final read-verified production source spans, or `spans=[]` if the "
                        "specifically requested feature, flag, symbol, or behavior does not exist in this repository."
                    )
        return tools

    def _norm_submit(
        self,
        args: dict[str, Any],
        *,
        max_submit_files: int | None = None,
    ) -> tuple[CanonicalCall | None, str | None]:
        spans = args.get("spans")
        if not isinstance(spans, list):
            return None, f"{self.submit_tool_name} requires a 'spans' list"
        cleaned: list[dict[str, Any]] = []
        for item in spans:
            if not isinstance(item, dict):
                return None, "Each span must be an object with 'file', 'start', 'end'"
            f = item.get("file") or item.get("path")
            s = item.get("start") if "start" in item else item.get("start_line")
            e = item.get("end") if "end" in item else item.get("end_line")
            if not isinstance(f, str) or not f.strip():
                return None, "Each span requires a non-empty string 'file'"
            if not _is_strict_int(s) or not _is_strict_int(e) or s < 1 or e < s:
                return None, f"Invalid line range for span {f}: start={s!r}, end={e!r}"
            p_norm = normalize_rel_path(f, reject_escape=True)
            if not p_norm:
                return None, "Each span requires a valid non-empty relative 'file'"
            cleaned.append({"file": p_norm, "start": s, "end": e})

        if max_submit_files is not None:
            unique_files = {sp["file"] for sp in cleaned}
            if len(unique_files) > max_submit_files:
                return None, f"{self.submit_tool_name} exceeds max {max_submit_files} unique files (got {len(unique_files)})"

        norm: dict[str, Any] = {"spans": cleaned}
        # Optional extras some models add; an unparseable confidence is rejected like any malformed argument.
        if "confidence" in args and args["confidence"] is not None:
            c_val = parse_confidence(args["confidence"])
            if c_val is None:
                return None, f"{self.submit_tool_name} 'confidence' must be a finite number in [0.0, 1.0]"
            norm["confidence"] = c_val
        if "note" in args and args["note"] is not None:
            norm["note"] = str(args["note"]).strip()
        return _make_call("submit", norm, sig_payload={"spans": cleaned})


def _prop(typ: str, desc: str, **extra: Any) -> dict[str, Any]:
    return {"type": typ, "description": desc, **extra}


def _fn_schema(name: str, desc: str, properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    params: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        params["required"] = list(required)
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


def _submit_tool_schema(name: str, description: str) -> dict[str, Any]:
    return _fn_schema(
        name,
        description,
        {
            "spans": {
                "type": "array",
                "description": "Relevant production source code spans (1-indexed inclusive lines).",
                "items": {
                    "type": "object",
                    "properties": {
                        "file": _prop("string", "Repo-relative file path"),
                        "start": _prop("integer", "1-indexed start line"),
                        "end": _prop("integer", "1-indexed end line (inclusive)"),
                    },
                    "required": ["file", "start", "end"],
                },
            }
        },
        ("spans",),
    )


CLAUDE_CODE_PROFILE = HarnessProfile(
    name="claude_code",
    description="Claude Code style (Grep, Glob, Read, SubmitSpans)",
    submit_tool_name="SubmitSpans",
    tool_map={"Grep": "grep", "Glob": "glob", "Read": "read_file", "SubmitSpans": "submit"},
    openai_tools=(
        _fn_schema(
            "Grep",
            "Search file contents with regex powered by ripgrep.",
            {
                "pattern": _prop("string", "Regex pattern to search for"),
                "path": _prop("string", "Directory or file path to search in"),
                "glob": _prop("string", "Glob filter (e.g. '*.py', '*.rs')"),
                "output_mode": _prop(
                    "string",
                    "Output format (default: files_with_matches)",
                    enum=["files_with_matches", "content", "count"],
                ),
                "-i": _prop("boolean", "Case-insensitive search"),
                "head_limit": _prop("integer", "Max output lines/entries"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "Glob",
            "Fast file path discovery via glob patterns (e.g. '**/*.py').",
            {
                "pattern": _prop("string", "Glob pattern to match files"),
                "path": _prop("string", "Optional directory scope"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "Read",
            "Read lines from a file with 1-indexed line numbers.",
            {
                "file_path": _prop("string", "Repo-relative path to read"),
                "offset": _prop("integer", "1-indexed starting line number (default: 1)"),
                "limit": _prop("integer", "Maximum number of lines to return (default: 65)"),
            },
            ("file_path",),
        ),
        _submit_tool_schema("SubmitSpans", "Submit the final localized files and line ranges."),
    ),
)

CODEX_PROFILE = HarnessProfile(
    name="codex",
    description="OpenAI Codex CLI style (grep_files, list_dir, read_file, finish)",
    submit_tool_name="finish",
    tool_map={"grep_files": "grep", "list_dir": "list_dir", "read_file": "read_file", "finish": "submit"},
    openai_tools=(
        _fn_schema(
            "grep_files",
            "Search repository files for a regex pattern and return matching lines.",
            {
                "pattern": _prop("string", "Regex or literal string pattern"),
                "path": _prop("string", "Directory or file path scope"),
                "include": _prop("string", "Glob filter for filenames (e.g. '*.cpp')"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "list_dir",
            "List files and directories under a given path.",
            {
                "path": _prop("string", "Directory path (default: '.')"),
                "recursive": _prop("boolean", "Recurse into subdirectories"),
                "max_depth": _prop("integer", "Max traversal depth (1-5)"),
            },
        ),
        _fn_schema(
            "read_file",
            "Read a slice of lines from a repository file.",
            {
                "path": _prop("string", "Repo-relative file path"),
                "offset": _prop("integer", "1-indexed start line (default: 1)"),
                "limit": _prop("integer", "Max lines to read (default: 65)"),
            },
            ("path",),
        ),
        _submit_tool_schema("finish", "Finish search and submit the localized code spans."),
    ),
)

OPENCODE_PROFILE = HarnessProfile(
    name="opencode",
    description="OpenCode style (grep, glob, list, read, submit_results)",
    submit_tool_name="submit_results",
    tool_map={"grep": "grep", "glob": "glob", "list": "list_dir", "read": "read_file", "submit_results": "submit"},
    openai_tools=(
        _fn_schema(
            "grep",
            "Search file contents across the repository using regex.",
            {
                "pattern": _prop("string", "Regex pattern to match"),
                "path": _prop("string", "Optional directory or file path"),
                "include": _prop("string", "Optional file glob filter"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "glob",
            "Find files matching a glob pattern.",
            {
                "pattern": _prop("string", "Glob pattern (e.g. '**/*.go')"),
                "path": _prop("string", "Optional base directory"),
            },
            ("pattern",),
        ),
        _fn_schema("list", "List contents of a directory.", {"path": _prop("string", "Directory path to list (default: '.')")}),
        _fn_schema(
            "read",
            "Read a file with line numbers and optional pagination.",
            {
                "filePath": _prop("string", "Repo-relative file path"),
                "offset": _prop("integer", "1-indexed start line (default: 1)"),
                "limit": _prop("integer", "Max lines to read (default: 65)"),
            },
            ("filePath",),
        ),
        _submit_tool_schema("submit_results", "Submit the final localized file spans."),
    ),
)

SWE_GREP_PROFILE = HarnessProfile(
    name="swe_grep",
    description="SWE-grep / WarpGrep style (grep, glob_files, list_dir, read_file, submit_spans)",
    submit_tool_name="submit_spans",
    tool_map={"grep": "grep", "glob_files": "glob", "list_dir": "list_dir", "read_file": "read_file", "submit_spans": "submit"},
    openai_tools=(
        _fn_schema(
            "grep",
            "Regex content search across source files.",
            {
                "pattern": _prop("string", "Regex pattern"),
                "path": _prop("string", "Subdirectory or file to search"),
                "glob": _prop("string", "Filename glob filter (e.g. '*.py')"),
                "case_insensitive": _prop("boolean", "Ignore case"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "glob_files",
            "Find files matching a glob pattern.",
            {
                "pattern": _prop("string", "Glob pattern (e.g. '**/*scheduler*.py')"),
                "path": _prop("string", "Directory scope"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "list_dir",
            "Inspect directory layout.",
            {
                "path": _prop("string", "Directory path (default: '.')"),
                "max_depth": _prop("integer", "Traversal depth (1-5)"),
            },
        ),
        _fn_schema(
            "read_file",
            "Read an explicit 1-indexed inclusive line range from a file.",
            {
                "path": _prop("string", "Repo-relative file path"),
                "start_line": _prop("integer", "1-indexed start line (default: 1)"),
                "end_line": _prop("integer", "1-indexed inclusive end line"),
            },
            ("path",),
        ),
        _submit_tool_schema("submit_spans", "Submit final localized file paths and line ranges."),
    ),
)

PI_PROFILE = HarnessProfile(
    name="pi",
    description="Pi coding agent style (grep, find, ls, read, submit_spans)",
    submit_tool_name="submit_spans",
    tool_map={"grep": "grep", "find": "glob", "ls": "list_dir", "read": "read_file", "submit_spans": "submit"},
    openai_tools=(
        _fn_schema(
            "grep",
            "Search file contents for a regex or literal string pattern.",
            {
                "pattern": _prop("string", "Regex or literal search pattern"),
                "path": _prop("string", "Directory or file path to search (default: '.')"),
                "glob": _prop("string", "Optional filename glob filter (e.g. '*.py')"),
                "ignoreCase": _prop("boolean", "Case-insensitive search"),
                "literal": _prop("boolean", "Treat pattern as a literal string rather than regex"),
                "limit": _prop("integer", "Maximum number of matching lines to return"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "find",
            "Find files matching a glob pattern.",
            {
                "pattern": _prop("string", "Glob pattern (e.g. '**/*.rs')"),
                "path": _prop("string", "Base directory to search from (default: '.')"),
                "limit": _prop("integer", "Max results to return"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "ls",
            "List entries in a directory.",
            {
                "path": _prop("string", "Directory path (default: '.')"),
                "limit": _prop("integer", "Max entries to return"),
            },
        ),
        _fn_schema(
            "read",
            "Read a slice of lines from a file.",
            {
                "path": _prop("string", "Repo-relative file path"),
                "offset": _prop("integer", "1-indexed start line (default: 1)"),
                "limit": _prop("integer", "Max lines to read (default: 65)"),
            },
            ("path",),
        ),
        _submit_tool_schema("submit_spans", "Submit the final localized files and line ranges."),
    ),
)

HERMES_PROFILE = HarnessProfile(
    name="hermes",
    description="NousResearch Hermes Agent style (search_files, list_dir, read_file, submit_answer)",
    submit_tool_name="submit_answer",
    tool_map={"search_files": "search_files", "list_dir": "list_dir", "read_file": "read_file", "submit_answer": "submit"},
    openai_tools=(
        _fn_schema(
            "search_files",
            "Unified workspace search for either file contents ('content') or file paths ('files').",
            {
                "pattern": _prop("string", "Regex pattern (for content) or glob pattern (for files)"),
                "target": _prop(
                    "string",
                    "Search inside file contents ('content') or match file paths ('files')",
                    enum=["content", "files"],
                ),
                "path": _prop("string", "Optional directory scope (default: '.')"),
                "file_glob": _prop("string", "Optional filename filter when target='content'"),
            },
            ("pattern", "target"),
        ),
        _fn_schema(
            "list_dir",
            "Enumerate files and subdirectories in a directory.",
            {
                "path": _prop("string", "Directory path (default: '.')"),
                "max_depth": _prop("integer", "Max traversal depth (1-5)"),
            },
        ),
        _fn_schema(
            "read_file",
            "Read lines from a file with 1-indexed line numbers.",
            {
                "path": _prop("string", "Repo-relative file path"),
                "offset": _prop("integer", "1-indexed start line (default: 1)"),
                "limit": _prop("integer", "Max lines to return (default: 65)"),
            },
            ("path",),
        ),
        _submit_tool_schema("submit_answer", "Submit final localized file spans."),
    ),
)

DEEPSEEK_PROFILE = HarnessProfile(
    name="deepseek",
    description="DeepSeek Harness (dsh) style (grep, glob, read_file, submit_spans)",
    submit_tool_name="submit_spans",
    tool_map={"grep": "grep", "glob": "glob", "read_file": "read_file", "submit_spans": "submit"},
    openai_tools=(
        _fn_schema(
            "grep",
            "Search file contents across the workspace using ripgrep.",
            {
                "pattern": _prop("string", "Regex pattern to match"),
                "path": _prop("string", "Optional directory or file scope"),
                "glob": _prop("string", "Optional filename glob filter (e.g. '*.py')"),
                "output_mode": _prop(
                    "string",
                    "Output format (default: content)",
                    enum=["content", "files_with_matches", "count"],
                ),
                "-i": _prop("boolean", "Case-insensitive search"),
                "limit": _prop("integer", "Max matching lines to return"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "glob",
            "Match workspace file paths using glob patterns.",
            {
                "pattern": _prop("string", "Glob pattern (e.g. '**/*.cpp')"),
                "path": _prop("string", "Optional directory scope"),
            },
            ("pattern",),
        ),
        _fn_schema(
            "read_file",
            "Read a file from disk with optional line pagination.",
            {
                "path": _prop("string", "Workspace-relative file path"),
                "offset": _prop("integer", "1-indexed start line (default: 1)"),
                "limit": _prop("integer", "Maximum lines to read (default: 65)"),
            },
            ("path",),
        ),
        _submit_tool_schema("submit_spans", "Submit the final localized file paths and line ranges."),
    ),
)

PROFILES: dict[str, HarnessProfile] = {
    p.name: p
    for p in (
        CLAUDE_CODE_PROFILE,
        CODEX_PROFILE,
        OPENCODE_PROFILE,
        SWE_GREP_PROFILE,
        PI_PROFILE,
        HERMES_PROFILE,
        DEEPSEEK_PROFILE,
    )
}


def get_profile(name: str) -> HarnessProfile:
    if name not in PROFILES:
        raise ValueError(f"Unknown harness profile {name!r}. Valid profiles: {sorted(PROFILES)}")
    return PROFILES[name]
