"""Tests for all 4 harness tool-schema profiles and path-jailed read-only tool execution."""

from pathlib import Path

from mle_grep_env.tool_schemas import PROFILES, get_profile
from mle_grep_env.tools import ReadOnlyToolExecutor


def test_all_four_harness_profiles_normalize_correctly():
    # 1. Claude Code: PascalCase Read(file_path, offset, limit) & Grep(output_mode)
    cc = get_profile("claude_code")
    c_read, err = cc.normalize_call("Read", {"file_path": "pkg/engine.py", "offset": 10, "limit": 25})
    assert err is None and c_read is not None
    assert c_read.op == "read_file" and c_read.args == {"path": "pkg/engine.py", "start_line": 10, "limit": 25}
    # Wrong path key rejected cleanly
    bad, err = cc.normalize_call("Read", {"path": "pkg/engine.py"})
    assert bad is None and err is not None

    # 2. Codex: grep_files(include), list_dir(recursive), read_file(path, offset, limit), finish
    cx = get_profile("codex")
    c_grep, err = cx.normalize_call("grep_files", {"pattern": "Scheduler", "include": "*.py"})
    assert err is None and c_grep is not None and c_grep.args["glob"] == "*.py"
    c_ls, err = cx.normalize_call("list_dir", {"path": ".", "recursive": True})
    assert err is None and c_ls is not None and c_ls.args["max_depth"] == 3

    # 3. OpenCode: read(filePath, offset, limit), glob, list, submit_results
    oc = get_profile("opencode")
    c_oc, err = oc.normalize_call("read", {"filePath": "src/main.rs", "offset": 5, "limit": 40})
    assert err is None and c_oc is not None and c_oc.args == {"path": "src/main.rs", "start_line": 5, "limit": 40}

    # 4. SWE-grep: read_file(path, start_line, end_line), submit_spans
    sg = get_profile("swe_grep")
    c_sg, err = sg.normalize_call("read_file", {"path": "pkg/engine.py", "start_line": 10, "end_line": 29})
    assert err is None and c_sg is not None and c_sg.args == {"path": "pkg/engine.py", "start_line": 10, "limit": 20}

    # 5. Pi coding agent: grep(ignoreCase, literal, limit), find, ls, read(path, offset, limit)
    pi = get_profile("pi")
    c_pi_g, err = pi.normalize_call("grep", {"pattern": "a[0]", "ignoreCase": True, "literal": True, "limit": 20})
    assert err is None and c_pi_g is not None
    assert c_pi_g.args["case_insensitive"] is True and c_pi_g.args["literal"] is True and c_pi_g.args["head_limit"] == 20
    c_pi_f, err = pi.normalize_call("find", {"pattern": "**/*.rs", "limit": 10})
    assert err is None and c_pi_f is not None and c_pi_f.op == "glob" and c_pi_f.args["limit"] == 10
    c_pi_ls, err = pi.normalize_call("ls", {"path": "src", "limit": 30})
    assert err is None and c_pi_ls is not None and c_pi_ls.op == "list_dir" and c_pi_ls.args["limit"] == 30

    # 6. Hermes Agent: unified search_files(target="content" | "files") + submit_answer
    hm = get_profile("hermes")
    c_hm_c, err = hm.normalize_call("search_files", {"pattern": "Scheduler", "target": "content", "file_glob": "*.py"})
    assert err is None and c_hm_c is not None and c_hm_c.op == "grep" and c_hm_c.args["glob"] == "*.py"
    c_hm_f, err = hm.normalize_call("search_files", {"pattern": "**/*.yaml", "target": "files"})
    assert err is None and c_hm_f is not None and c_hm_f.op == "glob"

    # 7. DeepSeek Harness (dsh): grep(output_mode, -i, limit), glob, read_file
    ds = get_profile("deepseek")
    c_ds_g, err = ds.normalize_call("grep", {"pattern": "attention", "output_mode": "count", "-i": True, "limit": 15})
    assert err is None and c_ds_g is not None
    assert c_ds_g.args["output_mode"] == "count" and c_ds_g.args["case_insensitive"] is True

    # Every profile produces valid OpenAI function tool specs
    assert len(PROFILES) == 7
    for p in PROFILES.values():
        assert len(p.openai_tools) >= 4
        assert p.submit_tool_name in p.tool_map


def test_read_only_executor_and_path_jail(tmp_path: Path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "engine.py").write_text(
        "class Engine:\n    def step(self):\n        return 42\n", encoding="utf-8"
    )
    (tmp_path / "pkg" / "config.yaml").write_text("replicas: 2\n", encoding="utf-8")

    ex = ReadOnlyToolExecutor(tmp_path)
    sg = get_profile("swe_grep")

    c_grep, _ = sg.normalize_call("grep", {"pattern": "def step", "glob": "*.py"})
    res_grep = ex.execute(c_grep)
    assert not res_grep.is_error
    assert "pkg/engine.py:2:" in res_grep.output

    c_glob, _ = sg.normalize_call("glob_files", {"pattern": "**/*.yaml"})
    res_glob = ex.execute(c_glob)
    assert "pkg/config.yaml" in res_glob.output

    c_read, _ = sg.normalize_call("read_file", {"path": "pkg/engine.py", "start_line": 1, "end_line": 3})
    res_read = ex.execute(c_read)
    assert res_read.read_span is not None
    assert res_read.read_span.file == "pkg/engine.py"
    assert res_read.read_span.start == 1 and res_read.read_span.end == 3
    assert "    2 |     def step(self):" in res_read.output

    # Path traversal outside repo root MUST be blocked
    c_escape, _ = sg.normalize_call("read_file", {"path": "../../etc/passwd"})
    res_escape = ex.execute(c_escape)
    assert res_escape.is_error
    assert "escapes" in res_escape.output.lower()


def test_grep_prioritizes_prod_and_read_honest_line_truncation(tmp_path: Path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "scripts" / "demo.py").write_text("target_symbol = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_demo.py").write_text("target_symbol = 2\n", encoding="utf-8")
    (tmp_path / "scripts" / "nb.ipynb").write_text('{"source": ["target_symbol"]}\n', encoding="utf-8")
    (tmp_path / "src" / "core.py").write_text("def target_symbol():\n    return 3\n", encoding="utf-8")

    # Even with only 3 matches (< max_output_lines), src/ must rank ahead of scripts/ and tests/, and .ipynb excluded
    ex = ReadOnlyToolExecutor(tmp_path)
    pi = get_profile("pi")
    c_grep, _ = pi.normalize_call("grep", {"pattern": "target_symbol"})
    res_grep = ex.execute(c_grep)
    assert not res_grep.is_error
    out_lines = res_grep.output.splitlines()
    assert out_lines[0].startswith("src/core.py:1:"), f"Expected src/ first, got: {out_lines}"
    assert not any(".ipynb" in ln for ln in out_lines)

    # Honest line-boundary char truncation: header & ReadSpan.end match actual last line shown
    long_file = tmp_path / "src" / "big.py"
    long_file.write_text("\n".join(f"line_{i:03d} = '" + ("x" * 120) + "'" for i in range(1, 61)) + "\n", encoding="utf-8")
    ex_small = ReadOnlyToolExecutor(tmp_path, max_read_lines=80, max_read_chars=900)
    c_read, _ = pi.normalize_call("read", {"path": "src/big.py", "offset": 1, "limit": 60})
    res_read = ex_small.execute(c_read)
    assert res_read.read_span is not None
    actual_end = res_read.read_span.end
    assert 1 <= actual_end < 60
    assert f"src/big.py (lines 1-{actual_end} of 60):" in res_read.output
    assert f"offset={actual_end + 1}" in res_read.output
    assert f"line_{actual_end + 1:03d}" not in res_read.output

    # Strict read parameter validation: reject hallucinated `start`/`end` on offset/limit harnesses
    bad_pi, err_pi = pi.normalize_call("read", {"path": "src/big.py", "start": 50, "end": 100})
    assert bad_pi is None and err_pi is not None and "offset" in err_pi and "start" in err_pi
    sg = get_profile("swe_grep")
    bad_sg, err_sg = sg.normalize_call("read_file", {"path": "src/big.py", "offset": 50})
    assert bad_sg is None and err_sg is not None and "start_line" in err_sg


