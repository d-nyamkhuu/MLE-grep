"""Tests for unified diff parsing and target file filtering."""

from mle_grep_data.config import FilterConfig
from mle_grep_data.diff_parser import filter_patch, is_non_target_file, parse_unified_diff


def test_is_non_target_file():
    assert is_non_target_file("tests/test_engine.py")
    assert is_non_target_file("vllm/engine/test_scheduler.py")
    assert is_non_target_file("vllm/engine/scheduler_test.go")
    assert is_non_target_file("docs/source/index.md")
    assert is_non_target_file("Cargo.lock")
    assert is_non_target_file("examples/offline_inference.py")
    assert is_non_target_file(".github/workflows/ci.yaml")
    assert is_non_target_file(".agents/skills/foo/openai.yaml")
    assert is_non_target_file(".pre-commit-config.yaml")
    assert is_non_target_file("pnpm-lock.yaml")
    assert not is_non_target_file("verl/trainer/config/actor/actor.yaml")
    assert not is_non_target_file("guides/pd-disaggregation/decode.yaml")
    assert not is_non_target_file("vllm/engine/llm_engine.py")
    assert not is_non_target_file("csrc/attention/paged_attention.cu")
    assert not is_non_target_file("server/routes.go")
    assert not is_non_target_file("src/models/llama.rs")


def test_parse_unified_diff_modify_insert_and_new():
    diff_text = """diff --git a/vllm/engine/llm_engine.py b/vllm/engine/llm_engine.py
index 1111111..2222222 100644
--- a/vllm/engine/llm_engine.py
+++ b/vllm/engine/llm_engine.py
@@ -42,3 +42,5 @@ def step(self):
-    old1
-    old2
-    old3
+    new1
+    new2
+    new3
+    new4
+    new5
@@ -100,0 +102,4 @@ def helper(self):
+    ins1
+    ins2
+    ins3
+    ins4
diff --git a/tests/test_llm_engine.py b/tests/test_llm_engine.py
index 3333333..4444444 100644
--- a/tests/test_llm_engine.py
+++ b/tests/test_llm_engine.py
@@ -10,2 +10,2 @@
-    assert True
-    assert True
+    assert False
+    assert False
diff --git a/vllm/engine/new_module.py b/vllm/engine/new_module.py
new file mode 100644
index 0000000..5555555
--- /dev/null
+++ b/vllm/engine/new_module.py
@@ -0,0 +1,4 @@
+def brand_new():
+    return 1
"""
    files = parse_unified_diff(diff_text)
    assert len(files) == 3

    f0 = files[0]
    assert f0.old_path == "vllm/engine/llm_engine.py"
    assert f0.status == "M"
    assert f0.deleted_lines == 3
    assert f0.added_lines == 9
    assert f0.base_hunks == [(42, 44), (100, 101)]

    f2 = files[2]
    assert f2.status == "A"
    assert f2.base_hunks == []

    # Test file stripped, new file has 4 / (12 + 4) = 25% <= 50% -> passes
    cfg = FilterConfig(min_target_files=1, max_target_files=6, min_changed_lines=10, max_changed_lines=250)
    filtered, drop = filter_patch(files, cfg)
    assert drop is None
    assert filtered is not None
    assert [f.old_path for f in filtered.target_files] == ["vllm/engine/llm_engine.py"]
    assert filtered.total_target_changed_lines == 12


def test_filter_patch_rejects_pure_new_files():
    diff_text = """diff --git a/vllm/new_feature.py b/vllm/new_feature.py
new file mode 100644
--- /dev/null
+++ b/vllm/new_feature.py
@@ -0,0 +1,25 @@
+x = 1
"""
    files = parse_unified_diff(diff_text)
    filtered, drop = filter_patch(files, FilterConfig())
    assert filtered is None
    assert drop == "pure_new_files"
