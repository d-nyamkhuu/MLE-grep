"""Tests for AST span snapping across Python, C++, Go, and Rust."""

from mle_grep_data.ast_spans import ASTSpanSnapper


def test_snap_python_decorated_method_and_top_level():
    source = b"""\
CONSTANT_A = 1
CONSTANT_B = 2


class Scheduler:
    def __init__(self, limit: int):
        self.limit = limit

    @staticmethod
    def compute_budget(tokens: int, cap: int) -> int:
        if tokens > cap:
            return cap
        return tokens
"""
    snapper = ASTSpanSnapper()
    # Line 11 is inside Scheduler.compute_budget (decorated starting at line 9, ending at line 13)
    spans = snapper.snap_file_hunks("vllm/core/scheduler.py", source, [(11, 12)])
    assert len(spans) == 1
    assert spans[0].start == 9
    assert spans[0].end == 13
    assert "compute_budget" in spans[0].symbol

    # Multiple hunks inside same method merge into a single span
    merged = snapper.snap_file_hunks("vllm/core/scheduler.py", source, [(10, 10), (12, 13)])
    assert len(merged) == 1
    assert merged[0].start == 9
    assert merged[0].end == 13


def test_snap_cpp_function():
    source = b"""\
#include <vector>

namespace vllm {

int paged_attention(int x, int y) {
    int z = x + y;
    return z * 2;
}

}  // namespace vllm
"""
    snapper = ASTSpanSnapper()
    spans = snapper.snap_file_hunks("csrc/attention.cpp", source, [(6, 6)])
    assert len(spans) == 1
    assert spans[0].start == 5
    assert spans[0].end == 8
    assert "paged_attention" in spans[0].symbol


def test_snap_go_and_rust():
    go_src = b"""\
package server

func handleGenerate(req string) int {
    n := len(req)
    return n + 1
}
"""
    rust_src = b"""\
pub struct Tokenizer {
    vocab: usize,
}

impl Tokenizer {
    pub fn encode(&self, text: &str) -> usize {
        text.len() + self.vocab
    }
}
"""
    snapper = ASTSpanSnapper()
    go_spans = snapper.snap_file_hunks("server/routes.go", go_src, [(4, 4)])
    assert len(go_spans) == 1
    assert go_spans[0].start == 3
    assert go_spans[0].end == 6
    assert "handleGenerate" in go_spans[0].symbol

    rs_spans = snapper.snap_file_hunks("src/tokenizer.rs", rust_src, [(7, 7)])
    assert len(rs_spans) == 1
    assert rs_spans[0].start == 6
    assert rs_spans[0].end == 8
    assert "encode" in rs_spans[0].symbol

    rust_with_inline_tests = b"""\
pub fn prod_fn(x: i32) -> i32 {
    x + 1
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_prod_fn() {
        assert_eq!(super::prod_fn(1), 2);
    }
}
"""
    filtered_rs = snapper.snap_file_hunks("src/lib.rs", rust_with_inline_tests, [(2, 2), (9, 9)])
    assert len(filtered_rs) == 1
    assert filtered_rs[0].symbol == "prod_fn"


def test_snap_yaml_blocks():
    yaml_src = b"""\
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-decode
spec:
  replicas: 2
  template:
    spec:
      containers:
        - name: vllm
          image: vllm/vllm-openai:latest
"""
    snapper = ASTSpanSnapper()
    spans = snapper.snap_file_hunks("guides/pd-disaggregation/decode.yaml", yaml_src, [(10, 11)])
    assert len(spans) == 1
    assert spans[0].symbol == "spec"
    assert spans[0].start == 5
    assert spans[0].end == 11
