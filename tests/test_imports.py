"""Tests for 1-hop intra-repo import resolution."""

from mle_grep_data.imports import resolve_neutral_files


def test_resolve_python_and_cpp_neutral_files():
    repo_files = frozenset(
        {
            "vllm/engine/llm_engine.py",
            "vllm/core/scheduler.py",
            "vllm/engine/arg_utils.py",
            "vllm/config/__init__.py",
            "tests/test_engine.py",
            "csrc/attention.cu",
            "csrc/utils.cuh",
        }
    )

    py_src = b"""\
import os
from vllm.core.scheduler import Scheduler
from .arg_utils import EngineArgs
from vllm.config import ModelConfig
"""
    cpp_src = b"""\
#include <cuda_runtime.h>
#include "utils.cuh"
"""

    neutral = resolve_neutral_files(
        gt_files=["vllm/engine/llm_engine.py", "csrc/attention.cu"],
        sources_by_file={
            "vllm/engine/llm_engine.py": (py_src, "python"),
            "csrc/attention.cu": (cpp_src, "cpp"),
        },
        repo_files=repo_files,
    )

    assert neutral == [
        "csrc/utils.cuh",
        "vllm/config/__init__.py",
        "vllm/core/scheduler.py",
        "vllm/engine/arg_utils.py",
    ]
