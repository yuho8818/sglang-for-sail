import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")

_ATTENTION = Path(__file__).resolve().parents[5] / "python/sglang/srt/layers/attention/dsv4"


def _load_helpers(path, names, namespace, owner=None):
    path = _ATTENTION / path
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if owner is not None:
        tree = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == set(names)
    exec(
        compile(
            ast.Module(
                body=[ast.parse("from __future__ import annotations").body[0], *functions],
                type_ignores=[],
            ),
            str(path),
            "exec",
        ),
        namespace,
    )
    return namespace


def _tensor(shape, dtype):
    return SimpleNamespace(
        shape=shape,
        ndim=len(shape),
        dtype=dtype,
        stride=lambda axis: 1,
        numel=lambda: shape[0],
        is_contiguous=lambda: True,
        storage_offset=lambda: 0,
    )


@pytest.mark.parametrize(
    "native_fp8,block_topk,sail,sm,enabled",
    [
        (True, True, True, 89, True),
        (False, True, True, 89, False),
        (True, False, True, 89, False),
        (True, True, False, 89, False),
        (True, True, True, 80, False),
    ],
)
def test_physical_block_topk_requires_both_opt_ins_and_supported_hardware(native_fp8, block_topk, sail, sm, enabled):
    namespace = _load_helpers(
        "indexer.py",
        ["supports_sail_block_topk"],
        {
            "envs": SimpleNamespace(
                SGLANG_OPT_DSV41_MEGA_FP8=SimpleNamespace(get=lambda: native_fp8),
                SGLANG_OPT_DSV41_INDEX_TOPK_FROM_BLOCKS=SimpleNamespace(get=lambda: block_topk),
            ),
            "is_sail": lambda: sail,
            "get_platform": lambda: SimpleNamespace(device_sm=sm),
            "torch": SimpleNamespace(bfloat16="bf16", int32="i32"),
        },
    )
    supports = namespace["supports_sail_block_topk"]
    assert (
        supports(
            _tensor((1024, 65536), "bf16"),
            _tensor((1024,), "i32"),
            _tensor((1024, 1024), "i32"),
            _tensor((1024, 512), "i32"),
            64,
        )
        is enabled
    )


def test_sparse_candidates_keep_release_fallback_when_block_topk_is_disabled():
    supports = Mock(return_value=False)
    fallback = Mock()
    namespace = _load_helpers(
        "v41_indexer/sparse_table.py",
        ["_select_decode_candidates"],
        {
            "supports_sail_block_topk": supports,
            "_run_sparse_topk": fallback,
            "CANDIDATE_BLOCK_SIZE": 8,
        },
    )
    logits = _tensor((1024, 16384), "bf16")
    logits.stride = lambda axis: 16384 if axis == 0 else 1
    lengths, blocks, output = object(), object(), object()
    namespace["_select_decode_candidates"](logits, lengths, blocks, output)
    supports.assert_called_once_with(logits, lengths, blocks, output, 8, compact_candidates=True)
    fallback.assert_called_once_with(logits, lengths, blocks, output)


@pytest.mark.parametrize("rows", [256, 1024])
def test_verify_union_precedes_generic_bf16_topk(monkeypatch, rows):
    module = ModuleType("sglang.kernels.ops.attention.dsv4.physical_union_sail")
    module.physical_union_topk = Mock()
    logits = object()
    module.physical_union_logits = Mock(return_value=logits)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    stream = SimpleNamespace(wait_event=Mock())
    output = _tensor((rows, 512), "i32")
    data = SimpleNamespace(k_cache=_tensor((16, 128, 1), "fp4"))

    class VerifyUnion(SimpleNamespace):
        pass

    published = VerifyUnion(num_pages=16, ready=object(), union=object(), phys_blocks=object(), valid_lens=object())
    fallback = Mock()
    get_data = Mock(return_value=data)
    namespace = _load_helpers(
        "v41_indexer/sparse_table.py",
        ["consume_decode"],
        {
            "torch": SimpleNamespace(
                bfloat16="bf16",
                int32="i32",
                cuda=SimpleNamespace(current_stream=lambda: stream),
            ),
            "_SparseVerifyUnionTable": VerifyUnion,
            "_select_decode_candidates": fallback,
            "get_deep_gemm_decode_data": get_data,
        },
        owner="SparseTableBackend",
    )
    token_pool = object()
    inputs = SimpleNamespace(out_page_indices=output)
    namespace["consume_decode"](SimpleNamespace(token_to_kv_pool=token_pool), inputs, published)
    get_data.assert_called_once_with(inputs, token_pool, weights_dtype="bf16")
    stream.wait_event.assert_called_once_with(published.ready)
    if rows == 1024:
        module.physical_union_topk.assert_called_once_with(
            data, published.union, published.valid_lens, published.phys_blocks, output
        )
        module.physical_union_logits.assert_not_called()
        fallback.assert_not_called()
    else:
        module.physical_union_topk.assert_not_called()
        module.physical_union_logits.assert_called_once_with(data, published.union, published.valid_lens)
        fallback.assert_called_once_with(logits, published.valid_lens, published.phys_blocks, output)
