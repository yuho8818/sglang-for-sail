"""CPU tests for Q-only RoPE build selection and the independent FP8 Q path."""

import ast
import functools
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")

ROPE = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/kernels/ops/attention/dsv4/norm_rope.py"
)
FLAG = "SGLANG_OPT_DSV4_Q_ONLY_ROPE_FREQ_REUSE"


def load_dispatch(**bindings):
    source = ast.parse(ROPE.read_text(encoding="utf-8"))
    definitions = {
        "fused_q_norm_rope",
        "_jit_fused_rope_module",
    }
    module = ast.parse("from __future__ import annotations")
    module.body.extend(
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in definitions
    )
    namespace = {"envs": envs, "cache_once": functools.cache, **bindings}
    exec(compile(module, str(ROPE), "exec"), namespace)
    return namespace


class TestQOnlyRopeDispatch(unittest.TestCase):
    def test_default_off_and_opt_in_build_separate_modules(self):
        load = Mock()
        dispatch = load_dispatch(
            is_arch_support_pdl=lambda: False,
            make_cpp_args=lambda *_: (),
            make_name=lambda name: name,
            load_jit=load,
        )
        build = dispatch["_jit_fused_rope_module"].__wrapped__
        with patch.dict(os.environ):
            os.environ.pop(FLAG, None)
            self.assertFalse(getattr(envs, FLAG).get())
            build()
        self.assertEqual(load.call_args.args[0], "fused_rope")
        self.assertIsNone(load.call_args.kwargs["extra_cuda_cflags"])
        with getattr(envs, FLAG).override(True):
            build()
        self.assertEqual(load.call_args.args[0], "fused_rope_freq_reuse")
        self.assertEqual(
            load.call_args.kwargs["extra_cuda_cflags"],
            ["-DSGL_DSV4_Q_ONLY_ROPE_FREQ_REUSE=1"],
        )

    def test_fp8_q_keeps_direct_sail_and_bf16_fallback_with_either_flag(self):
        shape = (256, 64, 512)
        q = SimpleNamespace(dtype="bf16", shape=shape, device="cuda:0", is_cuda=True)
        out = SimpleNamespace(
            dtype="fp8",
            shape=shape,
            device=q.device,
            is_contiguous=lambda: True,
            data_ptr=lambda: 512,
            copy_=Mock(),
        )
        temp, freqs, positions = object(), SimpleNamespace(shape=(256, 64)), object()
        backend = Mock()
        launch = Mock(return_value=backend)
        sail = Mock()
        torch = SimpleNamespace(
            float8_e4m3fn="fp8",
            bfloat16="bf16",
            cuda=SimpleNamespace(get_device_capability=lambda _: (8, 9)),
            view_as_real=lambda _: SimpleNamespace(flatten=lambda _: freqs),
            empty_like=Mock(return_value=temp),
        )
        dispatch = load_dispatch(
            torch=torch,
            _is_xpu=False,
            is_sail_runtime=sail,
            _jit_main_q_norm_rope_module=launch,
        )["fused_q_norm_rope"]
        for flag in (False, True):
            with getattr(envs, FLAG).override(flag):
                for is_sail in (False, True):
                    with self.subTest(flag=flag, sail=is_sail):
                        sail.return_value = is_sail
                        out.copy_.reset_mock()
                        dispatch(q, out, None, None, positions, allow_direct_fp8=True)
                        if is_sail:
                            launch.assert_called_with(
                                "bf16", 512, 64, False, write_fp8=True
                            )
                            backend.forward.assert_called_with(
                                q, out, freqs, positions, 0.0
                            )
                            out.copy_.assert_not_called()
                        else:
                            launch.assert_called_with("bf16", 512, 64, False)
                            backend.forward.assert_called_with(
                                q, temp, freqs, positions, 0.0
                            )
                            out.copy_.assert_called_once_with(temp)


if __name__ == "__main__":
    unittest.main()
