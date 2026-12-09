"""Build the optional PPU B64 kernels against the installed DeepGEMM headers."""

import argparse
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path

KERNELS = {
    "verify-head-top1": "gemm",
    "markov-cache-w2": "speculative/dspark",
    "engram-wkv-row-cache": "embeddings",
}


def main() -> None:
    kernels = Path(__file__).resolve().parents[1] / "python/sglang/kernels"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk", type=Path, default=os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")
    )
    parser.add_argument("--deepgemm-include", type=Path)
    parser.add_argument("--output-root", type=Path, default=kernels / "ops")
    parser.add_argument("--kernel", choices=KERNELS, action="append")
    args = parser.parse_args()
    if args.deepgemm_include is None:
        spec = importlib.util.find_spec("deep_gemm")
        if spec is None or spec.origin is None:
            parser.error("install PPU DeepGEMM or pass --deepgemm-include")
        args.deepgemm_include = Path(spec.origin).resolve().parent / "include"

    source = kernels / "jit/csrc/deepseek_v4"
    hgcc = args.sdk / "bin/hgcc"
    if (
        not hgcc.is_file()
        or not (
            args.deepgemm_include / "deep_gemm/impls/bf16_gemm_cute_free.cuh"
        ).is_file()
    ):
        parser.error("missing hgcc or matching PPU DeepGEMM headers")

    for kernel in args.kernel or KERNELS:
        output = args.output_root / KERNELS[kernel] / f"{kernel}.hgbin"
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            artifact = Path(temp) / output.name
            subprocess.run(
                [
                    str(hgcc),
                    "--hgbin",
                    "-O3",
                    "-std=c++17",
                    "--use_fast_math",
                    "--gpu-architecture=ppu_15",
                    "--extended-lambda",
                    "--expt-relaxed-constexpr",
                    "-D__HGGCCC_EXTENDED_LAMBDA__",
                    "-D_USE_MATH_DEFINES",
                    "-Xllvm",
                    "-ppu-max-alloca-byte-size=320",
                    "-Xllvm",
                    "-ppu-sink-async-addr=true",
                    "-Xllvm",
                    "-ppu-sink-load-addr=true",
                    "-Xllvm",
                    "-ppu-sink-store-addr=true",
                    f"-I{args.deepgemm_include}",
                    f"-I{args.deepgemm_include / 'actlize_v1.0.0'}",
                    f"-I{args.sdk / 'include'}",
                    str(source / f"{kernel}.cu"),
                    "-o",
                    str(artifact),
                ],
                check=True,
            )
            artifact.replace(output)
        print(output)


if __name__ == "__main__":
    main()
