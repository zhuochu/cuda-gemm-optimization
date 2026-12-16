#!/usr/bin/env python3
"""CUDA GEMM 优化对比基准。

流程：
  1. 调 nvcc 把 kernel.cu 编译成 libgemm.so
  2. 用 PyTorch 分配显存、拿到 device 指针，ctypes 调 bench_gemm
  3. 和 torch.matmul（底层是 cuBLAS）的结果逐元素比对，校验正确性
  4. 打印 markdown 表格；加 --write-readme 会把表格回填进 README.md

用法：
    python benchmark.py                              # 4096 x 4096 x 4096
    python benchmark.py --m 2048 --n 2048 --k 2048
    python benchmark.py --write-readme               # 回填 README
    python benchmark.py --arch sm_89                 # 指定架构
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "kernel.cu"
LIB = HERE / "libgemm.so"
README = HERE / "README.md"
RESULTS = HERE / "results.json"

BENCH_START = "<!-- BENCH:START -->"
BENCH_END = "<!-- BENCH:END -->"

# (variant id, 显示名) —— 必须和 kernel.cu 里 launch_gemm 的分支对应
VARIANTS = [
    (0, "naive"),
    (1, "tiled-32"),
    (2, "reg-tiled-64"),
]


def build(arch: str | None = None) -> None:
    if not SRC.exists():
        sys.exit(f"找不到 {SRC}")
    cmd = [
        "nvcc", "-O3", "--use_fast_math", "-shared", "-Xcompiler", "-fPIC",
        str(SRC), "-o", str(LIB),
    ]
    if arch:
        cmd.append(f"-arch={arch}")
    print("[build]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB))
    lib.bench_gemm.argtypes = [
        ctypes.c_int,        # variant
        ctypes.c_void_p,     # dA
        ctypes.c_void_p,     # dB
        ctypes.c_void_p,     # dC
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
        ctypes.c_int,        # iters
    ]
    lib.bench_gemm.restype = ctypes.c_float
    return lib


def pick_iters(lib, ptrs, m, n, k, variant, target_s=0.6) -> int:
    """先跑 1 次测耗时，再决定重复次数，避免 naive 版本跑到天荒地老。"""
    ms = lib.bench_gemm(variant, *ptrs, m, n, k, 1)
    if ms <= 0:
        return 0
    return max(2, min(200, int(target_s * 1000.0 / ms)))


def render_markdown(rows: list[dict], meta: dict) -> str:
    head = (
        f"测试环境：`{meta['gpu']}` · CUDA {meta['cuda']} · "
        f"矩阵 {meta['m']}×{meta['n']}×{meta['k']} · 计时：CUDA Event 多次平均"
    )
    lines = [
        head,
        "",
        "| 版本 | 耗时 (ms) | 有效算力 (TFLOPS) | 有效带宽 (GB/s) | 相对 cuBLAS | 最大绝对误差 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['ms']:.3f} | {r['tflops']:.2f} | "
            f"{r['gbps']:.1f} | {r['rel']:.1f}% | {r['maxerr']:.2e} |"
        )
    lines += [
        "",
        "> `相对 cuBLAS` = 该版本有效算力 / cuBLAS 有效算力；"
        "`有效带宽` 按 (M·K + K·N + M·N)×4 字节估算；"
        "`最大绝对误差` 为与 cuBLAS 结果逐元素比较的最大值。",
    ]
    return "\n".join(lines)


def write_readme(block: str) -> None:
    if not README.exists():
        print("[warn] 找不到 README.md，跳过回填")
        return
    text = README.read_text(encoding="utf-8")
    if BENCH_START not in text or BENCH_END not in text:
        print("[warn] README 里缺少 BENCH 标记，跳过回填")
        return
    pattern = re.compile(re.escape(BENCH_START) + r".*?" + re.escape(BENCH_END), re.S)
    README.write_text(
        pattern.sub(f"{BENCH_START}\n{block}\n{BENCH_END}", text),
        encoding="utf-8",
    )
    print("[readme] 已回填 README.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=4096)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--arch", default=None, help="如 sm_86 / sm_89 / sm_90，不填由 nvcc 自动检测")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--write-readme", action="store_true")
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        sys.exit("需要 PyTorch（用于 cuBLAS 参考与显存分配）：pip install torch")

    if not torch.cuda.is_available():
        sys.exit("当前环境没有可用的 CUDA 设备，请在 NVIDIA GPU 机器上运行。")

    if not args.no_build:
        build(args.arch)
    if not LIB.exists():
        sys.exit("找不到 libgemm.so，请先构建（去掉 --no-build）。")

    lib = load_lib()
    m, n, k = args.m, args.n, args.k

    props = torch.cuda.get_device_properties(0)
    gpu = f"{props.name} ({props.multi_processor_count} SM)"
    cuda_ver = torch.version.cuda

    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda", dtype=torch.float32)
    b = torch.randn(k, n, device="cuda", dtype=torch.float32)
    c = torch.empty(m, n, device="cuda", dtype=torch.float32)

    ref = torch.matmul(a, b)
    torch.cuda.synchronize()

    flops = 2.0 * m * n * k
    nbytes = (m * k + k * n + m * n) * 4.0
    ptrs = (a.data_ptr(), b.data_ptr(), c.data_ptr())

    rows: list[dict] = []

    for vid, name in VARIANTS:
        iters = pick_iters(lib, ptrs, m, n, k, vid)
        if iters == 0:
            print(f"[skip] {name} 启动失败")
            continue
        ms = lib.bench_gemm(vid, *ptrs, m, n, k, iters)
        torch.cuda.synchronize()
        maxerr = (c - ref).abs().max().item()
        rows.append({
            "name": name,
            "ms": ms,
            "tflops": flops / (ms * 1e9),
            "gbps": nbytes / (ms * 1e6),
            "maxerr": maxerr,
            "iters": iters,
        })
        print(f"[{name}] {ms:9.3f} ms  iters={iters:<4d}  maxerr={maxerr:.2e}")

    # cuBLAS 参考：torch.matmul 在 CUDA 上走的就是 cublasSgemm
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        torch.matmul(a, b, out=c)
    torch.cuda.synchronize()
    cublas_iters = 50
    start.record()
    for _ in range(cublas_iters):
        torch.matmul(a, b, out=c)
    end.record()
    torch.cuda.synchronize()
    cublas_ms = start.elapsed_time(end) / cublas_iters

    rows.append({
        "name": "cuBLAS (torch.matmul)",
        "ms": cublas_ms,
        "tflops": flops / (cublas_ms * 1e9),
        "gbps": nbytes / (cublas_ms * 1e6),
        "maxerr": 0.0,
        "iters": cublas_iters,
    })
    print(f"[cuBLAS] {cublas_ms:9.3f} ms  iters={cublas_iters}")

    for r in rows:
        r["rel"] = cublas_ms / r["ms"] * 100.0

    meta = {"gpu": gpu, "cuda": cuda_ver, "m": m, "n": n, "k": k}
    block = render_markdown(rows, meta)
    print("\n" + block)

    RESULTS.write_text(
        json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.write_readme:
        write_readme(block)


if __name__ == "__main__":
    main()
