# CUDA GEMM 优化练习

个人练习项目：把 FP32 GEMM 从朴素实现一路优化到尽量接近 cuBLAS，用来系统练习 GPU 访存层次、共享内存分块、寄存器分块和性能分析工具。

> 说明：这是个人自驱的学习项目，不是生产环境的算子项目。

## 实现版本

| 版本 | 思路 | 关键点 |
|---|---|---|
| `v0 naive` | 每个线程算一个输出元素 | 教学基线。A 按行读、B 按列读，B 的访问不合并 |
| `v1 tiled-32` | 32×32 共享内存分块 | 一个 tile 里的元素从全局内存读 1 次、在共享内存里被复用 32 次；数组多开 1 列避免 bank conflict |
| `v2 reg-tiled-64` | 64×64 分块 + 每线程 4×4 输出 | 256 线程拼一个 64×64 的 block tile，一次共享内存读取喂给 4 次 FMA，shared memory 访问量再降一个量级 |

## 性能结果

<!-- BENCH:START -->
> 还没有跑分数据。在有 NVIDIA GPU 的机器上执行 `python benchmark.py --write-readme` 后，这里会自动生成表格。
<!-- BENCH:END -->

## 正确性

每个版本跑完都和 `torch.matmul`（cuBLAS）的结果逐元素比较，取最大绝对误差，见上表最后一列。FP32 累加顺序不同会带来 `1e-3` 量级的差异，属于正常范围。

## 复现

```bash
pip install torch
python benchmark.py --m 4096 --n 4096 --k 4096 --write-readme
```

没有本地 N 卡：直接用 `benchmark_colab.ipynb`，Colab 免费 T4 就能跑，步骤见 notebook 里的说明。

可选参数：

- `--arch sm_89` 指定目标架构（不填则由 nvcc 自动检测）
- `--no-build` 跳过编译，直接用已有的 `libgemm.so`

## Nsight Compute

把 SOL（Speed of Light）页面截图放到 `docs/nsight.png`，然后提交：

```bash
ncu --set full -k gemm_reg --launch-count 1 \
    python benchmark.py --m 2048 --n 2048 --k 2048
```

重点看：SM Throughput / Memory Throughput、achieved occupancy、shared memory bank conflict、warp stall 原因分布。

## 结论与不足

- 从 naive 到 reg-tiled 的提速主要来自两处：全局内存访问次数大幅减少、数据在寄存器和共享内存里被多次复用。
- 距离 cuBLAS 仍有明显差距，差距来源：
  - 没有做 `float4` 向量化加载，全局内存指令数偏多
  - 没有双缓冲（`cp.async` / async copy），计算和访存没有重叠
  - tile 尺寸和 block 尺寸是手写的固定值，没有按架构 autotune
  - 没有走 Tensor Core 路径（TF32 / FP16）
- 下一步：加向量化加载和双缓冲，做参数 autotune，再补一版 TF32 Tensor Core 的实现做对比。
