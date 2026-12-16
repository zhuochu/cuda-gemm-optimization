把 Nsight Compute 的 SOL 页面截图命名为 `nsight.png` 放在这里，README 里引用了 `docs/nsight.png`。

建议跑：

```bash
ncu --set full -k gemm_reg --launch-count 1 \
    python benchmark.py --m 2048 --n 2048 --k 2048
```
