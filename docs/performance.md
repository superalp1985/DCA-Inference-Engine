# 性能测试计划

## 测试目标

1. 验证多线程并行效率
2. 测量不同配置下的推理速度
3. 分析内存使用情况
4. 识别性能瓶颈

## 测试环境

- CPU: Intel Xeon / AMD EPYC (8+ cores)
- RAM: 32GB+
- OS: Linux 5.10+
- 编译器: GCC 11+

## 基准测试

### 1. 单线程 vs 多线程

测试不同线程数下的推理速度：

| 线程数 | Token/秒 | 加速比 | 效率 |
|--------|----------|--------|------|
| 1      | ?        | 1.0x   | 100% |
| 2      | ?        | ?x     | ?%   |
| 4      | ?        | ?x     | ?%   |
| 8      | ?        | ?x     | ?%   |
| 16     | ?        | ?x     | ?%   |

### 2. 长上下文性能

测试不同上下文长度下的性能：

| 上下文长度 | 内存使用 | 预填充时间 | 解码时间 |
|-----------|----------|------------|----------|
| 1K        | ?MB      | ?ms        | ?ms      |
| 10K       | ?MB      | ?ms        | ?ms      |
| 100K      | ?MB      | ?ms        | ?ms      |
| 128K      | ?MB      | ?ms        | ?ms      |

### 3. 层级分解

测试各层的时间分布：

| 层类型 | 时间占比 | 主要瓶颈 |
|--------|----------|----------|
| Embedding | ?% | 内存访问 |
| Attention | ?% | 矩阵乘法 |
| FFN | ?% | 矩阵乘法 |
| RMSNorm | ?% | 向量运算 |
| Output | ?% | Softmax |

### 4. 离散Softmax性能

测试三层fallback的命中率：

| 层级 | 命中率 | 平均时间 |
|------|--------|----------|
| 查表 | ?% | ?ns |
| PLA | ?% | ?ns |
| TopK | ?% | ?ns |

## 性能目标

- 单线程：≥10 tokens/sec
- 8线程：≥60 tokens/sec
- 128K上下文内存：≤4GB
- 端到端误差：≤5% perplexity增加

## 测试脚本

```bash
# 运行完整基准测试
./dca_benchmarks --benchmark_filter="DCA.*" \
  --benchmark_out=results.json \
  --benchmark_out_format=json

# 分析结果
python tests/benchmark/analyze_results.py results.json
```

## 持续监控

使用perf工具进行性能分析：

```bash
# CPU性能
perf stat -e cycles,instructions,cache-references,cache-misses ./dca_transformer

# 火焰图
perf record -F 99 -a --call-graph dwarf ./dca_transformer
perf script | stackcollapse-perf.pl | flamegraph.pl > flamegraph.svg
```