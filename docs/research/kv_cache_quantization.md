# KV Cache 量化调研报告

## 问题描述

在128K长上下文下，KV Cache的内存成为主要瓶颈：
- K/V向量大小：`2 * (seq_len * hidden_size * dtype_size)`
- 128K * 2048 * 2 * 2B ≈ 1GB（fp16）

需要研究：
1. 如何量化KV Cache而不丢失关键信息
2. 量化误差在长距离注意力中的传播
3. 是否有足够成熟的技术支持

## 调研结果

### 1. KVQuant (NeurIPS 2024)

**论文**: [Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://arxiv.org/html/2401.18079v4)

**核心成果**:
- 支持**1000万token**上下文长度
- 使用**4-bit KV cache**量化
- 在128K长度下保持高准确率

**关键创新**:
- 之前的量化方案无法准确表示激活值
- 新方案解决了这一瓶颈

**技术要点**:
- 激活值异常值处理
- 每层独立的量化参数
- 逐token或逐块量化

### 2. SINKQ (2025)

**论文**: [SINKQ: Accurate KV Cache Quantization with Dynamic Methods](https://openreview.net/pdf/3116bda2b92bc73967c37ed846d9e4b814c14e2c.pdf)

**核心发现**:
> "Tokens with higher attention scores have exacerbated quantization errors"

**解决方案**:
- **动态量化方法**：根据注意力分数调整量化精度
- 高注意力token使用更高精度
- 低注意力token可以使用更激进量化

### 3. Outlier-Immunized KV Cache (IEEE DAC 2025)

**论文**: [Mastering Long-Context LLM Inference via Outlier-Immunized KV Cache](https://dl.acm.org/doi/10.1109/DAC63849.2025.11132862)

**核心思想**:
- 量化误差主要来自**异常值**(outliers)
- 使用"免疫"策略保护关键激活值

### 4. Self-Attention Guided KV Eviction (ICLR 2025)

**论文**: [LLMs Know What to Drop](https://iclr.cc/virtual/2025/33493)

**方法**:
- 使用**注意力分数指导KV cache驱逐**
- 128K-1M token窗口
- 补充量化策略

### 5. NVIDIA NVFP4 KV Cache

**博客**: [Optimizing Inference with NVFP4 KV Cache](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)

**技术**:
- NVFP4格式（4位浮点）
- 专门针对长上下文和大规模batch

## DCA实现方案

### 方案选择

根据DCA的"整数优先"原则，我们有以下选项：

#### 方案A: 全量整数KV (推荐第一阶段)

**特点**:
- 不量化，直接使用int8/int16存储
- 内存: 128K * 2048 * 2 * 1B ≈ 512MB (int8)
- 误差: 仅有激活量化的误差，无额外量化误差

**适用场景**:
- 开发和验证阶段
- 硬件充足的情况
- 追求最高精度

#### 方案B: 逐层静态4-bit量化 (第二阶段)

**特点**:
- 每层独立量化参数
- 类似KVQuant的思想
- 需要处理异常值

**实现**:
```cpp
struct KVCacheQuant {
    int8_t scale;      // 缩放因子（对数量化）
    int8_t zero_point; // 零点

    // 量化
    int8_t Quantize(float value);

    // 反量化
    float Dequantize(int8_t quantized);
};
```

#### 方案C: 动态精度量化 (第三阶段)

**特点**:
- 根据注意力分数动态选择精度
- 高分数token用8-bit，低分数用4-bit
- 需要维护元数据

### 误差分析

**误差来源**:
1. 激活量化误差（从Q4_K_M权重到整数激活）
2. KV cache量化误差（如果使用）
3. 注意力计算累积误差

**长距离注意力误差**:
- SINKQ指出高注意力分数token误差更大
- 需要确保关键信息不被淹没

**理论保证**:
- KVQuant论文声称在128K下保持高准确率
- 需要在我们的DCA实现中验证

### 实现计划

#### 第一阶段：全量整数（无KV量化）
- [ ] 使用int8/int16存储KV
- [ ] 验证128K长度下的内存占用
- [ ] 测试长距离注意力准确性

#### 第二阶段：静态4-bit量化
- [ ] 实现逐层独立量化
- [ ] 异常值检测和处理
- [ ] 对比第一阶段的准确率

#### 第三阶段：动态精度（可选）
- [ ] 实现注意力分数跟踪
- [ ] 动态选择量化精度
- [ ] 评估收益/成本比

## 验证指标

### 准确性
1. **困惑度(Perplexity)**: 量化vs浮点
2. **Top-K保持率**: KV cache量化后的注意力分布
3. **端到端任务**: 长文本摘要、检索等

### 内存
1. KV cache占用
2. 峰值内存
3. 是否可扩展到1M+长度

### 性能
1. 推理速度
2. 量化开销
3. Cache命中率

## 未解决问题

1. **异常值检测标准**:
   - 什么是"异常值"？
   - 如何在DCA框架下定义？

2. **动态量化的元数据开销**:
   - 维护精度选择信息的内存成本
   - 是否抵消量化收益？

3. **端到端误差紧上界**:
   - KV cache量化对最终输出的影响
   - 需要理论分析或大量实验

## 下一步

- [ ] 先实现全量整数版本（方案A）
- [ ] 使用Qwen3.5-2B进行128K长度测试
- [ ] 分析内存占用和准确性
- [ ] 决定是否需要实现量化版本

## 参考资料

- [KVQuant论文](https://arxiv.org/html/2401.18079v4)
- [SINKQ论文](https://openreview.net/pdf/3116bda2b92bc73967c37ed846d9e4b814c14e2c.pdf)
- [Outlier-Immunized KV论文](https://dl.acm.org/doi/10.1109/DAC63849.2025.11132862)
- [Self-Attention Eviction论文](https://iclr.cc/virtual/2025/33493)
- [NVIDIA NVFP4博客](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)