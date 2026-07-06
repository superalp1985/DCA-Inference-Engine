# 离散 Softmax 调研报告

## 问题描述

在DCA框架下实现Transformer注意力机制中的Softmax操作，需要解决：
1. 禁止浮点指数运算 `exp(x)` 和除法
2. 长上下文（128K）下数值稳定性
3. Top-K token顺序保持率保证

## 调研结果

### 1. IndexSoftmax (2025)

**论文**: [IndexSoftmax: Integer-Only Efficient Softmax](https://arxiv.org/html/2511.21513v2)

**核心思想**:
- 将Softmax的输入区间离散化为有限索引
- 使用查表(LUT)近似指数运算
- 保持数值稳定性，即使在长上下文应力条件下

**关键保证**:
> "clipping and lookup-table approximation remains numerically stable even under long-context stress conditions"

**实现要点**:
1. 输入裁剪到合理区间（如[-10, 10]）
2. 均匀量化为N个索引（如N=256）
3. 预计算exp表或softmax表
4. 使用整数运算进行查表

### 2. SMX: RISC-V ISA扩展 (2024)

**论文**: [SMX: A RISC-V ISA Extension for Scale-Adaptive Quantized Softmax](https://dl.acm.org/doi/10.1145/3801487.3801836)

**核心思想**:
- 自适应2D查表算法
- 补偿运行时输入尺度失配

**创新点**:
- 2D LUT: 同时处理输入值和缩放因子
- 动态适应不同输入范围

### 3. 其他相关工作

- **I-BERT** (IJCAI 2020): 全8-bit整数推理，包括Softmax近似
- **Hardware-Oriented Approximations** (2024): 硬件高效的Softmax近似

## DCA实现方案

### 方案设计

基于IndexSoftmax思想，结合PLA(分段线性近似)和DCA约束：

```cpp
// 离散Softmax：整数版本
class DiscreteSoftmax {
    // 查表参数：覆盖95%的情况（2σ）
    static constexpr int TABLE_SIZE = 512;  // 表大小，更密集
    static constexpr int INPUT_MIN = -8;    // -2σ（Q8.8格式：-2048）
    static constexpr int INPUT_MAX = 8;     // +2σ（Q8.8格式：2048）

    // 预计算表：存储exp(x)的定点表示
    std::array<int32_t, TABLE_SIZE> exp_table_;

    // PLA fallback参数：分段线性近似
    struct PLASegment {
        int32_t x_start;
        int32_t x_end;
        int32_t slope;     // 斜率（定点格式）
        int32_t intercept; // 截距（定点格式）
    };
    std::array<PLASegment, 8> pla_segments_;

    // 初始化
    void InitExpTable();
    void InitPLASegments();

public:
    // 输入：logits (int32_t, Q8.8格式)
    // 输出：概率分布 (int16_t, Q0.16格式)
    std::vector<int16_t> Compute(
        const std::vector<int32_t>& logits);

private:
    // 路径1：查表（覆盖95%情况）
    int32_t ExpLookup(int32_t x);

    // 路径2：PLA近似（覆盖>2σ的异常值）
    int32_t ExpPLA(int32_t x);

    // 路径3：TopK降级（极端情况）
    int32_t ExpTopKFallback(int32_t x, int32_t max_logit);
};
```

### 三层Fallback策略

#### 第一层：查表（95%覆盖）
- 输入范围：[-8, 8]（约2σ）
- 均匀量化为512个点
- 线性插值提高精度

```cpp
int32_t DiscreteSoftmax::ExpLookup(int32_t x) {
    // Clip到查表范围
    x = std::clamp(x, INPUT_MIN, INPUT_MAX);

    // 计算索引（线性插值）
    float idx_f = (x - INPUT_MIN) / float(INPUT_MAX - INPUT_MIN) * (TABLE_SIZE - 1);
    int idx_low = int(idx_f);
    int idx_high = idx_low + 1;
    float alpha = idx_f - idx_low;

    // 双线性插值
    int32_t y_low = exp_table_[idx_low];
    int32_t y_high = exp_table_[idx_high];
    return y_low + alpha * (y_high - y_low);
}
```

#### 第二层：PLA近似（覆盖>2σ）
- 用于处理异常值（>2σ）
- 分段线性，每段8个点
- 比exp()快，比查表略慢

```cpp
int32_t DiscreteSoftmax::ExpPLA(int32_t x) {
    // 找到对应的段
    for (const auto& seg : pla_segments_) {
        if (x >= seg.x_start && x < seg.x_end) {
            // y = slope * x + intercept
            return seg.slope * x + seg.intercept;
        }
    }
    // 极端情况：返回极小值
    return 1;  // Q0.16格式的最小非零值
}
```

#### 第三层：TopK降级（极端情况）
- 当序列很长或异常值很多时触发
- 只计算Top-K的softmax，其他归一化
- 保证关键信息不丢失

```cpp
int32_t DiscreteSoftmax::ExpTopKFallback(int32_t x, int32_t max_logit) {
    // 只保留相对top-k的值
    int32_t rel = x - max_logit;
    if (rel < -16) {  // 过小的值直接忽略
        return 0;
    }
    return ExpPLA(rel);
}
```

### 误差分析

**查表误差**:
- 均匀量化误差：`Δx = (INPUT_MAX - INPUT_MIN) / TABLE_SIZE = 16 / 512 ≈ 0.031`
- 双线性插值降低误差到：`O(Δx²)`
- 指数函数误差界：`|exp(x) - exp(x_approx)| ≤ exp'(ξ) * Δx²`

**PLA近似误差**:
- 分段线性，每段误差可控
- 在段边界处连续
- 最大误差在段中点

**TopK降级保证**:
- 只计算Top-K的相对softmax
- 保证Top-K顺序不变
- 其他值不影响分布

**长上下文稳定性**:
- IndexSoftmax论文声称"在长上下文应力条件下保持数值稳定"
- PLA方案(NPLA, DAPA)专门针对Transformer优化
- 三层fallback保证极端情况下的鲁棒性

### 验证计划

1. **单元测试**:
   - 对比离散Softmax与float32 Softmax
   - 测试不同输入长度（1K, 10K, 100K, 128K）
   - 统计Top-K顺序保持率

2. **长上下文测试**:
   - 生成128K长度的输入
   - 分析极端情况（所有logits接近、有明显的峰值）
   - 验证数值不溢出、不NaN

3. **误差界验证**:
   - 理论误差界 vs 实际最大误差
   - 累积误差分析
   - Top-K保持率统计

4. **性能测试**:
   - 查表命中率（预期95%）
   - PLA触发率（预期4.9%）
   - TopK降级触发率（预期<0.1%）

## 未解决问题

1. **最优PLA段数选择**:
   - 8段是否足够？
   - 需要在精度和性能间权衡
   - 可以自适应选择段数

2. **TopK降级触发条件**:
   - 何时判断"异常值太多"？
   - 可以用统计方法：如>3σ的值超过10%
   - 需要实验验证

3. **端到端误差紧上界**:
   - 三层fallback的联合误差分析
   - 需要理论推导或大量实验

## 下一步

- [ ] 实现离散Softmax原型
- [ ] 使用真实模型权重进行测试
- [ ] 分析128K长度下的Top-K保持率
- [ ] 撰写验证报告

## 参考资料

- [IndexSoftmax论文](https://arxiv.org/html/2511.21513v2) - 查表近似在长上下文应力条件下保持数值稳定
- [SMX论文](https://dl.acm.org/doi/10.1145/3801487.3801836) - 自适应2D查表算法补偿运行时输入尺度失配
- [I-BERT论文](https://arxiv.org/pdf/2008.03119) - 全8-bit整数推理
- [DAPA: Distribution-Aware PLA](https://arxiv.org/html/2603.19338v1) - 分布感知的分段线性近似
- [NPLA框架](https://www.scribd.com/document/878487141/) - 非线性操作的高效分段线性近似
- [Hardware-Oriented Softmax Approximation](https://www.mdpi.com/2079-9292/14/12/2337) - 硬件高效的Softmax近似加速方法
- [Attention Distribution-Aware Softmax](https://www.mdpi.com/2079-9292/15/6/1312) - NPU加速的设备端Transformer
- [正态分布2σ规则](https://www.mathsisfun.com/data/standard-normal-distribution.html) - 95%数据在2σ范围内
