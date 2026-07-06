# DCA Transformer 技术调研报告

## 调研日期
2026-07-05

## 调研目标

在正式开始代码实现前，深入调研以下技术领域的成熟解决方案：
1. 整数Transformer推理
2. 离散Softmax近似
3. KV Cache量化
4. 模型量化格式(GGUF)

## 1. 整数Transformer推理

### 1.1 I-BERT (IJCAI 2020)

**论文**: [I-BERT: Integer-only BERT Quantization](https://arxiv.org/pdf/2008.03119)

**核心贡献**:
- 首个完全整数推理的BERT模型
- 使用整数近似实现GELU、Softmax等非线性操作
- 提出"整数-only"端到端量化框架

**关键技术**:
- **多项式近似**: 用Taylor展开近似GELU
- **Softmax近似**: 使用查找表+线性插值
- **整数范围**: W8A8 (8-bit权重，8-bit激活)

**DCA相关性**:
- ✅ 完全符合DCA第9部分"离散动力系统与整数AI运算"
- ✅ 提供了整数激活函数的参考实现
- ⚠️ 未涉及128K长上下文场景

### 1.2 A Fully Integer Attention Pipeline (arXiv 2025)

**论文**: [A Fully Integer Attention Pipeline for Efficient Edge Inference](https://arxiv.org/html/2511.21513v2)

**核心贡献**:
- **IndexSoftmax**: 整数Softmax的查表方案
- **长上下文稳定性**: 声称在长上下文应力下保持数值稳定
- **Edge部署优化**: 针对边缘计算优化

**IndexSoftmax技术细节**:
```
输入区间: [-10, 10] (裁剪)
量化点数: 256或512
存储格式: 定点数(Q0.16)
线性插值: 提高精度
```

**DCA相关性**:
- ✅ 高度符合DCA第6部分"离散傅里叶分析"的查表思想
- ✅ 提供了长上下文下的稳定性保证
- ✅ 可作为离散Softmax的主要参考

### 1.3 EFFICIENT INTEGER-ONLY INFERENCE FOR FULLY-QUANTIZED LLMs (OpenReview)

**核心贡献**:
- 后训练量化(PTQ)技术
- 全量化LLM的整数推理
- 解决现有整数推理方法的挑战

**DCA相关性**:
- ✅ 提供了PTQ的实践经验
- ✅ 可用于量化策略设计

## 2. 离散Softmax近似

### 2.1 IndexSoftmax vs SMX

| 特性 | IndexSoftmax | SMX (RISC-V ISA) |
|------|-------------|------------------|
| 维度 | 1D查表 | 2D自适应查表 |
| 输入范围 | 固定区间[-10,10] | 动态适应输入尺度 |
| 硬件依赖 | 通用CPU/GPU | RISC-V自定义指令 |
| 长上下文 | 声称稳定 | 未明确 |
| DCA适用性 | ✅ 高 | ⚠️ 需硬件支持 |

**SMX创新点**:
- 2D LUT同时处理输入值和缩放因子
- 补偿运行时输入尺度失配
- 自适应不同输入范围

**DCA约束下的选择**:
- **推荐IndexSoftmax**: 不依赖特定硬件
- **可选SMX思想**: 用软件实现2D自适应查表

### 2.2 PLA (分段线性近似)

**相关论文**:
- [DAPA: Distribution-Aware PLA](https://arxiv.org/html/2603.19338v1) - 分布感知PLA
- [NPLA框架](https://www.scribd.com/document/878487141/) - 非线性操作PLA

**技术要点**:
- 分段数量: 8-16段(精度与性能权衡)
- 段边界优化: 基于数据分布
- 误差保证: 每段最大误差可控

**DCA相关性**:
- ✅ 符合DCA第3部分"离散分析"的差分思想
- ✅ 可作为查表的fallback

### 2.3 TopK降级策略

**思想**: 当序列过长或异常值过多时，只计算Top-K的softmax

**实现**:
```cpp
// 只保留相对top-k的值
int32_t rel = x - max_logit;
if (rel < -16) {  // 过小的值直接忽略
    return 0;
}
return ExpPLA(rel);
```

**DCA相关性**:
- ✅ 符合DCA第12部分"离散优化"思想
- ✅ 保证关键信息不丢失

## 3. KV Cache量化

### 3.1 KVQuant (NeurIPS 2024) ⭐

**论文**: [KVQuant: Towards 10 Million Context Length LLM Inference](https://arxiv.org/abs/2401.18079)

**核心贡献**:
- **目标**: 支持10M token上下文
- **精度**: int8/int4量化
- **技术**:
  - 异常值检测与处理
  - Per-channel量化
  - 动态量化策略

**关键发现**:
```
KV cache分布特性:
- 大部分值集中在零附近
- 存在少量异常值(高幅值)
- 异常值模式与注意力权重相关
```

**量化策略**:
```python
# 伪代码
def kvquant(kv_cache):
    # 1. 检测异常值
    outliers = detect_outliers(kv_cache, threshold=3*std)

    # 2. 分离异常值
    normal_values = kv_cache[~outliers]
    outlier_values = kv_cache[outliers]

    # 3. 量化正常值 (int8)
    quantized_normal = quantize(normal_values, bits=8)

    # 4. 单独存储异常值 (float16或高精度整数)
    stored_outliers = store_outliers(outlier_values)

    return quantized_normal, stored_outliers
```

**DCA相关性**:
- ✅ 完全符合DCA第1部分"算术基础"
- ✅ 提供了异常值处理的成熟方案
- ✅ 支持超长上下文(10M token)

### 3.2 LogQuant (ICLR 2025)

**论文**: [LogQuant: Log-Distributed 2-Bit Quantization](https://openreview.net/forum?id=PHrqpxUczG)

**核心贡献**:
- **2-bit KV cache**: 极致压缩
- **对数分布**: 非线性量化
- **精度**: 在2-bit下保持可接受性能

**技术要点**:
```
量化间隔: 非均匀，基于对数尺度
存储: 2-bit per value
校准: Per-vector calibration
```

**DCA相关性**:
- ⚠️ 2-bit可能过于激进(可能违反DCA误差约束)
- ✅ 对数分布思想可用于定点数缩放

### 3.3 OSCAR (Together AI, 2026) ⭐

**论文**: [OSCAR: 2-bit KV Cache for 128K Context](https://pub.towardsai.net/together-ais-oscar-killed-kv-cache-memory-8x-the-first-2-bit-that-doesn-t-collapse-at-128k-beb06703d678)

**核心贡献**:
- **2-bit**: 支持128K上下文不崩溃
- **开源**: 2026年5月25日开源
- **支持模型**: Qwen3-8B等

**技术要点**:
- 优化的异常值处理
- 混合精度策略
- 动态量化调整

**DCA相关性**:
- ✅ 实际证明2-bit在128K下可行
- ✅ 提供了生产级实现参考

### 3.4 RotateKV (IJCAI 2025)

**论文**: [RotateKV: Accurate and Robust 2-Bit KV Cache Quantization](https://www.ijcai.org/proceedings/2025/0690.pdf)

**核心思想**:
- 利用RoPE的旋转特性
- 优化量化策略
- 提高鲁棒性

**DCA相关性**:
- ✅ 与DCA第8部分"离散微分几何"的旋转思想一致
- ✅ 可用于RoPE优化的KV cache

## 4. 模型量化格式

### 4.1 GGUF K-quants

**规范**: [GGUF K-quants Specification](https://github.com/iuliaturc/gguf-docs/blob/main/k-quants.md)

**格式列表**:
| 格式 | 权重 | 描述 |
|------|------|------|
| Q4_0 | 4-bit | 块量化，32值/块 |
| Q4_1 | 4-bit | 块量化+最小值/最大值 |
| Q5_0 | 5-bit | 块量化，32值/块 |
| Q5_1 | 5-bit | 块量化+最小值/最大值 |
| Q8_0 | 8-bit | 块量化，32值/块 |
| Q2_K | 2-bit | "K-quant", 小型模型 |
| Q3_K | 3-bit | "K-quant", 平衡 |
| Q4_K | 4-bit | "K-quant", 推荐 |
| Q5_K | 5-bit | "K-quant", 高精度 |
| Q6_K | 6-bit | "K-quant", 近似float16 |

**Q4_K细节** (推荐格式):
```
Super-block size: 256 values
Block size: 16 values
Quantization: 4-bit + 缩放因子
```

**DCA相关性**:
- ✅ 完全符合DCA第1部分"有限编码"
- ✅ 提供了生产级格式
- ✅ 广泛支持(llama.cpp, vLLM等)

### 4.2 Qwen3.5-2B配置

**Hugging Face**: [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)

**模型配置**:
```json
{
  "hidden_size": 2048,
  "num_layers": 24,
  "num_heads": 8,
  "num_kv_heads": 2,  // GQA
  "head_dim": 256,
  "intermediate_size": 6144,
  "max_position_embeddings": 262144,
  "rope_theta": 10000000.0,
  "vocab_size": 248320
}
```

**量化建议**:
- 权重: Q4_K (4-bit, 256值/super-block)
- KV cache: int8 (可升级到int4)
- 激活: int16 (Q8.8格式)

## 5. 技术选型建议

### 5.1 Softmax方案

**选择**: **IndexSoftmax + PLA + TopK 三层fallback**

**理由**:
1. **IndexSoftmax**: 成熟、通用、不依赖特定硬件
2. **PLA**: 处理异常值(>2σ)
3. **TopK降级**: 极端情况下的鲁棒保证
4. **长上下文**: IndexSoftmax声称稳定

**参数配置**:
```cpp
struct DiscreteSoftmaxConfig {
    int table_size = 512;          // 查表大小
    int input_min = -8;            // -2σ (Q8.8格式)
    int input_max = 8;             // +2σ (Q8.8格式)
    int num_pla_segments = 8;      // PLA段数
    int top_k_fallback = 128;      // TopK降级阈值
};
```

### 5.2 KV Cache量化方案

**阶段1(v0.2.0)**: **int8量化 + 异常值分离**
- 参考: KVQuant (NeurIPS 2024)
- 精度: int8 (安全、稳定)
- 异常值: float16或int16存储

**阶段2(v0.3.0)**: **int4量化 + 动态调整**
- 参考: OSCAR (2-bit可行)
- 精度: int4 (激进、需验证)
- 策略: 动态调整量化参数

**配置**:
```cpp
struct KVCacheConfig {
    Precision kv_precision = Precision::INT8;  // int8或int4
    bool enable_outlier_detection = true;       // 异常值检测
    float outlier_threshold = 3.0;              // 3σ阈值
    bool dynamic_calibration = true;            // 动态校准
};
```

### 5.3 模型量化格式

**选择**: **Q4_K**

**理由**:
1. **平衡**: 4-bit提供良好的精度/大小权衡
2. **成熟**: llama.cpp等广泛支持
3. **工具链**: 可直接使用转换工具

### 5.4 DCA约束遵循

| DCA部分 | 约束 | 实现方案 |
|---------|------|----------|
| 第1部分 | 有限编码 | 所有张量使用int8/int16/int32 |
| 第2部分 | 代数结构 | 使用IntegerRing进行模运算 |
| 第3部分 | 离散分析 | 用差分替代微分 |
| 第6部分 | 查表技术 | IndexSoftmax查表 |
| 第9部分 | 整数AI | 全整数推理 |
| 第12部分 | 离散优化 | TopK降级策略 |

## 6. 实现路线图

### Phase 1: 基础设施 (Week 1-2)
- [ ] DCA算术基础 (Word, IntegerRing, PrimeField)
- [ ] 整数张量运算 (矩阵乘、量化)
- [ ] GGUF解析器 (Q4_K支持)

### Phase 2: Transformer层 (Week 3-4)
- [ ] RMSNorm (整数实现)
- [ ] RoPE (定点数实现)
- [ ] DiscreteSoftmax (三层fallback)
- [ ] Attention (整数QKV + Softmax)
- [ ] FFN (SiLU激活)

### Phase 3: 模型集成 (Week 5-6)
- [ ] Qwen3.5-2B组装
- [ ] KV Cache管理 (int8量化)
- [ ] 推理循环
- [ ] 采样策略

### Phase 4: 验证与优化 (Week 7-8)
- [ ] 与llama.cpp对比
- [ ] 误差分析
- [ ] 性能优化
- [ ] 文档完善

## 7. 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| IndexSoftmax在128K下不稳定 | 高 | 先测试1K->10K->100K渐进验证 |
| int4 KV cache精度不足 | 中 | 先实现int8，再升级到int4 |
| GGUF解析错误 | 中 | 参考llama.cpp实现 |
| 性能不如预期 | 低 | 使用SIMD优化(AVX-512) |

## 8. 参考资料

### 核心论文
1. [IndexSoftmax (arXiv 2025)](https://arxiv.org/html/2511.21513v2) - 整数Softmax查表方案
2. [KVQuant (NeurIPS 2024)](https://arxiv.org/abs/2401.18079) - KV cache量化，支持10M token
3. [I-BERT (IJCAI 2020)](https://arxiv.org/pdf/2008.03119) - 整数BERT量化
4. [SMX (RISC-V ISA 2024)](https://dl.acm.org/doi/10.1145/3801487.3801836) - 2D自适应查表
5. [OSCAR (Together AI 2026)](https://pub.towardsai.net/together-ais-oscar-killed-kv-cache-memory-8x-the-first-2-bit-that-doesn-t-collapse-at-128k-beb06703d678) - 2-bit KV cache

### 相关工作
6. [LogQuant (ICLR 2025)](https://openreview.net/forum?id=PHrqpxUczG) - 2-bit对数量化
7. [RotateKV (IJCAI 2025)](https://www.ijcai.org/proceedings/2025/0690.pdf) - 2-bit鲁棒量化
8. [DAPA (arXiv 2025)](https://arxiv.org/html/2603.19338v1) - 分布感知PLA

### 技术文档
9. [GGUF K-quants规范](https://github.com/iuliaturc/gguf-docs/blob/main/k-quants.md)
10. [Qwen3.5-2B配置](https://huggingface.co/Qwen/Qwen3.5-2B)
11. [vLLM KV Cache文档](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)

### DCA相关
12. [DCA整理稿](../离散计算机算术_DCA_面向有限计算的整理稿.md)
13. [离散Softmax调研](./discrete_softmax.md)
14. [KV Cache量化调研](./kv_cache_quantization.md)

---

**版本**: 0.1.0
**日期**: 2026-07-05
**作者**: DCA Transformer Team
