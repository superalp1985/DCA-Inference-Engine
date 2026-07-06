# 项目设计文档

## 总体架构

```
┌─────────────────────────────────────────────────────────────┐
│                        用户输入                                │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    Tokenizer                                  │
│  - BPE分词                                                    │
│  - Qwen3.5词表 (248,320 tokens)                               │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    Embedding Layer                            │
│  - Token嵌入 → int32/int64 定点数                             │
│  - 位置嵌入 (RoPE)                                            │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│              Transformer Blocks (x24)                         │
│  ┌───────────────────────────────────────────────────────┐   │
│  │  RMSNorm → Attention → RMSNorm → FFN                  │   │
│  │    ↓           ↓           ↓         ↓                  │   │
│  │  整数运算    离散Softmax  整数运算   整数激活            │   │
│  └───────────────────────────────────────────────────────┘   │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    Output Projection                          │
│  - Linear → Logits (int32)                                   │
│  - 离散Softmax                                                │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                      Sampling                                  │
│  - Top-K / Top-P (整数实现)                                   │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                      输出Token                                 │
└─────────────────────────────────────────────────────────────┘
```

## 核心组件设计

### 1. DCA算术基础 (`dca_core/`)

#### Word[w] 类型
```cpp
template<int BITS>
class Word {
    static_assert(BITS == 8 || BITS == 16 || BITS == 32 || BITS == 64);

    using ValueType = std::conditional_t<BITS <= 16, int16_t, int64_t>;

    ValueType value_;

public:
    // 模加法：回绕语义
    Word<BITS> Add(const Word<BITS>& other) const;

    // 饱和加法
    Word<BITS> SaturatingAdd(const Word<BITS>& other) const;

    // 乘法
    Word<BITS> Multiply(const Word<BITS>& other) const;
};
```

#### 整数环
```cpp
class IntegerRing {
    int64_t modulus_;

public:
    // 模运算
    int64_t Add(int64_t a, int64_t b) const;
    int64_t Mul(int64_t a, int64_t b) const;
    int64_t Inv(int64_t a) const;  // 乘法逆元
};
```

### 2. 整数张量 (`dca_tensor/`)

#### 量化张量
```cpp
template<typename T, int ScaleBits>
class QuantizedTensor {
    std::vector<T> data_;        // 量化后的值
    int32_t scale_;              // 缩放因子（定点格式）
    int32_t zero_point_;         // 零点

public:
    // 从浮点量化
    void FromFloat(const float* data, size_t size);

    // 反量化到浮点（仅用于验证）
    std::vector<float> ToFloat() const;

    // 整数矩阵乘法
    QuantizedTensor<T, ScaleBits> MatMul(
        const QuantizedTensor<T, ScaleBits>& other) const;
};
```

### 3. Transformer层 (`transformer/`)

#### 注意力机制
```cpp
class IntegerAttention {
    // KV Cache (int8/int16)
    TensorCache key_cache_;
    TensorCache value_cache_;

    // 离散Softmax
    DiscreteSoftmax softmax_;

public:
    // 前向传播
    std::vector<int16_t> Forward(
        const std::vector<int32_t>& hidden_states,
        int64_t start_pos,
        int64_t seq_len);

private:
    // QKV投影（整数矩阵乘）
    std::vector<int32_t> QKVProjection(
        const std::vector<int16_t>& input);

    // 注意力分数计算（点积）
    std::vector<int32_t> ComputeScores(
        const std::vector<int16_t>& query,
        const std::vector<int16_t>& keys);

    // 上下文聚合
    std::vector<int16_t> Aggregate(
        const std::vector<int16_t>& weights,
        const std::vector<int16_t>& values);
};
```

#### RMSNorm
```cpp
class IntegerRMSNorm {
    int32_t scale_;  // 固定缩放因子
    float eps_;      // epsilon（浮点，仅用于计算参考）

public:
    // 整数RMSNorm
    std::vector<int16_t> Forward(
        const std::vector<int16_t>& input);

private:
    // RMS计算（整数平方根近似）
    int32_t ComputeRMS(const std::vector<int16_t>& input);
};
```

### 4. GGUF解析器 (`gguf_reader/`)

#### GGUF文件结构
```
GGUF File:
├── Header
│   ├── Magic (4 bytes)
│   ├── Version (4 bytes)
│   ├── Tensor Count (8 bytes)
│   └── Metadata KV Count (8 bytes)
├── Metadata Key-Value Pairs
│   ├── Key (string)
│   └── Value (various types)
└── Tensor Data
    ├── Tensor Name
    ├── Dimensions
    ├── Data Type (Q4_K, Q5_K, etc.)
    └── Raw Data
```

#### 解析器接口
```cpp
class GGUFReader {
    std::ifstream file_;
    GGUFHeader header_;
    std::unordered_map<std::string, GGUFTensorInfo> tensors_;

public:
    // 打开GGUF文件
    bool Open(const std::string& path);

    // 获取元数据
    std::string GetMetadata(const std::string& key);

    // 加载张量
    std::vector<int8_t> LoadTensor(const std::string& name);

    // 获取模型配置
    QwenConfig GetConfig();
};
```

### 5. Qwen3.5-2B模型 (`model/`)

#### 模型配置
```cpp
struct QwenConfig {
    // 模型结构
    int64_t hidden_size = 2048;
    int64_t num_layers = 24;
    int64_t num_heads = 8;
    int64_t num_kv_heads = 2;  // GQA
    int64_t head_dim = 256;
    int64_t intermediate_size = 6144;

    // 注意力
    int64_t max_position_embeddings = 262144;
    double rope_theta = 10000000.0;

    // 词表
    int64_t vocab_size = 248320;
};
```

## 数据流设计

### 1. 推理流程

```
输入文本 "Hello world"
    ↓
Tokenizer → [15496, 2159]  (token IDs)
    ↓
Embedding → [2048维向量 x 2] (int32)
    ↓
Layer 1 → [2048维向量 x 2] (int16)
    ↓
Layer 2 → [2048维向量 x 2] (int16)
    ...
    ↓
Layer 24 → [2048维向量 x 2] (int16)
    ↓
Output Projection → [248320维 logits] (int32)
    ↓
Softmax → [248320维概率] (int16)
    ↓
Sampling → 下一个token ID
```

### 2. 量化方案

| 层 | 输入格式 | 权重格式 | 输出格式 | 缩放因子 |
|---|---|---|---|---|
| Embedding | int32 | int8/int16 | int32 | 2^8 |
| QKV Projection | int32 | Q4_K | int32 | 动态 |
| Attention Scores | int32 | - | int16 | 2^-4 |
| KV Cache | - | - | int8 | 2^-6 |
| FFN | int16 | Q4_K | int16 | 动态 |
| Output | int16 | int8 | int32 | 2^8 |

### 3. 内存管理

#### KV Cache布局
```cpp
struct KVCacheBlock {
    // Shape: [num_layers, num_kv_heads, seq_len, head_dim]
    std::vector<std::vector<int8_t>> keys;
    std::vector<std::vector<int8_t>> values;

    // 每层独立量化参数
    struct QuantParams {
        int8_t key_scale;
        int8_t value_scale;
    };
    std::vector<QuantParams> scales;
};
```

## 误差控制策略

### 1. 每层误差记录

```cpp
struct LayerErrorMetrics {
    // 输入/输出的统计信息
    double input_mean;
    double input_std;
    double output_mean;
    double output_std;

    // 与float32的误差
    double max_abs_error;
    double mean_abs_error;
    double l2_error;

    // 关键指标
    double top_k_preservation;  // Top-K保持率
};
```

### 2. 累积误差跟踪

```cpp
class ErrorTracker {
    std::vector<LayerErrorMetrics> layer_metrics_;

public:
    // 记录每层误差
    void RecordLayer(int layer_idx, const LayerErrorMetrics& metrics);

    // 计算端到端误差
    EndToEndError ComputeTotalError();

    // 生成报告
    void GenerateReport(const std::string& path);
};
```

### 3. 验证流程

1. **单元验证**: 每个组件对比float32实现
2. **层验证**: 每层输入/输出对比
3. **端到端验证**: 最终输出对比
4. **长上下文验证**: 128K长度下稳定性测试

## 实现里程碑

### 阶段1: 核心基础设施 (Week 1-2)
- [ ] DCA算术基础
- [ ] 整数张量运算
- [ ] GGUF解析器
- [ ] Tokenizer

### 阶段2: Transformer层 (Week 3-4)
- [ ] RMSNorm
- [ ] RoPE位置编码
- [ ] 离散Softmax
- [ ] 注意力机制
- [ ] FFN

### 阶段3: 模型集成 (Week 5-6)
- [ ] Qwen3.5-2B模型组装
- [ ] KV Cache管理
- [ ] 推理循环
- [ ] 采样策略

### 阶段4: 验证与优化 (Week 7-8)
- [ ] 与llama.cpp对比
- [ ] 误差分析
- [ ] 性能优化
- [ ] 文档完善

## 参考资料

- [DCA整理稿](../../离散计算机算术_DCA_面向有限计算的整理稿.md)
- [离散Softmax调研](./discrete_softmax.md)
- [KV Cache量化调研](./kv_cache_quantization.md)
- [Qwen3.5-2B配置](../../base/Qwen3.5-2B/config.json)