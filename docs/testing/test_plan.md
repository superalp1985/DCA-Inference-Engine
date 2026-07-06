# 实机测试计划

## 测试环境

### 硬件
- 平台: Linux VM (Ubuntu 22.04)
- 编译器: GCC 11.4.0
- Python: 3.10.12

### 软件依赖状态
- ✅ g++ 11.4.0 (可用)
- ❌ cmake (未安装)
- ✅ python3 3.10.12 (可用)
- ❌ objdump (未安装)

### 测试数据
- ✅ Qwen3.5-2B Q4_K_M GGUF: `E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf`
- ✅ llama.cpp基准: `E:\DCA\llama_cpp\llama-cli.exe`

## 测试步骤

### Phase 1: 环境准备
```bash
# 1. 安装cmake
sudo apt update
sudo apt install -y cmake

# 2. 安装binutils (objdump)
sudo apt install -y binutils

# 3. 验证工具
cmake --version
objdump --version
```

### Phase 2: 编译测试
```bash
# 1. 进入项目目录
cd /mnt/e/DCA/dca_transformer

# 2. 创建构建目录
mkdir -p build && cd build

# 3. 配置（DCA约束自动应用）
cmake .. -DCMAKE_BUILD_TYPE=Release

# 4. 编译
make -j$(nproc)

# 预期输出：
# - 编译成功，无错误
# - 生成 dca_transformer 可执行文件
```

### Phase 3: DCA约束验证
```bash
# 运行验证脚本
python3 ../tools/verify_dca.py dca_transformer

# 预期输出：
# ✅ No floating-point instructions found
# ✅ Found X SIMD instructions (integer operations)
# ✅ Overflow wraps correctly
# ✅ All DCA constraints satisfied!
```

### Phase 4: 单元测试
```bash
# 运行单元测试
make test

# 或直接运行
./tests/dca_test_suite

# 预期输出：
# - 所有DCA核心测试通过
# - Word溢出测试通过
# - 定点数测试通过
```

### Phase 5: 基准推理测试

#### 5.1 模型加载测试
```bash
./dca_transformer \
  --model "/mnt/e/DCA/qwen3.5-2b-q4km/Qwen3.5-2B-Q4_K_M.gguf" \
  --verbose

# 预期输出：
# - DCA Transformer 0.1.0
# - Build: OpenMP
# - Model loaded in X.XXs
# - === Model Information ===
# - Parameters: 2B
# - Context Length: 262144
# - Num Layers: 24
```

#### 5.2 简单推理测试
```bash
./dca_transformer \
  --model "/mnt/e/DCA/qwen3.5-2b-q4km/Qwen3.5-2B-Q4_K_M.gguf" \
  --prompt "Hello, world!" \
  --max-tokens 10 \
  --temperature 0.7

# 预期输出：
# - Prompt: Hello, world!
# - === Generation Result ===
# - [生成的文本]
# - --- Statistics ---
# - Tokens generated: 10
# - Time: X.XXs
# - Tokens/sec: XX.XX
```

#### 5.3 性能基准测试
```bash
./dca_transformer \
  --model "/mnt/e/DCA/qwen3.5-2b-q4km/Qwen3.5-2B-Q4_K_M.gguf" \
  --benchmark

# 预期输出：
# - === Benchmark ===
# - Test 1: X tokens, X.XXs, XX.X tok/s
# - Test 2: X tokens, X.XXs, XX.X tok/s
# - Test 3: X tokens, X.XXs, XX.X tok/s
```

### Phase 6: 与llama.cpp对比

#### 6.1 llama.cpp基准
```bash
# 在Windows上运行llama.cpp
cd E:\DCA\llama_cpp
.\llama-cli.exe \
  -m "E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf" \
  -p "Hello, world!" \
  -n 10 \
  --temp 0.7

# 记录输出和时间
```

#### 6.2 对比指标
| 指标 | llama.cpp | DCA Transformer | 差异 |
|------|-----------|-----------------|------|
| 加载时间 | ? | ? | ? |
| 推理速度 | ? tok/s | ? tok/s | ?% |
| 内存使用 | ? GB | ? GB | ?% |
| 输出一致性 | - | - | ?% |

## 潜在问题和解决方案

### 问题1: cmake未安装
```bash
sudo apt install -y cmake
```

### 问题2: 编译错误
```bash
# 检查CMake版本
cmake --version  # 需要 >= 3.15

# 如果版本太低，安装新版
sudo apt install -y cmake
# 或
wget https://github.com/Kitware/CMake/releases/download/v3.28.0/cmake-3.28.0-linux-x86_64.sh
sudo sh cmake-3.28.0-linux-x86_64.sh --prefix=/usr/local
```

### 问题3: 找不到模型文件
```bash
# 检查文件是否存在
ls -lh "/mnt/e/DCA/qwen3.5-2b-q4km/Qwen3.5-2B-Q4_K_M.gguf"

# 如果不存在，需要从E盘复制
cp "/mnt/e/DCA/qwen3.5-2b-q4km/Qwen3.5-2B-Q4_K_M.gguf" .
```

### 问题4: GGUF解析失败
```bash
# 验证GGUF文件完整性
python3 -c "
import struct
with open('/mnt/e/DCA/qwen3.5-2b-q4km/Qwen3.5-2B-Q4_K_M.gguf', 'rb') as f:
    magic = struct.unpack('<I', f.read(4))[0]
    print(f'Magic: {hex(magic)}')
    if magic == 0x46554747:
        print('✅ Valid GGUF file')
    else:
        print('❌ Invalid GGUF file')
"
```

### 问题5: 内存不足
```bash
# 检查可用内存
free -h

# 如果内存不足，减少上下文长度
# 或使用更小的量化格式
```

## 测试记录模板

### 编译记录
```
日期: 2026-07-05
平台: Linux VM (Ubuntu 22.04)
编译器: GCC 11.4.0
CMake: ?

编译命令: cmake .. -DCMAKE_BUILD_TYPE=Release && make -j$(nproc)

编译结果: [成功/失败]
编译时间: ?秒
可执行文件大小: ?MB
```

### 验证记录
```
DCA约束验证: [通过/失败]
- 浮点指令检查: [通过/失败]
- SIMD使用检查: [通过/失败]
- 溢出行为检查: [通过/失败]
```

### 推理测试记录
```
模型: Qwen3.5-2B Q4_K_M
提示词: "Hello, world!"
生成长度: 10 tokens
温度: 0.7

结果:
- 生成文本: [记录]
- 生成时间: ?秒
- 速度: ? tok/s
- 困惑度: ?
```

## 下一步

1. ✅ 环境检查完成
2. ⏳ 安装依赖
3. ⏳ 编译项目
4. ⏳ 验证DCA约束
5. ⏳ 运行测试
6. ⏳ 对比结果

---

**状态**: 准备中
**下一步**: 安装cmake和binutils