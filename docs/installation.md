# 安装指南

## 系统要求

### 最低配置
- CPU: x86_64 / ARM64，支持SSE4.2或NEON
- RAM: 4GB（1B模型）, 8GB（3B模型）
- 操作系统: Linux (kernel 4.4+), Windows 10+, macOS 11+

### 推荐配置
- CPU: 8核或更多，支持AVX2/AVX-512
- RAM: 16GB或更多
- 操作系统: Linux 5.10+, Windows 11+, macOS 12+

## 依赖项

### 必需依赖
- **C++编译器**: GCC 9+, Clang 10+, 或 MSVC 2019+
- **CMake**: 3.15或更高版本
- **pthread**: 线程库（Linux/macOS自带，Windows需MinGW-w64）
- **objdump**: 用于验证二进制（通常与binutils一起安装）

### 编译器要求（DCA约束）

DCA实现必须满足以下约束，编译时会自动检查：

1. **禁止浮点优化**: 必须使用`-fno-fast-math`
2. **整数溢出定义**: 必须使用`-fwrapv`（避免UB）
3. **无浮点寄存器**: 必须使用`-mfpmath=sse`
4. **严格精度**: 必须使用`-fexcess-precision=std`

### 可选依赖
- **OpenMP**: 用于自动并行化（推荐）
- **NUMA库**: 用于NUMA感知内存分配（Linux）
- **Intel TBB**: 用于任务调度（可选）

## 编译安装

### Linux/macOS

```bash
# 1. 克隆仓库
git clone https://github.com/your-username/dca-transformer.git
cd dca-transformer

# 2. 创建构建目录
mkdir build && cd build

# 3. 配置
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCA_ENABLE_OPENMP=ON \
  -DCA_ENABLE_NUMA=ON

# 4. 编译
make -j$(nproc)

# 5. 验证DCA约束（重要！）
python tools/verify_dca.py build/dca_transformer

# 应该看到：
# ✅ No floating-point instructions found
# ✅ Found X SIMD instructions (integer operations)
# ✅ Overflow wraps correctly
# ✅ All DCA constraints satisfied!

# 6. 安装（可选）
sudo make install
```

### Windows (Visual Studio)

```powershell
# 1. 克隆仓库
git clone https://github.com/your-username/dca-transformer.git
cd dca-transformer

# 2. 创建构建目录
mkdir build
cd build

# 3. 配置
cmake .. -G "Visual Studio 16 2019" -A x64

# 4. 编译
cmake --build . --config Release

# 5. 安装
cmake --install .
```

### Windows (MinGW)

```bash
# 1. 克隆仓库
git clone https://github.com/your-username/dca-transformer.git
cd dca-transformer

# 2. 创建构建目录
mkdir build && cd build

# 3. 配置
cmake .. -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release

# 4. 编译
mingw32-make -j$(nproc)

# 5. 安装
mingw32-make install
```

## CMake选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `CMAKE_BUILD_TYPE` | `Release` | 构建类型：Debug/Release/RelWithDebInfo |
| `DCA_ENABLE_OPENMP` | `ON` | 启用OpenMP并行化 |
| `DCA_ENABLE_NUMA` | `OFF` | 启用NUMA感知内存分配 |
| `DCA_BUILD_TESTS` | `ON` | 构建测试套件 |
| `DCA_BUILD_BENCHMARKS` | `ON` | 构建性能测试 |
| `DCA_ENABLE_AVX512` | `OFF` | 启用AVX-512指令集 |
| `DCA_USE_TBB` | `OFF` | 使用Intel TBB调度器 |

## 验证安装

```bash
# 运行单元测试
cd build
make test

# 验证DCA约束
python ../tools/verify_dca.py dca_transformer

# 检查版本
./dca_transformer --version
```

## 常见问题

### Q: 编译时出现"undefined reference to pthread_create"
A: 确保链接了pthread库：`-lpthread`

### Q: OpenMP相关的错误
A: 安装libomp（Linux: `sudo apt install libomp-dev`）

### Q: NUMA相关的错误
A: 安装libnuma（Linux: `sudo apt install libnuma-dev`）

### Q: Windows下找不到pthreads
A: 使用MinGW-w64或安装MSYS2

## 下一步

安装完成后，请参考[快速开始](../README.md#-usage)开始使用。