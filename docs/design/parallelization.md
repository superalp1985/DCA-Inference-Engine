# 多线程并行策略

## 目标

- 充分利用CPU多核
- 最小化同步开销
- 保持DCA可验证性（可重现结果）

## 并行层级

### 1. 层级并行

每个Transformer Block独立计算，无数据依赖：

```
Layer 0 ──┐
Layer 1 ──┤
Layer 2 ──┤  ← 可并行执行（流水线）
Layer 3 ──┤
...      ──┤
Layer 23 ──┘
```

**实现策略**:
- 使用任务队列，每个Block作为一个任务
- 依赖关系：只能依赖前面的层
- 适合batch推理或长上下文中的分段处理

### 2. 注意力头并行

Qwen3.5-2B有8个注意力头，每个头独立计算：

```cpp
std::vector<std::thread> threads;
std::vector<std::vector<int16_t>> head_outputs(num_heads);

for (int h = 0; h < num_heads; ++h) {
    threads.emplace_back([&, h]() {
        head_outputs[h] = ComputeAttentionHead(
            hidden_states, h, key_cache, value_cache);
    });
}

for (auto& t : threads) {
    t.join();
}
```

**优点**:
- 无数据依赖
- 线程间仅需合并结果（concat或加权）

### 3. 序列位置并行（长上下文）

对于128K长序列，分块处理注意力：

```
序列: [0...127999]
      ↓ 分块
Block 0: [0...15999]   → Thread 0
Block 1: [16000...31999] → Thread 1
Block 2: [32000...47999] → Thread 2
Block 3: [48000...63999] → Thread 3
...
```

**注意**:
- 每个块需要访问全局KV cache
- 需要处理边界情况（causal mask）
- 适合预填充阶段

### 4. 矩阵乘法并行

整数矩阵乘法的分块并行：

```cpp
// A: [M, K], B: [K, N], C: [M, N]
// 分块大小: TILE_M, TILE_K, TILE_N

void ParallelMatMul(
    const int16_t* A, const int16_t* B, int16_t* C,
    int M, int K, int N) {

    std::vector<std::thread> threads;
    int num_blocks_m = (M + TILE_M - 1) / TILE_M;
    int num_threads = std::thread::hardware_concurrency();

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = t; i < num_blocks_m; i += num_threads) {
                int row_start = i * TILE_M;
                int row_end = std::min(row_start + TILE_M, M);

                for (int j = 0; j < N; j += TILE_N) {
                    ComputeTile(A, B, C, row_start, row_end, j,
                               std::min(j + TILE_N, N), K);
                }
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }
}
```

### 5. FFN并行

FFN包含两个线性层，中间有SiLU激活：

```
Input
  ↓
Linear1 (并行) → Intermediate
  ↓
SiLU (并行) → Activated
  ↓
Linear2 (并行) → Output
```

**实现**:
- Linear1/Linear2的矩阵乘法并行
- SiLU激活可逐元素并行（SIMD优先）

## 线程池设计

```cpp
class ThreadPool {
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    std::mutex queue_mutex_;
    std::condition_variable condition_;
    std::atomic<bool> stop_;

public:
    ThreadPool(size_t num_threads);
    ~ThreadPool();

    // 提交任务，返回future
    template<class F, class... Args>
    auto Enqueue(F&& f, Args&&... args)
        -> std::future<typename std::result_of<F(Args...)>::type>;

    size_t NumThreads() const { return workers_.size(); }
};
```

## NUMA感知

对于多CPU系统，需要考虑NUMA拓扑：

```cpp
class NUMAAwareAllocator {
    // 每个NUMA节点独立的内存池
    std::vector<void*> pools_;

public:
    // 在指定NUMA节点分配
    void* Allocate(size_t size, int numa_node);

    // 绑定线程到NUMA节点
    static void BindThreadToNUMANode(std::thread& t, int node);
};
```

## 负载均衡策略

### 动态任务分配

```cpp
// 工作窃取(work-stealing)队列
class WorkStealingQueue {
    std::deque<std::function<void()>> local_queue_;
    std::mutex mutex_;

public:
    bool TryPop(std::function<void()>& task);
    void Push(std::function<void()> task);

    // 从其他队列窃取任务
    bool Steal(std::function<void()>& task);
};
```

### 自适应块大小

根据实际性能动态调整并行度：

```cpp
class AdaptiveParallelizer {
    std::atomic<int> optimal_block_size_{TILE_SIZE};

    void UpdateOptimalSize(int block_size, double time_ms) {
        // 基于历史数据选择最优块大小
        if (time_ms < best_time_) {
            optimal_block_size_.store(block_size);
            best_time_ = time_ms;
        }
    }
};
```

## SIMD与多线程结合

优先使用SIMD进行数据级并行，线程进行任务级并行：

```cpp
// 每个线程内部使用SIMD
void ParallelDotProductSIMD(
    const int16_t* a, const int16_t* b, int32_t* c,
    int M, int K) {

    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < M; ++i) {
        int32_t sum = 0;
        // AVX2 / AVX-512 SIMD
        #pragma omp simd reduction(+:sum)
        for (int j = 0; j < K; ++j) {
            sum += a[i * K + j] * b[j];
        }
        c[i] = sum;
    }
}
```

## 同步与缓存一致性

### 最小化同步

```cpp
// 错误：每个元素都加锁
#pragma omp parallel for
for (int i = 0; i < N; ++i) {
    std::lock_guard<std::mutex> lock(mutex_);
    result[i] = Compute(i);
}

// 正确：私有局部变量，最后合并
#pragma omp parallel for
for (int i = 0; i < N; ++i) {
    int32_t local_result = Compute(i);
    result[i] = local_result;  // 无锁写入
}
```

### False Sharing避免

```cpp
// 错误：每个线程写入相邻元素
struct Bad {
    std::atomic<int> counter[16];  // 在同一cache line
};

// 正确：padding避免false sharing
struct Good {
    alignas(64) std::atomic<int> counter;
    char padding[64 - sizeof(std::atomic<int>)];
};
```

## 可重现性保证

多线程可能引入非确定性，需要保证结果可重现：

```cpp
class DeterministicExecutor {
    // 固定线程数
    int num_threads_;

    // 有序任务队列
    std::vector<std::function<void()>> ordered_tasks_;

public:
    // 执行任务，保证顺序
    template<typename F>
    auto ExecuteDeterministic(F&& func) -> decltype(func()) {
        // 使用线程池但保证任务按固定顺序分配
        int thread_id = current_task_++ % num_threads_;
        return ExecuteOnThread(thread_id, std::forward<F>(func));
    }
};
```

## 性能监控

```cpp
class ParallelMetrics {
    struct ThreadMetrics {
        std::chrono::nanoseconds busy_time{0};
        std::chrono::nanoseconds idle_time{0};
        size_t tasks_completed{0};
    };

    std::vector<ThreadMetrics> thread_metrics_;

public:
    void StartTask(int thread_id);
    void EndTask(int thread_id);

    // 计算并行效率
    double Efficiency() const {
        double total_busy = TotalBusyTime();
        double total_wall = TotalWallTime();
        double theoretical_max = num_threads_ * total_wall;
        return total_busy / theoretical_max;
    }

    void PrintReport();
};
```

## 实现优先级

1. **高优先级**:
   - [x] 注意力头并行（无依赖，易实现）
   - [x] 矩阵乘法并行（核心计算）

2. **中优先级**:
   - [ ] FFN并行
   - [ ] 长上下文分块处理

3. **低优先级**:
   - [ ] NUMA感知（需要多CPU系统）
   - [ ] 工作窃取（复杂度高）

## 测试策略

1. **正确性测试**:
   - 对比单线程结果
   - 验证随机种子一致性

2. **性能测试**:
   - 不同线程数的加速比
   - Amdahl定律验证
   - 缓存命中率分析

3. **稳定性测试**:
   - 长时间运行无泄漏
   - 负载变化下的稳定性

## 参考资料

- [C++ Concurrency in Action](https://www.manning.com/books/c-plus-plus-concurrency-in-action-second-edition)
- [Intel TBB](https://www.threadingbuildingblocks.org/)
- [OpenMP规范](https://www.openmp.org/)