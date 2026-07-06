#pragma once

#include <cstdint>
#include <vector>

namespace dca {
namespace transformer {

class DiscreteSoftmax {
public:
    struct Config {
        int table_size = 1024;
        int input_min_q8_8 = -16 * 256;
        int input_max_q8_8 = 0;
        int top_k_fallback = 128;
        bool enable_topk = true;
    };

    struct Stats {
        int64_t lookup_count = 0;
        int64_t underflow_count = 0;
        int64_t topk_count = 0;
        int64_t total_calls = 0;
        double lookup_rate = 0.0;
        double topk_rate = 0.0;
    };

private:
    Config config_;
    Stats stats_;
    std::vector<int32_t> exp_table_q16_;

public:
    explicit DiscreteSoftmax(const Config& config = Config{});

    // Input logits are Q8.8. Output probabilities are Q0.16 in int32_t.
    std::vector<int32_t> Compute(const std::vector<int32_t>& logits_q8_8);

    Stats GetStats() const;
    void ResetStats();

private:
    void InitExpTable();
    int32_t ExpApproxQ16(int32_t shifted_q8_8);
};

class DiscreteSoftmaxSIMD : public DiscreteSoftmax {
public:
    using DiscreteSoftmax::DiscreteSoftmax;

    std::vector<int32_t> ComputeSIMD(const std::vector<int32_t>& logits_q8_8) {
        return Compute(logits_q8_8);
    }
};

} // namespace transformer
} // namespace dca
