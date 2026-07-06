#pragma once

#include <cstdint>
#include <vector>

namespace dca {
namespace sampling {

struct DcaSamplingConfig {
    int32_t temperature_q16 = 0;    // 0 means greedy.
    int top_k = 1;                  // 1 means greedy; <= 0 means no K limit.
    int32_t top_p_q16 = 65536;      // Q16 nucleus threshold; 65536 means disabled.
    int64_t seed = -1;              // -1 derives a deterministic seed from history.
};

struct DcaSampleResult {
    int token_id = -1;
    int64_t logit_q16 = 0;
    int32_t probability_q16 = 0;
    int candidate_count = 0;
    bool greedy = true;
};

DcaSampleResult SampleLogitsQ16(
    const std::vector<int64_t>& logits_q16,
    const DcaSamplingConfig& config,
    const std::vector<int>& history,
    int step);

} // namespace sampling
} // namespace dca
