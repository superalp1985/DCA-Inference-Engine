#include "dca_sampler.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace dca {
namespace sampling {
namespace {

constexpr int64_t Q16_ONE = 65536;

int64_t TableInterpolateQ16(
    int64_t x_q16,
    int64_t min_q16,
    int64_t max_q16,
    const std::array<int32_t, 65>& table) {
    static constexpr int64_t step = Q16_ONE / 4;
    if (x_q16 <= min_q16) return table.front();
    if (x_q16 >= max_q16) return table.back();
    const int64_t offset = x_q16 - min_q16;
    const size_t idx = static_cast<size_t>(offset / step);
    const int64_t rem = offset % step;
    const int64_t y0 = table[idx];
    const int64_t y1 = table[idx + 1];
    return y0 + ((y1 - y0) * rem) / step;
}

int64_t ExpNegQ16(int64_t x_q16) {
    static constexpr std::array<int32_t, 65> exp_neg_table = {
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 4,
        5, 6, 8, 10, 13, 17, 22, 28, 36, 47, 60, 77, 99,
        127, 162, 209, 268, 344, 442, 567, 728, 935, 1200, 1541, 1979, 2541,
        3263, 4190, 5380, 6907, 8869, 11388, 14623, 18776, 24109, 30957, 39750, 51039, 65536};
    return TableInterpolateQ16(x_q16, -16 * Q16_ONE, 0, exp_neg_table);
}

uint64_t HashHistory(const std::vector<int>& history, int step, int64_t seed) {
    uint64_t state = seed >= 0
                         ? static_cast<uint64_t>(seed)
                         : 1469598103934665603ULL;
    state ^= static_cast<uint64_t>(step + 0x9e3779b9);
    state *= 1099511628211ULL;
    for (int token : history) {
        state ^= static_cast<uint32_t>(token);
        state *= 1099511628211ULL;
    }
    if (state == 0) state = 0x9e3779b97f4a7c15ULL;
    return state;
}

uint64_t XorShift64(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

int64_t ClampI64MulDivQ16(int64_t value_q16, int32_t divisor_q16) {
    if (divisor_q16 <= 0) return value_q16;
    return (value_q16 * Q16_ONE) / divisor_q16;
}

struct Candidate {
    int id = 0;
    int64_t logit_q16 = 0;
    int64_t weight_q16 = 0;
};

bool CandidateGreater(const Candidate& a, const Candidate& b) {
    if (a.logit_q16 != b.logit_q16) return a.logit_q16 > b.logit_q16;
    return a.id < b.id;
}

DcaSampleResult Greedy(const std::vector<int64_t>& logits_q16) {
    size_t best = 0;
    int64_t best_value = logits_q16[0];
    for (size_t i = 1; i < logits_q16.size(); ++i) {
        if (logits_q16[i] > best_value) {
            best = i;
            best_value = logits_q16[i];
        }
    }
    return {static_cast<int>(best), best_value, 65536, 1, true};
}

} // namespace

DcaSampleResult SampleLogitsQ16(
    const std::vector<int64_t>& logits_q16,
    const DcaSamplingConfig& config,
    const std::vector<int>& history,
    int step) {
    if (logits_q16.empty()) {
        throw std::invalid_argument("DCA sampler requires at least one logit");
    }

    if (config.temperature_q16 <= 0 || config.top_k == 1) {
        return Greedy(logits_q16);
    }

    const int vocab_size = static_cast<int>(logits_q16.size());
    int k = config.top_k <= 0 ? vocab_size : std::min(config.top_k, vocab_size);
    k = std::max(k, 1);

    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        candidates.push_back({i, logits_q16[static_cast<size_t>(i)], 0});
    }

    if (k < vocab_size) {
        std::partial_sort(
            candidates.begin(),
            candidates.begin() + k,
            candidates.end(),
            CandidateGreater);
        candidates.resize(static_cast<size_t>(k));
    } else {
        std::sort(candidates.begin(), candidates.end(), CandidateGreater);
    }

    const int64_t max_logit = candidates.front().logit_q16;
    int64_t total_weight = 0;
    const int64_t min_diff = -16LL * static_cast<int64_t>(config.temperature_q16);
    for (auto& candidate : candidates) {
        int64_t diff_q16 = candidate.logit_q16 - max_logit;
        if (diff_q16 < min_diff) diff_q16 = min_diff;
        const int64_t scaled_q16 = ClampI64MulDivQ16(diff_q16, config.temperature_q16);
        candidate.weight_q16 = std::max<int64_t>(ExpNegQ16(scaled_q16), 0);
        total_weight += candidate.weight_q16;
    }

    if (total_weight <= 0) return Greedy(logits_q16);

    int keep = static_cast<int>(candidates.size());
    if (config.top_p_q16 > 0 && config.top_p_q16 < Q16_ONE) {
        const int64_t threshold =
            std::max<int64_t>(1, (total_weight * config.top_p_q16 + Q16_ONE - 1) >> 16);
        int64_t cumulative = 0;
        keep = 0;
        while (keep < static_cast<int>(candidates.size()) && cumulative < threshold) {
            cumulative += candidates[static_cast<size_t>(keep)].weight_q16;
            ++keep;
        }
        keep = std::max(keep, 1);
        candidates.resize(static_cast<size_t>(keep));
        total_weight = 0;
        for (const auto& candidate : candidates) total_weight += candidate.weight_q16;
    }

    if (total_weight <= 0) return Greedy(logits_q16);

    uint64_t rng_state = HashHistory(history, step, config.seed);
    const uint64_t draw = XorShift64(rng_state) % static_cast<uint64_t>(total_weight);
    uint64_t cumulative = 0;
    for (const auto& candidate : candidates) {
        cumulative += static_cast<uint64_t>(candidate.weight_q16);
        if (draw < cumulative) {
            const int32_t prob_q16 = static_cast<int32_t>(
                std::min<int64_t>((candidate.weight_q16 * Q16_ONE) / total_weight, 65536));
            return {candidate.id, candidate.logit_q16, prob_q16,
                    static_cast<int>(candidates.size()), false};
        }
    }

    const auto& fallback = candidates.back();
    const int32_t prob_q16 = static_cast<int32_t>(
        std::min<int64_t>((fallback.weight_q16 * Q16_ONE) / total_weight, 65536));
    return {fallback.id, fallback.logit_q16, prob_q16,
            static_cast<int>(candidates.size()), false};
}

} // namespace sampling
} // namespace dca
