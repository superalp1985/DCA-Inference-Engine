#include "discrete_softmax.hpp"

#include <algorithm>
#include <array>

namespace dca {
namespace transformer {

namespace {
constexpr int32_t Q16_ONE = 1 << 16;

int32_t ExpNegQ16Table(int32_t x_q8_8) {
    static constexpr std::array<int32_t, 65> table = {
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 4,
        5, 6, 8, 10, 13, 17, 22, 28, 36, 47, 60, 77, 99,
        127, 162, 209, 268, 344, 442, 567, 728, 935, 1200, 1541, 1979, 2541,
        3263, 4190, 5380, 6907, 8869, 11388, 14623, 18776, 24109, 30957, 39750, 51039, 65536};

    if (x_q8_8 <= -16 * 256) return 0;
    if (x_q8_8 >= 0) return Q16_ONE;
    const int32_t shifted = x_q8_8 + 16 * 256;
    const int32_t step = 64;
    const size_t idx = static_cast<size_t>(shifted / step);
    const int32_t rem = shifted % step;
    const int32_t y0 = table[idx];
    const int32_t y1 = table[idx + 1];
    return y0 + static_cast<int32_t>((static_cast<int64_t>(y1 - y0) * rem) / step);
}
}

DiscreteSoftmax::DiscreteSoftmax(const Config& config) : config_(config) {
    if (config_.table_size < 2) config_.table_size = 2;
    if (config_.input_min_q8_8 >= config_.input_max_q8_8) {
        config_.input_min_q8_8 = -16 * 256;
        config_.input_max_q8_8 = 0;
    }
    InitExpTable();
}

void DiscreteSoftmax::InitExpTable() {
    exp_table_q16_.resize(static_cast<size_t>(config_.table_size));
    const int32_t span = config_.input_max_q8_8 - config_.input_min_q8_8;

    for (int i = 0; i < config_.table_size; ++i) {
        const int32_t x_q8_8 =
            config_.input_min_q8_8 + static_cast<int32_t>(
                (static_cast<int64_t>(span) * i) / (config_.table_size - 1));
        exp_table_q16_[static_cast<size_t>(i)] = ExpNegQ16Table(x_q8_8);
    }
}

int32_t DiscreteSoftmax::ExpApproxQ16(int32_t shifted_q8_8) {
    if (shifted_q8_8 <= config_.input_min_q8_8) {
        ++stats_.underflow_count;
        return 0;
    }
    if (shifted_q8_8 >= config_.input_max_q8_8) {
        ++stats_.lookup_count;
        return Q16_ONE;
    }

    const int32_t span = config_.input_max_q8_8 - config_.input_min_q8_8;
    const int64_t scaled =
        static_cast<int64_t>(shifted_q8_8 - config_.input_min_q8_8) *
        (config_.table_size - 1) * 256 / span;

    int idx = static_cast<int>(scaled / 256);
    int alpha = static_cast<int>(scaled & 0xFF);
    idx = std::clamp(idx, 0, config_.table_size - 2);

    const int32_t y0 = exp_table_q16_[static_cast<size_t>(idx)];
    const int32_t y1 = exp_table_q16_[static_cast<size_t>(idx + 1)];
    ++stats_.lookup_count;
    return y0 + static_cast<int32_t>((static_cast<int64_t>(y1 - y0) * alpha) >> 8);
}

std::vector<int32_t> DiscreteSoftmax::Compute(const std::vector<int32_t>& logits_q8_8) {
    ++stats_.total_calls;
    if (logits_q8_8.empty()) return {};

    const size_t n = logits_q8_8.size();
    const auto max_it = std::max_element(logits_q8_8.begin(), logits_q8_8.end());
    const int32_t max_logit = *max_it;
    const size_t max_index = static_cast<size_t>(std::distance(logits_q8_8.begin(), max_it));

    std::vector<int32_t> exp_values(n, 0);
    int64_t sum = 0;

    if (config_.enable_topk && n > static_cast<size_t>(config_.top_k_fallback)) {
        ++stats_.topk_count;
        const int32_t cutoff = max_logit + config_.input_min_q8_8;
        for (size_t i = 0; i < n; ++i) {
            if (logits_q8_8[i] < cutoff) continue;
            exp_values[i] = ExpApproxQ16(logits_q8_8[i] - max_logit);
            sum += exp_values[i];
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            exp_values[i] = ExpApproxQ16(logits_q8_8[i] - max_logit);
            sum += exp_values[i];
        }
    }

    std::vector<int32_t> probs(n, 0);
    if (sum <= 0) {
        probs[max_index] = Q16_ONE;
        return probs;
    }

    int64_t prob_sum = 0;
    for (size_t i = 0; i < n; ++i) {
        probs[i] = static_cast<int32_t>((static_cast<int64_t>(exp_values[i]) * Q16_ONE) / sum);
        prob_sum += probs[i];
    }

    probs[max_index] += static_cast<int32_t>(Q16_ONE - prob_sum);
    return probs;
}

DiscreteSoftmax::Stats DiscreteSoftmax::GetStats() const {
    Stats out = stats_;
    const int64_t exp_calls = stats_.lookup_count + stats_.underflow_count;
    if (exp_calls > 0) {
        out.lookup_rate = static_cast<double>(stats_.lookup_count) / exp_calls;
    }
    if (stats_.total_calls > 0) {
        out.topk_rate = static_cast<double>(stats_.topk_count) / stats_.total_calls;
    }
    return out;
}

void DiscreteSoftmax::ResetStats() {
    stats_ = Stats{};
}

} // namespace transformer
} // namespace dca
