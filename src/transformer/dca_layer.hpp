#pragma once

#include "../gguf_reader/weight_loader.hpp"

#include <cstdint>
#include <vector>

namespace dca {
namespace transformer {

struct DcaNormProjectionTrace {
    size_t input_size = 0;
    size_t output_size = 0;
    uint8_t input_fraction_bits = 8;
    uint8_t normalized_fraction_bits = 16;
    uint8_t projection_fraction_bits = 16;
    bool normalized_saturated_to_q8_8 = false;
};

struct DcaNormProjectionResult {
    std::vector<int64_t> normalized_q16;
    std::vector<int16_t> normalized_q8_8;
    std::vector<int64_t> projection_q16;
    DcaNormProjectionTrace trace;
};

DcaNormProjectionResult RunDcaNormProjection(
    const std::vector<int16_t>& input_q8_8,
    const std::vector<int32_t>& norm_weight_q16,
    const gguf::LoadedWeight& projection_weight,
    size_t max_outputs = 0);

} // namespace transformer
} // namespace dca
