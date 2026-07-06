#include "dca_layer.hpp"
#include "dca_norm.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace dca {
namespace transformer {

namespace {

bool WouldSaturateQ16ToQ8_8(int64_t value_q16) {
    int64_t q8_8 = value_q16 >= 0
                       ? (value_q16 + (int64_t{1} << 7)) >> 8
                       : -(((-value_q16) + (int64_t{1} << 7)) >> 8);
    return q8_8 > std::numeric_limits<int16_t>::max() ||
           q8_8 < std::numeric_limits<int16_t>::min();
}

} // namespace

DcaNormProjectionResult RunDcaNormProjection(
    const std::vector<int16_t>& input_q8_8,
    const std::vector<int32_t>& norm_weight_q16,
    const gguf::LoadedWeight& projection_weight,
    size_t max_outputs) {
    if (projection_weight.info.dimensions.size() < 2) {
        throw std::invalid_argument("Projection tensor must be rank-2");
    }
    if (projection_weight.info.dimensions[0] != input_q8_8.size()) {
        throw std::invalid_argument("Projection input dimension mismatch");
    }

    DcaNormProjectionResult result;
    result.trace.input_size = input_q8_8.size();
    result.trace.output_size =
        max_outputs == 0
            ? static_cast<size_t>(projection_weight.info.dimensions[1])
            : std::min(max_outputs, static_cast<size_t>(projection_weight.info.dimensions[1]));

    result.normalized_q16 = RMSNormQ8_8ToQ16(input_q8_8, norm_weight_q16, 1);
    for (int64_t value : result.normalized_q16) {
        if (WouldSaturateQ16ToQ8_8(value)) {
            result.trace.normalized_saturated_to_q8_8 = true;
            break;
        }
    }
    result.normalized_q8_8 = SaturateQ16ToQ8_8(result.normalized_q16);
    result.projection_q16 =
        gguf::ProjectKQuantQ8_8ToQ16(projection_weight, result.normalized_q8_8, max_outputs);

    return result;
}

} // namespace transformer
} // namespace dca
