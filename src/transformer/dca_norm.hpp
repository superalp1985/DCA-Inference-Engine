#pragma once

#include <cstdint>
#include <vector>

namespace dca {
namespace transformer {

int64_t IntSqrtFloor(int64_t value);

std::vector<int64_t> RMSNormQ8_8ToQ16(
    const std::vector<int16_t>& input_q8_8,
    const std::vector<int32_t>& weight_q16,
    int32_t eps_q16 = 1);

std::vector<int16_t> SaturateQ16ToQ8_8(const std::vector<int64_t>& input_q16);

} // namespace transformer
} // namespace dca
