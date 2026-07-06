#include "k_quant.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace dca {
namespace gguf {
namespace kquant {

namespace {

int64_t ShiftRightRound(int64_t value, int shift) {
    if (shift <= 0) return value;
    const int64_t add = int64_t{1} << (shift - 1);
    if (value >= 0) return (value + add) >> shift;
    return -(((-value) + add) >> shift);
}

int32_t ClampI32(int64_t value) {
    return static_cast<int32_t>(std::clamp<int64_t>(
        value,
        std::numeric_limits<int32_t>::min(),
        std::numeric_limits<int32_t>::max()));
}

uint16_t ReadU16(const uint8_t* p) {
    uint16_t value = 0;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

void GetScaleMinK4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

} // namespace

int32_t HalfToQ16(uint16_t half) {
    const bool negative = (half & 0x8000u) != 0;
    const int exp = static_cast<int>((half >> 10) & 0x1Fu);
    const int mant = static_cast<int>(half & 0x03FFu);

    int64_t q16 = 0;
    if (exp == 0) {
        q16 = ShiftRightRound(mant, 8);
    } else if (exp == 31) {
        q16 = std::numeric_limits<int32_t>::max();
    } else {
        q16 = 1024 + mant;
        const int shift = exp - 9;
        if (shift >= 0) {
            if (shift > 21) return negative ? std::numeric_limits<int32_t>::min()
                                            : std::numeric_limits<int32_t>::max();
            q16 <<= shift;
        } else {
            q16 = ShiftRightRound(q16, -shift);
        }
    }

    if (negative) q16 = -q16;
    return ClampI32(q16);
}

int32_t Float32BitsToQ16(uint32_t bits) {
    const bool negative = (bits & 0x80000000u) != 0;
    const int exp = static_cast<int>((bits >> 23) & 0xFFu);
    const int mant = static_cast<int>(bits & 0x7FFFFFu);

    int64_t q16 = 0;
    if (exp == 0) {
        q16 = ShiftRightRound(mant, 133);
    } else if (exp == 255) {
        q16 = std::numeric_limits<int32_t>::max();
    } else {
        q16 = (int64_t{1} << 23) | mant;
        const int shift = exp - 134;
        if (shift >= 0) {
            if (shift > 39) return negative ? std::numeric_limits<int32_t>::min()
                                            : std::numeric_limits<int32_t>::max();
            q16 <<= shift;
        } else {
            q16 = ShiftRightRound(q16, -shift);
        }
    }

    if (negative) q16 = -q16;
    return ClampI32(q16);
}

int64_t DotQ4KInt8Q16(
    const uint8_t* block,
    const int8_t* vector,
    size_t count,
    size_t vector_stride) {
    count = std::min(count, QK_K);

    const int32_t d = HalfToQ16(ReadU16(block));
    const int32_t dmin = HalfToQ16(ReadU16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qs = block + 16;

    int64_t acc = 0;
    size_t produced = 0;
    int scale_idx = 0;
    size_t q_offset = 0;
    for (int group64 = 0; group64 < 4 && produced < count; ++group64) {
        uint8_t sc = 0;
        uint8_t minv = 0;
        GetScaleMinK4(scale_idx++, scales, sc, minv);
        const int64_t d1 = static_cast<int64_t>(d) * sc;
        const int64_t m1 = static_cast<int64_t>(dmin) * minv;
        GetScaleMinK4(scale_idx++, scales, sc, minv);
        const int64_t d2 = static_cast<int64_t>(d) * sc;
        const int64_t m2 = static_cast<int64_t>(dmin) * minv;

        for (int l = 0; l < 32 && produced < count; ++l, ++produced) {
            const int q = qs[q_offset + static_cast<size_t>(l)] & 0x0F;
            const int64_t w_q16 = d1 * q - m1;
            acc += w_q16 * vector[produced * vector_stride];
        }
        for (int l = 0; l < 32 && produced < count; ++l, ++produced) {
            const int q = qs[q_offset + static_cast<size_t>(l)] >> 4;
            const int64_t w_q16 = d2 * q - m2;
            acc += w_q16 * vector[produced * vector_stride];
        }
        q_offset += 32;
    }

    return acc;
}

void DecodeQ4KBlockQ16(const uint8_t* block, int32_t* out, size_t count) {
    count = std::min(count, QK_K);
    const int32_t d = HalfToQ16(ReadU16(block));
    const int32_t dmin = HalfToQ16(ReadU16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qs = block + 16;

    size_t produced = 0;
    int scale_idx = 0;
    size_t q_offset = 0;
    for (int group64 = 0; group64 < 4 && produced < count; ++group64) {
        uint8_t sc = 0;
        uint8_t minv = 0;
        GetScaleMinK4(scale_idx++, scales, sc, minv);
        const int64_t d1 = static_cast<int64_t>(d) * sc;
        const int64_t m1 = static_cast<int64_t>(dmin) * minv;
        GetScaleMinK4(scale_idx++, scales, sc, minv);
        const int64_t d2 = static_cast<int64_t>(d) * sc;
        const int64_t m2 = static_cast<int64_t>(dmin) * minv;

        for (int l = 0; l < 32 && produced < count; ++l, ++produced) {
            out[produced] = ClampI32(d1 * (qs[q_offset + static_cast<size_t>(l)] & 0x0F) - m1);
        }
        for (int l = 0; l < 32 && produced < count; ++l, ++produced) {
            out[produced] = ClampI32(d2 * (qs[q_offset + static_cast<size_t>(l)] >> 4) - m2);
        }
        q_offset += 32;
    }
}

int64_t DotQ5KInt8Q16(
    const uint8_t* block,
    const int8_t* vector,
    size_t count,
    size_t vector_stride) {
    count = std::min(count, QK_K);

    const int32_t d = HalfToQ16(ReadU16(block));
    const int32_t dmin = HalfToQ16(ReadU16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qh = block + 16;
    const uint8_t* ql = block + 48;

    int64_t acc = 0;
    size_t produced = 0;
    int scale_idx = 0;
    size_t q_offset = 0;
    uint8_t high_low = 1;
    uint8_t high_high = 2;
    for (int group64 = 0; group64 < 4 && produced < count; ++group64) {
        uint8_t sc = 0;
        uint8_t minv = 0;
        GetScaleMinK4(scale_idx++, scales, sc, minv);
        const int64_t d1 = static_cast<int64_t>(d) * sc;
        const int64_t m1 = static_cast<int64_t>(dmin) * minv;
        GetScaleMinK4(scale_idx++, scales, sc, minv);
        const int64_t d2 = static_cast<int64_t>(d) * sc;
        const int64_t m2 = static_cast<int64_t>(dmin) * minv;

        for (int l = 0; l < 32 && produced < count; ++l, ++produced) {
            int q = ql[q_offset + static_cast<size_t>(l)] & 0x0F;
            if ((qh[l] & high_low) != 0) q += 16;
            const int64_t w_q16 = d1 * q - m1;
            acc += w_q16 * vector[produced * vector_stride];
        }
        for (int l = 0; l < 32 && produced < count; ++l, ++produced) {
            int q = ql[q_offset + static_cast<size_t>(l)] >> 4;
            if ((qh[l] & high_high) != 0) q += 16;
            const int64_t w_q16 = d2 * q - m2;
            acc += w_q16 * vector[produced * vector_stride];
        }

        q_offset += 32;
        high_low <<= 2;
        high_high <<= 2;
    }

    return acc;
}

void DecodeQ5KBlockQ16(const uint8_t* block, int32_t* out, size_t count) {
    count = std::min(count, QK_K);
    const int32_t d = HalfToQ16(ReadU16(block));
    const int32_t dmin = HalfToQ16(ReadU16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qh = block + 16;
    const uint8_t* ql = block + 48;

    size_t produced = 0;
    int scale_idx = 0;
    size_t q_offset = 0;
    uint8_t high_low = 1;
    uint8_t high_high = 2;
    for (int group64 = 0; group64 < 4 && produced < count; ++group64) {
        uint8_t sc = 0;
        uint8_t minv = 0;
        GetScaleMinK4(scale_idx++, scales, sc, minv);
        const int64_t d1 = static_cast<int64_t>(d) * sc;
        const int64_t m1 = static_cast<int64_t>(dmin) * minv;
        GetScaleMinK4(scale_idx++, scales, sc, minv);
        const int64_t d2 = static_cast<int64_t>(d) * sc;
        const int64_t m2 = static_cast<int64_t>(dmin) * minv;

        for (int l = 0; l < 32 && produced < count; ++l, ++produced) {
            int q = ql[q_offset + static_cast<size_t>(l)] & 0x0F;
            if ((qh[l] & high_low) != 0) q += 16;
            out[produced] = ClampI32(d1 * q - m1);
        }
        for (int l = 0; l < 32 && produced < count; ++l, ++produced) {
            int q = ql[q_offset + static_cast<size_t>(l)] >> 4;
            if ((qh[l] & high_high) != 0) q += 16;
            out[produced] = ClampI32(d2 * q - m2);
        }
        q_offset += 32;
        high_low <<= 2;
        high_high <<= 2;
    }
}

int64_t DotQ6KInt8Q16(
    const uint8_t* block,
    const int8_t* vector,
    size_t count,
    size_t vector_stride) {
    count = std::min(count, QK_K);

    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
    const int32_t d = HalfToQ16(ReadU16(block + 208));

    int64_t acc = 0;
    size_t produced = 0;
    size_t ql_offset = 0;
    size_t qh_offset = 0;
    int scale_offset = 0;
    for (int half_block = 0; half_block < 2 && produced < count; ++half_block) {
        int8_t qv[128]{};
        for (int l = 0; l < 32; ++l) {
            const uint8_t low0 = ql[ql_offset + static_cast<size_t>(l)];
            const uint8_t low1 = ql[ql_offset + 32u + static_cast<size_t>(l)];
            const uint8_t high = qh[qh_offset + static_cast<size_t>(l)];
            qv[l] = static_cast<int8_t>(((low0 & 0x0F) | (((high >> 0) & 0x03) << 4)) - 32);
            qv[l + 32] =
                static_cast<int8_t>(((low1 & 0x0F) | (((high >> 2) & 0x03) << 4)) - 32);
            qv[l + 64] =
                static_cast<int8_t>(((low0 >> 4) | (((high >> 4) & 0x03) << 4)) - 32);
            qv[l + 96] =
                static_cast<int8_t>(((low1 >> 4) | (((high >> 6) & 0x03) << 4)) - 32);
        }

        for (int l = 0; l < 128 && produced < count; ++l, ++produced) {
            const int scale_idx = scale_offset + (l / 16);
            const int64_t w_q16 = static_cast<int64_t>(d) * scales[scale_idx] * qv[l];
            acc += w_q16 * vector[produced * vector_stride];
        }

        ql_offset += 64;
        qh_offset += 32;
        scale_offset += 8;
    }

    return acc;
}

void DecodeQ6KBlockQ16(const uint8_t* block, int32_t* out, size_t count) {
    count = std::min(count, QK_K);
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
    const int32_t d = HalfToQ16(ReadU16(block + 208));

    size_t produced = 0;
    size_t ql_offset = 0;
    size_t qh_offset = 0;
    int scale_offset = 0;
    for (int half_block = 0; half_block < 2 && produced < count; ++half_block) {
        int8_t qv[128]{};
        for (int l = 0; l < 32; ++l) {
            const uint8_t low0 = ql[ql_offset + static_cast<size_t>(l)];
            const uint8_t low1 = ql[ql_offset + 32u + static_cast<size_t>(l)];
            const uint8_t high = qh[qh_offset + static_cast<size_t>(l)];
            qv[l] = static_cast<int8_t>(((low0 & 0x0F) | (((high >> 0) & 0x03) << 4)) - 32);
            qv[l + 32] =
                static_cast<int8_t>(((low1 & 0x0F) | (((high >> 2) & 0x03) << 4)) - 32);
            qv[l + 64] =
                static_cast<int8_t>(((low0 >> 4) | (((high >> 4) & 0x03) << 4)) - 32);
            qv[l + 96] =
                static_cast<int8_t>(((low1 >> 4) | (((high >> 6) & 0x03) << 4)) - 32);
        }
        for (int l = 0; l < 128 && produced < count; ++l, ++produced) {
            const int scale_idx = scale_offset + (l / 16);
            out[produced] = ClampI32(static_cast<int64_t>(d) * scales[scale_idx] * qv[l]);
        }
        ql_offset += 64;
        qh_offset += 32;
        scale_offset += 8;
    }
}

} // namespace kquant
} // namespace gguf
} // namespace dca
