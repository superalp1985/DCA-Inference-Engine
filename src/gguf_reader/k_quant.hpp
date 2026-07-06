#pragma once

#include <cstddef>
#include <cstdint>

namespace dca {
namespace gguf {
namespace kquant {

constexpr size_t QK_K = 256;
constexpr size_t Q4_K_BLOCK_SIZE = 144;
constexpr size_t Q5_K_BLOCK_SIZE = 176;
constexpr size_t Q6_K_BLOCK_SIZE = 210;

int32_t HalfToQ16(uint16_t half);
int32_t Float32BitsToQ16(uint32_t bits);

int64_t DotQ4KInt8Q16(
    const uint8_t* block,
    const int8_t* vector,
    size_t count = QK_K,
    size_t vector_stride = 1);

int64_t DotQ5KInt8Q16(
    const uint8_t* block,
    const int8_t* vector,
    size_t count = QK_K,
    size_t vector_stride = 1);

int64_t DotQ6KInt8Q16(
    const uint8_t* block,
    const int8_t* vector,
    size_t count = QK_K,
    size_t vector_stride = 1);

void DecodeQ4KBlockQ16(const uint8_t* block, int32_t* out, size_t count = QK_K);
void DecodeQ5KBlockQ16(const uint8_t* block, int32_t* out, size_t count = QK_K);
void DecodeQ6KBlockQ16(const uint8_t* block, int32_t* out, size_t count = QK_K);

} // namespace kquant
} // namespace gguf
} // namespace dca
