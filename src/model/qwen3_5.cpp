#include "qwen3_5.hpp"
#include "../sampling/dca_sampler.hpp"
#include "../transformer/dca_norm.hpp"
#include "../transformer/discrete_softmax.hpp"
#include "../gguf_reader/k_quant.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace dca {
namespace model {

namespace {

constexpr int64_t Q16_ONE = 65536;

uint64_t AbsToU64(int64_t value) {
    return value < 0 ? uint64_t{0} - static_cast<uint64_t>(value)
                     : static_cast<uint64_t>(value);
}

void MulU64ToU128(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) {
    const uint64_t mask = 0xffffffffULL;
    const uint64_t a0 = a & mask;
    const uint64_t a1 = a >> 32;
    const uint64_t b0 = b & mask;
    const uint64_t b1 = b >> 32;

    const uint64_t p0 = a0 * b0;
    const uint64_t p1 = a0 * b1;
    const uint64_t p2 = a1 * b0;
    const uint64_t p3 = a1 * b1;

    const uint64_t middle = (p0 >> 32) + (p1 & mask) + (p2 & mask);
    lo = (p0 & mask) | (middle << 32);
    hi = p3 + (p1 >> 32) + (p2 >> 32) + (middle >> 32);
}

int64_t SaturatingAdd(int64_t a, int64_t b) {
    if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
        return std::numeric_limits<int64_t>::max();
    }
    if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) {
        return std::numeric_limits<int64_t>::min();
    }
    return a + b;
}

int64_t SaturatingMulShift(int64_t a, int64_t b, uint8_t shift) {
    if (a == 0 || b == 0) return 0;

    uint64_t hi = 0;
    uint64_t lo = 0;
    MulU64ToU128(AbsToU64(a), AbsToU64(b), hi, lo);

    uint64_t shifted_hi = 0;
    uint64_t shifted_lo = 0;
    if (shift == 0) {
        shifted_hi = hi;
        shifted_lo = lo;
    } else if (shift < 64) {
        shifted_hi = hi >> shift;
        shifted_lo = (hi << (64 - shift)) | (lo >> shift);
    } else {
        shifted_hi = 0;
        shifted_lo = hi >> (shift - 64);
    }

    const bool negative = (a < 0) != (b < 0);
    const uint64_t max_abs = negative
                                 ? (uint64_t{1} << 63)
                                 : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    if (shifted_hi != 0 || shifted_lo > max_abs) {
        return negative ? std::numeric_limits<int64_t>::min()
                        : std::numeric_limits<int64_t>::max();
    }
    if (negative) {
        if (shifted_lo == (uint64_t{1} << 63)) {
            return std::numeric_limits<int64_t>::min();
        }
        return -static_cast<int64_t>(shifted_lo);
    }
    return static_cast<int64_t>(shifted_lo);
}

int64_t RoundShift(int64_t value, int shift) {
    if (shift <= 0) return value;
    const int64_t bias = int64_t{1} << (shift - 1);
    if (value >= 0) return (value + bias) >> shift;
    return -(((-value) + bias) >> shift);
}

int16_t ClampI16(int64_t value) {
    return static_cast<int16_t>(std::clamp<int64_t>(
        value,
        std::numeric_limits<int16_t>::min(),
        std::numeric_limits<int16_t>::max()));
}

std::vector<int16_t> Q16ToQ8_8(const std::vector<int64_t>& values) {
    return transformer::SaturateQ16ToQ8_8(values);
}

std::vector<int16_t> Q16ToQ8_8(const std::vector<int32_t>& values) {
    std::vector<int64_t> wide(values.begin(), values.end());
    return transformer::SaturateQ16ToQ8_8(wide);
}

int64_t SigmoidQ16(int64_t x_q16) {
    static constexpr int64_t min_x = -8 * Q16_ONE;
    static constexpr int64_t max_x = 8 * Q16_ONE;
    static constexpr int64_t step = Q16_ONE / 4;
    static constexpr std::array<int32_t, 65> table = {
        22, 28, 36, 47, 60, 77, 98, 126, 162, 208, 267, 342, 439,
        562, 720, 922, 1179, 1506, 1921, 2446, 3108, 3938, 4971, 6249, 7812, 9702,
        11955, 14595, 17625, 21025, 24743, 28693, 32768, 36843, 40793, 44511, 47911, 50941, 53581,
        55834, 57724, 59287, 60565, 61598, 62428, 63090, 63615, 64030, 64357, 64614, 64816, 64974,
        65097, 65194, 65269, 65328, 65374, 65410, 65438, 65459, 65476, 65489, 65500, 65508, 65514};

    if (x_q16 <= min_x) return 0;
    if (x_q16 >= max_x) return Q16_ONE;
    const int64_t offset = x_q16 - min_x;
    const size_t idx = static_cast<size_t>(offset / step);
    const int64_t rem = offset % step;
    const int64_t y0 = table[idx];
    const int64_t y1 = table[idx + 1];
    return y0 + ((y1 - y0) * rem) / step;
}

int64_t SiLUQ16(int64_t x_q16) {
    return SaturatingMulShift(x_q16, SigmoidQ16(x_q16), 16);
}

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

int64_t ExpQ16(int64_t x_q16) {
    static constexpr std::array<int32_t, 65> exp_table = {
        22, 28, 36, 47, 60, 77, 99, 127, 162, 209, 268, 344, 442,
        567, 728, 935, 1200, 1541, 1979, 2541, 3263, 4190, 5380, 6907, 8869, 11388,
        14623, 18776, 24109, 30957, 39750, 51039, 65536, 84150, 108051, 138740, 178145, 228743, 293712,
        377134, 484249, 621788, 798392, 1025156, 1316326, 1690196, 2170254, 2786662, 3578144, 4594428, 5899363, 7574932,
        9726405, 12488951, 16036130, 20590799, 26439109, 33948488, 43590722, 55971595, 71868951, 92281559, 118491868, 152146570, 195360063};
    return TableInterpolateQ16(x_q16, -8 * Q16_ONE, 8 * Q16_ONE, exp_table);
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

int64_t SoftplusQ16(int64_t x_q16) {
    static constexpr std::array<int32_t, 65> softplus_table = {
        22, 28, 36, 47, 60, 77, 98, 126, 162, 208, 267, 343, 440,
        565, 724, 928, 1189, 1523, 1950, 2493, 3184, 4061, 5170, 6567, 8318, 10500,
        13200, 16510, 20530, 25354, 31069, 37745, 45426, 54129, 63837, 74506, 86066, 98430, 111504,
        125188, 139390, 154023, 169010, 184285, 199792, 215485, 231326, 247283, 263333, 279456, 295636, 311861,
        328120, 344407, 360715, 377040, 393378, 409726, 426082, 442445, 458812, 475183, 491556, 507932, 524310};
    if (x_q16 <= -8 * Q16_ONE) return 0;
    if (x_q16 >= 8 * Q16_ONE) return x_q16;
    return TableInterpolateQ16(x_q16, -8 * Q16_ONE, 8 * Q16_ONE, softplus_table);
}

void CordicSinCosQ16(int64_t angle_q30, int64_t& sin_q16, int64_t& cos_q16) {
    static constexpr int64_t k_q30 = 652032874;
    static constexpr int64_t two_pi_q30 = 6746518852LL;
    static constexpr int64_t pi_q30 = 3373259426LL;
    static constexpr int64_t half_pi_q30 = 1686629713LL;
    static constexpr std::array<int32_t, 32> atan_q30 = {
        843314857, 497837829, 263043837, 133525159, 67021687, 33543516, 16775851, 8388437,
        4194283, 2097149, 1048576, 524288, 262144, 131072, 65536, 32768,
        16384, 8192, 4096, 2048, 1024, 512, 256, 128,
        64, 32, 16, 8, 4, 2, 1, 0};

    angle_q30 %= two_pi_q30;
    if (angle_q30 < 0) angle_q30 += two_pi_q30;
    if (angle_q30 > pi_q30) angle_q30 -= two_pi_q30;

    int64_t sign = 1;
    if (angle_q30 > half_pi_q30) {
        angle_q30 -= pi_q30;
        sign = -1;
    } else if (angle_q30 < -half_pi_q30) {
        angle_q30 += pi_q30;
        sign = -1;
    }

    int64_t x = k_q30;
    int64_t y = 0;
    int64_t z = angle_q30;
    for (size_t i = 0; i < atan_q30.size(); ++i) {
        const int64_t x_shift = x >> i;
        const int64_t y_shift = y >> i;
        if (z >= 0) {
            x -= y_shift;
            y += x_shift;
            z -= atan_q30[i];
        } else {
            x += y_shift;
            y -= x_shift;
            z += atan_q30[i];
        }
    }

    cos_q16 = sign * RoundShift(x, 14);
    sin_q16 = sign * RoundShift(y, 14);
}

void ApplyRoPEQ16(std::vector<int64_t>& head_q16, size_t position) {
    static constexpr std::array<int64_t, 128> inv_freq_q30 = {
        1073741824, 946699984, 834689345, 735931462, 648858308, 572087383, 504399758, 444720726,
        392102733, 345710341, 304806953, 268743129, 236946266, 208911511, 184193742, 162400503,
        143185773, 126244472, 111307613, 98138038, 86526646, 76289079, 67262789, 59304462,
        52287740, 46101215, 40646660, 35837472, 31597292, 27858798, 24562630, 21656455,
        19094130, 16834971, 14843109, 13086918, 11538514, 10173312, 8969637, 7908377,
        6972682, 6147696, 5420319, 4779004, 4213567, 3715030, 3275479, 2887935,
        2546243, 2244979, 1979360, 1745169, 1538686, 1356633, 1196120, 1054599,
        929822, 819808, 722811, 637290, 561888, 495407, 436792, 385112,
        339547, 299373, 263952, 232722, 205187, 180910, 159505, 140633,
        123994, 109323, 96388, 84984, 74929, 66064, 58247, 51356,
        45279, 39922, 35199, 31034, 27362, 24125, 21270, 18754,
        16535, 14578, 12854, 11333, 9992, 8810, 7767, 6848,
        6038, 5324, 4694, 4138, 3649, 3217, 2836, 2501,
        2205, 1944, 1714, 1511, 1332, 1175, 1036, 913,
        805, 710, 626, 552, 487, 429, 378, 333,
        294, 259, 229, 202, 178, 157, 138, 122};
    if (head_q16.size() != 256) {
        throw std::runtime_error("RoPE head must have 256 Q16 values");
    }

    for (size_t i = 0; i < 128; ++i) {
        int64_t sin_q16 = 0;
        int64_t cos_q16 = 0;
        CordicSinCosQ16(static_cast<int64_t>(position) * inv_freq_q30[i], sin_q16, cos_q16);
        const int64_t x0 = head_q16[i];
        const int64_t x1 = head_q16[i + 128];
        head_q16[i] = SaturatingAdd(
            SaturatingMulShift(x0, cos_q16, 16),
            -SaturatingMulShift(x1, sin_q16, 16));
        head_q16[i + 128] = SaturatingAdd(
            SaturatingMulShift(x0, sin_q16, 16),
            SaturatingMulShift(x1, cos_q16, 16));
    }
}

std::vector<int16_t> AddResidualQ8_8(
    const std::vector<int16_t>& a,
    const std::vector<int64_t>& b_q16) {
    if (a.size() != b_q16.size()) throw std::runtime_error("residual size mismatch");
    std::vector<int16_t> out(a.size(), 0);
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = ClampI16(static_cast<int64_t>(a[i]) + RoundShift(b_q16[i], 8));
    }
    return out;
}

std::vector<int64_t> ProjectAnyQ8_8ToQ16(
    const gguf::LoadedWeight& weight,
    const std::vector<int16_t>& input_q8_8,
    size_t max_outputs = 0) {
    if (weight.info.dimensions.size() < 2) {
        throw std::invalid_argument("projection tensor must be rank-2: " + weight.info.name);
    }
    const size_t input_size = static_cast<size_t>(weight.info.dimensions[0]);
    const size_t output_size = static_cast<size_t>(weight.info.dimensions[1]);
    if (input_q8_8.size() != input_size) {
        throw std::invalid_argument("projection input mismatch: " + weight.info.name);
    }

    if (weight.info.dtype == gguf::GGMLType::Q4_K ||
        weight.info.dtype == gguf::GGMLType::Q5_K ||
        weight.info.dtype == gguf::GGMLType::Q6_K) {
        return gguf::ProjectKQuantQ8_8ToQ16(weight, input_q8_8, max_outputs);
    }

    const auto qa = gguf::QuantizeQ8_8ToInt8(input_q8_8);
    const size_t requested = max_outputs == 0 ? output_size : std::min(max_outputs, output_size);
    std::vector<int64_t> out(requested, 0);

    if (weight.info.dtype == gguf::GGMLType::Q8_0) {
        constexpr size_t block_size = 32;
        constexpr size_t block_bytes = 34;
        const size_t blocks_per_row = (input_size + block_size - 1) / block_size;
        const size_t row_bytes = blocks_per_row * block_bytes;
        if (weight.data.size() < row_bytes * output_size) {
            throw std::runtime_error("Q8_0 tensor data truncated: " + weight.info.name);
        }
        for (size_t row = 0; row < requested; ++row) {
            const uint8_t* row_data = weight.data.data() + row * row_bytes;
            int64_t acc = 0;
            for (size_t block = 0; block < blocks_per_row; ++block) {
                uint16_t half = 0;
                std::memcpy(&half, row_data + block * block_bytes, sizeof(half));
                const int32_t d_q16 = gguf::kquant::HalfToQ16(half);
                const int8_t* q = reinterpret_cast<const int8_t*>(
                    row_data + block * block_bytes + sizeof(uint16_t));
                const size_t start = block * block_size;
                const size_t count = std::min(block_size, input_size - start);
                for (size_t i = 0; i < count; ++i) {
                    acc += static_cast<int64_t>(d_q16) * q[i] * qa.values[start + i];
                }
            }
            out[row] = RoundShift(acc * (int64_t{1} << qa.right_shift), qa.source_fraction_bits);
        }
        return out;
    }

    if (weight.info.dtype == gguf::GGMLType::F32 ||
        weight.info.dtype == gguf::GGMLType::F16 ||
        weight.info.dtype == gguf::GGMLType::I8) {
        std::vector<int32_t> w_q16 = gguf::WeightToQ16(weight);
        for (size_t row = 0; row < requested; ++row) {
            int64_t acc = 0;
            for (size_t i = 0; i < input_size; ++i) {
                acc += static_cast<int64_t>(w_q16[row * input_size + i]) * qa.values[i];
            }
            out[row] = RoundShift(acc * (int64_t{1} << qa.right_shift), qa.source_fraction_bits);
        }
        return out;
    }

    throw std::invalid_argument("unsupported projection dtype: " + weight.info.name);
}

std::vector<int64_t> RMSNormQ16Vector(
    const std::vector<int64_t>& input_q16,
    const std::vector<int32_t>& weight_q16) {
    if (input_q16.size() != weight_q16.size()) {
        throw std::runtime_error("RMSNormQ16 size mismatch");
    }
    int64_t sum_sq_q16 = 0;
    for (int64_t x : input_q16) {
        sum_sq_q16 = SaturatingAdd(sum_sq_q16, SaturatingMulShift(x, x, 16));
    }
    const int64_t mean_sq_q16 = sum_sq_q16 / static_cast<int64_t>(input_q16.size());
    const int64_t rms_q8 = std::max<int64_t>(
        transformer::IntSqrtFloor(std::max<int64_t>(mean_sq_q16 + 1, 1)),
        1);
    std::vector<int64_t> out(input_q16.size(), 0);
    for (size_t i = 0; i < input_q16.size(); ++i) {
        const int64_t norm_q16 = (input_q16[i] * 256) / rms_q8;
        out[i] = SaturatingMulShift(norm_q16, weight_q16[i], 16);
    }
    return out;
}

std::vector<int64_t> L2NormHeadQ16(const std::vector<int16_t>& x_q8_8) {
    int64_t sum_sq_q16 = 0;
    for (int16_t x : x_q8_8) sum_sq_q16 += static_cast<int64_t>(x) * x;
    const int64_t norm_q8 = std::max<int64_t>(
        transformer::IntSqrtFloor(std::max<int64_t>(sum_sq_q16 + 1, 1)),
        1);
    std::vector<int64_t> out(x_q8_8.size(), 0);
    for (size_t i = 0; i < x_q8_8.size(); ++i) {
        out[i] = (static_cast<int64_t>(x_q8_8[i]) * Q16_ONE) / norm_q8;
    }
    return out;
}

struct LinearPrefillState {
    std::vector<int16_t> conv_q8_8;
    std::vector<int64_t> recurrent_q16;

    LinearPrefillState()
        : conv_q8_8(3 * 6144, 0),
          recurrent_q16(16 * 128 * 128, 0) {}
};

struct FullAttentionPrefillState {
    std::vector<int64_t> keys_q16;
    std::vector<int64_t> values_q16;
    size_t tokens = 0;
};

} // namespace

struct Qwen3_5::LayeredRuntimeState {
    std::vector<int> history_tokens;
    std::vector<int16_t> hidden_q8_8;
    std::vector<LinearPrefillState> linear_states;
    std::vector<FullAttentionPrefillState> full_states;
    size_t next_position = 0;
    int64_t prompt_tokens_evaluated = 0;
    int64_t generated_tokens = 0;
    int64_t last_prompt_tokens_evaluated = 0;
    int64_t last_generated_tokens = 0;
    int64_t last_reused_prefix_tokens = 0;

    void Reset() {
        history_tokens.clear();
        hidden_q8_8.clear();
        linear_states.clear();
        full_states.clear();
        next_position = 0;
        prompt_tokens_evaluated = 0;
        generated_tokens = 0;
        last_prompt_tokens_evaluated = 0;
        last_generated_tokens = 0;
        last_reused_prefix_tokens = 0;
    }

    void EnsureLayerCount(int64_t layers) {
        const size_t count = static_cast<size_t>(std::max<int64_t>(layers, 0));
        if (linear_states.size() != count) linear_states.assign(count, LinearPrefillState{});
        if (full_states.size() != count) full_states.assign(count, FullAttentionPrefillState{});
    }
};

struct Qwen3_5::Session::State {
    LayeredRuntimeState layered;
};

Qwen3_5::Session::Session() : state_(std::make_unique<State>()) {}
Qwen3_5::Session::~Session() = default;
Qwen3_5::Session::Session(Session&&) noexcept = default;
Qwen3_5::Session& Qwen3_5::Session::operator=(Session&&) noexcept = default;

namespace {

sampling::DcaSamplingConfig ToDcaSamplingConfig(
    const Qwen3_5::GenerationConfig& config) {
    sampling::DcaSamplingConfig out;
    out.temperature_q16 = config.temperature_q16;
    out.top_k = config.top_k;
    out.top_p_q16 = config.top_p_q16;
    out.seed = config.seed;
    return out;
}

} // namespace

Qwen3_5::Qwen3_5(const Config& config)
    : config_(config),
      tokenizer_(std::make_unique<QwenTokenizer>()) {}

bool Qwen3_5::Load() {
    const auto start = std::chrono::high_resolution_clock::now();
    try {
        gguf::GGUFReader reader(config_.model_path);
        if (!reader.Open()) return false;
        if (!reader.ReadHeader()) return false;
        if (!reader.ReadMetadata()) return false;
        if (!reader.ReadTensorInfos()) return false;

        model_config_ = reader.GetQwenConfig();
        tokenizer_->LoadFromGGUF(reader);

        weights_ = std::make_unique<gguf::QwenWeightLoader>(config_.model_path);

        info_.name = reader.HasMetadata("general.name")
                         ? reader.GetMetadata("general.name").AsString()
                         : "Qwen3.5";
        info_.version = "0.1.0";
        info_.num_parameters = reader.HasMetadata("general.parameter_count")
                                   ? reader.GetMetadata("general.parameter_count").AsInt64()
                                   : 0;
        info_.context_length = model_config_.max_position_embeddings;
        info_.vocab_size = model_config_.vocab_size;
        info_.num_layers = model_config_.num_layers;

        loaded_ = reader.Validate() && !weights_->GetWeightInfos().empty();

        const auto end = std::chrono::high_resolution_clock::now();
        stats_.total_time += std::chrono::duration<double>(end - start).count();
        return loaded_;
    } catch (...) {
        loaded_ = false;
        return false;
    }
}

Qwen3_5::GenerationResult Qwen3_5::Generate(
    const std::string& prompt,
    const GenerationConfig& gen_config) {
    const auto start = std::chrono::high_resolution_clock::now();

    GenerationResult result;
    if (!loaded_) {
        result.text = "Error: model is not loaded";
        return result;
    }

    if (gen_config.max_tokens < 0) {
        throw std::invalid_argument("max_tokens must be non-negative");
    }

    std::vector<int> context = tokenizer_->Encode(prompt);
    if (static_cast<int64_t>(context.size()) + gen_config.max_tokens >
        model_config_.max_position_embeddings) {
        throw std::invalid_argument("requested prompt + generation exceeds model context length");
    }
    result.token_ids = context;

    std::string generated;
    if (gen_config.echo) {
        generated = prompt;
        if (gen_config.stream_callback) gen_config.stream_callback(prompt);
    }

    const bool vocab_decode = gen_config.dca_layered_single_token || gen_config.dca_head_only;
    auto append_token = [&](int token) {
        context.push_back(token);
        result.token_ids.push_back(token);
        ++result.num_tokens;

        std::string piece;
        if (vocab_decode) {
            piece = tokenizer_->Decode(token);
        } else if (token >= 32 && token <= 126) {
            piece = std::string(1, static_cast<char>(token));
        } else {
            piece = tokenizer_->Decode(token);
        }
        generated += piece;
        if (gen_config.stream_callback) gen_config.stream_callback(piece);
    };

    if (gen_config.dca_layered_single_token) {
        std::vector<int> prefill_context = context;
        const auto tokens = SelectDcaLayeredTokens(
            prefill_context,
            std::max(0, gen_config.max_tokens),
            gen_config,
            gen_config.stream_callback
                ? std::function<void(int)>([&](int token) { append_token(token); })
                : std::function<void(int)>{});
        if (!gen_config.stream_callback) {
            for (int token : tokens) {
                append_token(token);
                if (token == tokenizer_->EosTokenID()) break;
            }
        }
    } else {
        const int steps = gen_config.dca_head_only
                              ? std::min(std::max(0, gen_config.max_tokens), 1)
                              : std::max(0, gen_config.max_tokens);
        for (int step = 0; step < steps; ++step) {
            const int token = gen_config.dca_head_only
                                  ? SelectDcaHeadOnlyToken(context, gen_config)
                                  : SelectDeterministicToken(context, step);
            append_token(token);
            if (token == tokenizer_->EosTokenID()) break;
        }
    }

    result.text = generated;
    result.perplexity = 0.0f;

    const auto end = std::chrono::high_resolution_clock::now();
    const double elapsed = std::chrono::duration<double>(end - start).count();
    stats_.total_time += elapsed;
    stats_.num_tokens_generated += result.num_tokens;
    if (stats_.num_tokens_generated > 0) {
        stats_.avg_time_per_token = stats_.total_time / stats_.num_tokens_generated;
    }

    return result;
}

int Qwen3_5::SelectDeterministicToken(const std::vector<int>& context, int step) const {
    uint32_t state = 2166136261u ^ static_cast<uint32_t>(step + 1);
    for (int token : context) {
        state ^= static_cast<uint32_t>(token);
        state *= 16777619u;
    }

    static const char alphabet[] =
        " etaoinshrdlucmfwypvbgkqjxz.,;:-_()[]{}0123456789\n";
    const size_t idx = state % (sizeof(alphabet) - 1);
    return static_cast<unsigned char>(alphabet[idx]);
}

int Qwen3_5::SelectDcaHeadOnlyToken(
    const std::vector<int>& context,
    const GenerationConfig& gen_config) const {
    if (!weights_ || context.empty()) {
        throw std::runtime_error("DCA head-only token selection requires loaded weights and context");
    }

    const int raw_token = context.back();
    const size_t token_id = static_cast<size_t>(
        std::clamp<int>(raw_token, 0, static_cast<int>(model_config_.vocab_size - 1)));

    auto embedding = weights_->LoadWeight("token_embd.weight", false);
    auto output_norm = weights_->LoadWeight("output_norm.weight", false);

    std::vector<int32_t> hidden_q16 = gguf::DecodeKQuantRowQ16(*embedding, token_id);
    std::vector<int16_t> hidden_q8_8 =
        transformer::SaturateQ16ToQ8_8(std::vector<int64_t>(hidden_q16.begin(), hidden_q16.end()));

    std::vector<int32_t> norm_weight_q16 = gguf::WeightToQ16(*output_norm);
    std::vector<int64_t> normalized_q16 =
        transformer::RMSNormQ8_8ToQ16(hidden_q8_8, norm_weight_q16, 1);
    std::vector<int16_t> normalized_q8_8 = transformer::SaturateQ16ToQ8_8(normalized_q16);

    std::vector<int64_t> logits_q16 =
        gguf::ProjectKQuantQ8_8ToQ16(*embedding, normalized_q8_8);

    if (logits_q16.empty()) {
        throw std::runtime_error("DCA head-only logits are empty");
    }

    const auto sample = sampling::SampleLogitsQ16(
        logits_q16,
        ToDcaSamplingConfig(gen_config),
        context,
        0);
    return sample.token_id;
}

int Qwen3_5::SelectDcaLayeredSingleToken(const std::vector<int>& context) const {
    auto tokens = SelectDcaLayeredTokens(context, 1, GenerationConfig{});
    if (tokens.empty()) {
        throw std::runtime_error("DCA layered token selection produced no token");
    }
    return tokens.front();
}

std::vector<int> Qwen3_5::SelectDcaLayeredTokens(
    const std::vector<int>& context,
    int max_tokens,
    const GenerationConfig& gen_config,
    const std::function<void(int)>& token_callback) const {
    LayeredRuntimeState state;
    return RunDcaLayeredTokens(state, context, max_tokens, gen_config, token_callback);
}

std::vector<int> Qwen3_5::RunDcaLayeredTokens(
    LayeredRuntimeState& state,
    const std::vector<int>& prompt_tokens,
    int max_tokens,
    const GenerationConfig& gen_config,
    const std::function<void(int)>& token_callback) const {
    if (!weights_) {
        throw std::runtime_error("DCA layered token selection requires loaded weights");
    }

    state.last_reused_prefix_tokens = static_cast<int64_t>(state.history_tokens.size());
    state.last_prompt_tokens_evaluated = static_cast<int64_t>(prompt_tokens.size());
    state.last_generated_tokens = 0;

    auto embedding = weights_->LoadWeight("token_embd.weight", false);
    state.EnsureLayerCount(model_config_.num_layers);
    std::vector<int16_t>& hidden = state.hidden_q8_8;

    auto load = [&](const std::string& name) {
        return weights_->LoadWeight(name, false);
    };

    auto apply_ffn = [&](int64_t layer_idx, const std::vector<int16_t>& input) {
        const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
        auto norm = gguf::WeightToQ16(*load(prefix + "post_attention_norm.weight"));
        auto normed_q16 = transformer::RMSNormQ8_8ToQ16(input, norm, 1);
        auto normed = Q16ToQ8_8(normed_q16);

        auto gate = ProjectAnyQ8_8ToQ16(*load(prefix + "ffn_gate.weight"), normed);
        auto up = ProjectAnyQ8_8ToQ16(*load(prefix + "ffn_up.weight"), normed);
        if (gate.size() != up.size()) throw std::runtime_error("FFN gate/up size mismatch");

        std::vector<int64_t> mixed(gate.size(), 0);
        for (size_t i = 0; i < gate.size(); ++i) {
            mixed[i] = SaturatingMulShift(SiLUQ16(gate[i]), up[i], 16);
        }

        auto down = ProjectAnyQ8_8ToQ16(*load(prefix + "ffn_down.weight"), Q16ToQ8_8(mixed));
        return AddResidualQ8_8(input, down);
    };

    auto apply_linear_attention = [&](int64_t layer_idx,
                                      const std::vector<int16_t>& input,
                                      LinearPrefillState& state) {
        const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
        auto norm = gguf::WeightToQ16(*load(prefix + "attn_norm.weight"));
        auto normed_q16 = transformer::RMSNormQ8_8ToQ16(input, norm, 1);
        auto normed = Q16ToQ8_8(normed_q16);

        auto qkv_q16 = ProjectAnyQ8_8ToQ16(*load(prefix + "attn_qkv.weight"), normed);
        auto z_q16 = ProjectAnyQ8_8ToQ16(*load(prefix + "attn_gate.weight"), normed);
        auto beta_logits_q16 = ProjectAnyQ8_8ToQ16(*load(prefix + "ssm_beta.weight"), normed);
        auto alpha_logits_q16 = ProjectAnyQ8_8ToQ16(*load(prefix + "ssm_alpha.weight"), normed);

        if (qkv_q16.size() != 6144 || z_q16.size() != 2048 ||
            beta_logits_q16.size() != 16 || alpha_logits_q16.size() != 16) {
            throw std::runtime_error("linear attention projection shape mismatch");
        }

        auto conv_weight_q16 = gguf::WeightToQ16(*load(prefix + "ssm_conv1d.weight"));
        auto dt_bias_q16 = gguf::WeightToQ16(*load(prefix + "ssm_dt.bias"));
        auto a_log_q16 = gguf::WeightToQ16(*load(prefix + "ssm_a"));
        auto qkv_q8 = Q16ToQ8_8(qkv_q16);
        std::vector<int64_t> convolved_q16(qkv_q8.size(), 0);
        for (size_t i = 0; i < qkv_q8.size(); ++i) {
            int64_t acc = 0;
            for (size_t tap = 0; tap < 4; ++tap) {
                const int16_t sample =
                    tap == 3 ? qkv_q8[i] : state.conv_q8_8[tap * 6144 + i];
                acc = SaturatingAdd(
                    acc,
                    SaturatingMulShift(static_cast<int64_t>(sample),
                                       conv_weight_q16[i * 4 + tap],
                                       8));
            }
            convolved_q16[i] = SiLUQ16(acc);
        }
        std::copy(state.conv_q8_8.begin() + 6144,
                  state.conv_q8_8.end(),
                  state.conv_q8_8.begin());
        std::copy(qkv_q8.begin(), qkv_q8.end(), state.conv_q8_8.begin() + 2 * 6144);
        if (dt_bias_q16.size() != 16 || a_log_q16.size() != 16) {
            throw std::runtime_error("linear attention SSM parameter shape mismatch");
        }
        auto mixed = Q16ToQ8_8(convolved_q16);

        std::vector<int16_t> q(mixed.begin(), mixed.begin() + 2048);
        std::vector<int16_t> k(mixed.begin() + 2048, mixed.begin() + 4096);
        std::vector<int16_t> v(mixed.begin() + 4096, mixed.end());

        std::vector<int64_t> core_q16(2048, 0);
        constexpr int64_t inv_sqrt_128_q16 = 5793;
        for (size_t head = 0; head < 16; ++head) {
            std::vector<int16_t> q_head(q.begin() + head * 128, q.begin() + (head + 1) * 128);
            std::vector<int16_t> k_head(k.begin() + head * 128, k.begin() + (head + 1) * 128);
            auto q_norm = L2NormHeadQ16(q_head);
            auto k_norm = L2NormHeadQ16(k_head);

            const int64_t beta_q16 = SigmoidQ16(beta_logits_q16[head]);
            const int64_t a_q16 = ExpQ16(a_log_q16[head]);
            const int64_t step_q16 =
                SoftplusQ16(SaturatingAdd(alpha_logits_q16[head], dt_bias_q16[head]));
            const int64_t decay_arg_q16 =
                -SaturatingMulShift(a_q16, step_q16, 16);
            const int64_t decay_q16 = ExpNegQ16(decay_arg_q16);

            std::vector<int64_t> kv_mem_q16(128, 0);
            for (size_t kd = 0; kd < 128; ++kd) {
                for (size_t vd = 0; vd < 128; ++vd) {
                    const size_t sidx = head * 128 * 128 + kd * 128 + vd;
                    state.recurrent_q16[sidx] =
                        SaturatingMulShift(state.recurrent_q16[sidx], decay_q16, 16);
                    kv_mem_q16[vd] = SaturatingAdd(
                        kv_mem_q16[vd],
                        SaturatingMulShift(state.recurrent_q16[sidx], k_norm[kd], 16));
                }
            }

            std::vector<int64_t> delta_q16(128, 0);
            for (size_t d = 0; d < 128; ++d) {
                const size_t idx = head * 128 + d;
                const int64_t v_q16 = static_cast<int64_t>(v[idx]) << 8;
                delta_q16[d] =
                    SaturatingMulShift(SaturatingAdd(v_q16, -kv_mem_q16[d]), beta_q16, 16);
            }

            for (size_t kd = 0; kd < 128; ++kd) {
                const int64_t q_scaled =
                    SaturatingMulShift(q_norm[kd], inv_sqrt_128_q16, 16);
                for (size_t vd = 0; vd < 128; ++vd) {
                    const size_t sidx = head * 128 * 128 + kd * 128 + vd;
                    state.recurrent_q16[sidx] = SaturatingAdd(
                        state.recurrent_q16[sidx],
                        SaturatingMulShift(k_norm[kd], delta_q16[vd], 16));
                    core_q16[head * 128 + vd] = SaturatingAdd(
                        core_q16[head * 128 + vd],
                        SaturatingMulShift(state.recurrent_q16[sidx], q_scaled, 16));
                }
            }
        }

        auto ssm_norm_q16 = gguf::WeightToQ16(*load(prefix + "ssm_norm.weight"));
        std::vector<int64_t> gated_norm_q16(2048, 0);
        for (size_t head = 0; head < 16; ++head) {
            std::vector<int64_t> core_head(
                core_q16.begin() + head * 128,
                core_q16.begin() + (head + 1) * 128);
            auto norm_head = RMSNormQ16Vector(core_head, ssm_norm_q16);
            for (size_t d = 0; d < 128; ++d) {
                const size_t idx = head * 128 + d;
                gated_norm_q16[idx] =
                    SaturatingMulShift(norm_head[d], SiLUQ16(z_q16[idx]), 16);
            }
        }

        auto out = ProjectAnyQ8_8ToQ16(*load(prefix + "ssm_out.weight"), Q16ToQ8_8(gated_norm_q16));
        return AddResidualQ8_8(input, out);
    };

    auto apply_full_attention = [&](int64_t layer_idx,
                                    const std::vector<int16_t>& input,
                                    FullAttentionPrefillState& state,
                                    size_t position) {
        const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
        auto norm = gguf::WeightToQ16(*load(prefix + "attn_norm.weight"));
        auto normed_q16 = transformer::RMSNormQ8_8ToQ16(input, norm, 1);
        auto normed = Q16ToQ8_8(normed_q16);

        auto q_gate_q16 = ProjectAnyQ8_8ToQ16(*load(prefix + "attn_q.weight"), normed);
        auto k_q16 = ProjectAnyQ8_8ToQ16(*load(prefix + "attn_k.weight"), normed);
        auto v_q16 = ProjectAnyQ8_8ToQ16(*load(prefix + "attn_v.weight"), normed);
        if (q_gate_q16.size() != 4096 || k_q16.size() != 512 || v_q16.size() != 512) {
            throw std::runtime_error("full attention projection shape mismatch");
        }

        auto q_norm_weight = gguf::WeightToQ16(*load(prefix + "attn_q_norm.weight"));
        auto k_norm_weight = gguf::WeightToQ16(*load(prefix + "attn_k_norm.weight"));
        std::vector<int64_t> query_q16(2048, 0);
        for (size_t head = 0; head < 8; ++head) {
            std::vector<int64_t> q_head(
                q_gate_q16.begin() + head * 256,
                q_gate_q16.begin() + (head + 1) * 256);
            auto q_normed = RMSNormQ16Vector(q_head, q_norm_weight);
            ApplyRoPEQ16(q_normed, position);
            std::copy(q_normed.begin(), q_normed.end(), query_q16.begin() + head * 256);
        }

        std::vector<int64_t> current_keys_q16(512, 0);
        for (size_t kv_head = 0; kv_head < 2; ++kv_head) {
            std::vector<int64_t> k_head(
                k_q16.begin() + kv_head * 256,
                k_q16.begin() + (kv_head + 1) * 256);
            auto k_normed = RMSNormQ16Vector(k_head, k_norm_weight);
            ApplyRoPEQ16(k_normed, position);
            std::copy(k_normed.begin(), k_normed.end(), current_keys_q16.begin() + kv_head * 256);
        }
        state.keys_q16.insert(state.keys_q16.end(),
                              current_keys_q16.begin(),
                              current_keys_q16.end());
        state.values_q16.insert(state.values_q16.end(), v_q16.begin(), v_q16.end());
        ++state.tokens;

        std::vector<int64_t> attn_q16(2048, 0);
        transformer::DiscreteSoftmax softmax;
        constexpr int64_t inv_sqrt_256_q16 = 4096;
        for (size_t head = 0; head < 8; ++head) {
            const size_t kv_head = head / 4;
            std::vector<int32_t> logits_q8_8(state.tokens, 0);
            for (size_t token_idx = 0; token_idx < state.tokens; ++token_idx) {
                int64_t score_q16 = 0;
                for (size_t d = 0; d < 256; ++d) {
                    const int64_t q_scaled =
                        SaturatingMulShift(query_q16[head * 256 + d], inv_sqrt_256_q16, 16);
                    const int64_t key =
                        state.keys_q16[(token_idx * 2 + kv_head) * 256 + d];
                    score_q16 = SaturatingAdd(
                        score_q16,
                        SaturatingMulShift(q_scaled, key, 16));
                }
                logits_q8_8[token_idx] = static_cast<int32_t>(std::clamp<int64_t>(
                    RoundShift(score_q16, 8),
                    std::numeric_limits<int32_t>::min(),
                    std::numeric_limits<int32_t>::max()));
            }

            const auto probs_q16 = softmax.Compute(logits_q8_8);
            for (size_t d = 0; d < 256; ++d) {
                int64_t value_sum_q16 = 0;
                for (size_t token_idx = 0; token_idx < state.tokens; ++token_idx) {
                    const int64_t value =
                        state.values_q16[(token_idx * 2 + kv_head) * 256 + d];
                    value_sum_q16 = SaturatingAdd(
                        value_sum_q16,
                        SaturatingMulShift(value, probs_q16[token_idx], 16));
                }
                const size_t out_idx = head * 256 + d;
                const int64_t gate_q16 = SigmoidQ16(q_gate_q16[2048 + out_idx]);
                attn_q16[out_idx] = SaturatingMulShift(value_sum_q16, gate_q16, 16);
            }
        }

        auto out = ProjectAnyQ8_8ToQ16(*load(prefix + "attn_output.weight"), Q16ToQ8_8(attn_q16));
        return AddResidualQ8_8(input, out);
    };

    auto run_token = [&](int raw_token, size_t position) {
        const size_t token_id = static_cast<size_t>(
            std::clamp<int>(raw_token, 0, static_cast<int>(model_config_.vocab_size - 1)));
        std::vector<int32_t> hidden_q16 = gguf::DecodeKQuantRowQ16(*embedding, token_id);
        std::vector<int16_t> token_hidden = Q16ToQ8_8(hidden_q16);

        for (int64_t layer = 0; layer < model_config_.num_layers; ++layer) {
            if (layer % 4 == 3) {
                token_hidden = apply_full_attention(
                    layer,
                    token_hidden,
                    state.full_states[static_cast<size_t>(layer)],
                    position);
            } else {
                token_hidden = apply_linear_attention(
                    layer,
                    token_hidden,
                    state.linear_states[static_cast<size_t>(layer)]);
            }
            token_hidden = apply_ffn(layer, token_hidden);
        }
        return token_hidden;
    };

    auto select_from_hidden = [&](const std::vector<int16_t>& last_hidden,
                                  const std::vector<int>& history,
                                  int step) {
        auto output_norm = gguf::WeightToQ16(*load("output_norm.weight"));
        auto final_q16 = transformer::RMSNormQ8_8ToQ16(last_hidden, output_norm, 1);
        auto final_q8 = Q16ToQ8_8(final_q16);
        auto logits_q16 = gguf::ProjectKQuantQ8_8ToQ16(*embedding, final_q8);

        const auto sample = sampling::SampleLogitsQ16(
            logits_q16,
            ToDcaSamplingConfig(gen_config),
            history,
            step);
        return sample.token_id;
    };

    for (int token : prompt_tokens) {
        hidden = run_token(token, state.next_position);
        state.history_tokens.push_back(token);
        ++state.next_position;
        ++state.prompt_tokens_evaluated;
    }

    if (max_tokens <= 0) return {};
    if (hidden.empty()) {
        throw std::runtime_error("DCA layered token selection requires at least one context token");
    }

    std::vector<int> generated_tokens;
    generated_tokens.reserve(static_cast<size_t>(max_tokens));
    for (int step = 0; step < max_tokens; ++step) {
        const int token = select_from_hidden(hidden, state.history_tokens, step);
        generated_tokens.push_back(token);
        state.history_tokens.push_back(token);
        ++state.generated_tokens;
        ++state.last_generated_tokens;
        if (token_callback) token_callback(token);
        hidden = run_token(token, state.next_position);
        ++state.next_position;
        if (token == tokenizer_->EosTokenID()) break;
    }
    return generated_tokens;
}

std::vector<Qwen3_5::GenerationResult> Qwen3_5::GenerateBatch(
    const std::vector<std::string>& prompts,
    const GenerationConfig& config) {
    std::vector<GenerationResult> out;
    out.reserve(prompts.size());
    for (const auto& prompt : prompts) out.push_back(Generate(prompt, config));
    return out;
}

void Qwen3_5::GenerateStream(
    const std::string& prompt,
    StreamCallback callback,
    const GenerationConfig& config) {
    GenerationConfig stream_config = config;
    stream_config.stream_callback = std::move(callback);
    (void)Generate(prompt, stream_config);
}

Qwen3_5::Session Qwen3_5::CreateSession() const {
    return Session{};
}

void Qwen3_5::ResetSession(Session& session) const {
    if (!session.state_) session.state_ = std::make_unique<Session::State>();
    session.state_->layered.Reset();
}

Qwen3_5::SessionStats Qwen3_5::GetSessionStats(const Session& session) const {
    SessionStats stats;
    if (!session.state_) return stats;
    const auto& state = session.state_->layered;
    stats.tokens_in_state = static_cast<int64_t>(state.history_tokens.size());
    stats.prompt_tokens_evaluated = state.prompt_tokens_evaluated;
    stats.generated_tokens = state.generated_tokens;
    stats.reused_prefix_tokens = state.last_reused_prefix_tokens;
    stats.last_prompt_tokens_evaluated = state.last_prompt_tokens_evaluated;
    stats.last_generated_tokens = state.last_generated_tokens;
    return stats;
}

Qwen3_5::GenerationResult Qwen3_5::GenerateWithSession(
    Session& session,
    const std::string& prompt_delta,
    const GenerationConfig& gen_config) {
    const auto start = std::chrono::high_resolution_clock::now();

    GenerationResult result;
    if (!loaded_) {
        result.text = "Error: model is not loaded";
        return result;
    }
    if (!session.state_) session.state_ = std::make_unique<Session::State>();
    if (gen_config.max_tokens < 0) {
        throw std::invalid_argument("max_tokens must be non-negative");
    }

    std::vector<int> prompt_tokens = tokenizer_->Encode(prompt_delta);
    auto& state = session.state_->layered;
    const int64_t requested_tokens =
        static_cast<int64_t>(state.history_tokens.size()) +
        static_cast<int64_t>(prompt_tokens.size()) +
        static_cast<int64_t>(gen_config.max_tokens);
    if (requested_tokens > model_config_.max_position_embeddings) {
        throw std::invalid_argument("requested session context exceeds model context length");
    }

    result.token_ids = prompt_tokens;
    std::string generated;
    if (gen_config.echo) {
        generated = prompt_delta;
        if (gen_config.stream_callback) gen_config.stream_callback(prompt_delta);
    }

    const bool vocab_decode = gen_config.dca_layered_single_token || gen_config.dca_head_only;
    auto append_token = [&](int token) {
        result.token_ids.push_back(token);
        ++result.num_tokens;

        std::string piece;
        if (vocab_decode) {
            piece = tokenizer_->Decode(token);
        } else if (token >= 32 && token <= 126) {
            piece = std::string(1, static_cast<char>(token));
        } else {
            piece = tokenizer_->Decode(token);
        }
        generated += piece;
        if (gen_config.stream_callback) gen_config.stream_callback(piece);
    };

    if (gen_config.dca_layered_single_token) {
        const auto tokens = RunDcaLayeredTokens(
            state,
            prompt_tokens,
            std::max(0, gen_config.max_tokens),
            gen_config,
            [&](int token) { append_token(token); });
        (void)tokens;
    } else {
        state.last_reused_prefix_tokens = static_cast<int64_t>(state.history_tokens.size());
        state.last_prompt_tokens_evaluated = static_cast<int64_t>(prompt_tokens.size());
        state.last_generated_tokens = 0;
        state.history_tokens.insert(
            state.history_tokens.end(),
            prompt_tokens.begin(),
            prompt_tokens.end());
        state.next_position = state.history_tokens.size();
        state.prompt_tokens_evaluated += static_cast<int64_t>(prompt_tokens.size());

        if (gen_config.max_tokens > 0 && state.history_tokens.empty()) {
            throw std::runtime_error("session generation requires at least one context token");
        }
        const int steps = gen_config.dca_head_only
                              ? std::min(std::max(0, gen_config.max_tokens), 1)
                              : std::max(0, gen_config.max_tokens);
        for (int step = 0; step < steps; ++step) {
            const int token = gen_config.dca_head_only
                                  ? SelectDcaHeadOnlyToken(state.history_tokens, gen_config)
                                  : SelectDeterministicToken(state.history_tokens, step);
            state.history_tokens.push_back(token);
            state.next_position = state.history_tokens.size();
            ++state.generated_tokens;
            ++state.last_generated_tokens;
            append_token(token);
            if (token == tokenizer_->EosTokenID()) break;
        }
    }

    result.text = generated;
    result.perplexity = 0.0f;

    const auto end = std::chrono::high_resolution_clock::now();
    const double elapsed = std::chrono::duration<double>(end - start).count();
    stats_.total_time += elapsed;
    stats_.num_tokens_generated += result.num_tokens;
    if (stats_.num_tokens_generated > 0) {
        stats_.avg_time_per_token = stats_.total_time / stats_.num_tokens_generated;
    }

    return result;
}

InferenceEngine::InferenceEngine(const std::string& model_path) {
    Qwen3_5::Config cfg;
    cfg.model_path = model_path;
    model_ = std::make_unique<Qwen3_5>(cfg);
    model_->Load();
}

Qwen3_5::GenerationResult InferenceEngine::Infer(
    const std::string& prompt,
    const Qwen3_5::GenerationConfig& config) {
    if (!model_ || !model_->IsLoaded()) throw std::runtime_error("Model not loaded");
    return model_->Generate(prompt, config);
}

std::vector<Qwen3_5::GenerationResult> InferenceEngine::InferBatch(
    const std::vector<std::string>& prompts,
    const Qwen3_5::GenerationConfig& config) {
    if (!model_ || !model_->IsLoaded()) throw std::runtime_error("Model not loaded");
    return model_->GenerateBatch(prompts, config);
}

} // namespace model
} // namespace dca
