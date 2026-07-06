#pragma once

// Public umbrella header for DCA Transformer.

#define DCA_TRANSFORMER_VERSION_MAJOR 0
#define DCA_TRANSFORMER_VERSION_MINOR 1
#define DCA_TRANSFORMER_VERSION_PATCH 0

#include "dca_core/dca_ops.hpp"
#include "dca_core/finite_field.hpp"
#include "dca_core/word.hpp"

#include "gguf_reader/gguf.hpp"

#include "transformer/dca_layer.hpp"
#include "transformer/dca_norm.hpp"
#include "transformer/discrete_softmax.hpp"
#include "transformer/kv_cache.hpp"

#include "model/qwen3_5.hpp"
#include "tokenizer/qwen_vocab.hpp"

namespace dca {

inline const char* GetVersion() {
    return "0.1.0";
}

inline const char* GetBuildInfo() {
    return
#ifdef DCA_USE_OPENMP
        "OpenMP "
#endif
#ifdef DCA_USE_NUMA
        "NUMA "
#endif
#ifdef DCA_USE_AVX512
        "AVX512 "
#endif
#ifdef DCA_USE_NEON
        "NEON "
#endif
        "Build";
}

} // namespace dca
