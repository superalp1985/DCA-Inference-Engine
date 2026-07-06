#pragma once

#include "../gguf_reader/gguf.hpp"
#include "../gguf_reader/weight_loader.hpp"
#include "../tokenizer/qwen_vocab.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace dca {
namespace model {

class Qwen3_5 {
public:
    struct Config {
        std::string model_path;
        int64_t max_seq_len = 262144;
        int64_t context_len = 128000;
    };

    struct GenerationConfig {
        int max_tokens = 100;
        int32_t temperature_q16 = 0;
        int top_k = 1;
        int32_t top_p_q16 = 65536;
        int64_t seed = -1;
        bool echo = false;
        bool dca_head_only = false;
        bool dca_layered_single_token = true;
        std::function<void(const std::string&)> stream_callback = {};
    };

    struct GenerationResult {
        std::string text;
        std::vector<int> token_ids;
        float perplexity = 0.0f;
        int num_tokens = 0;
    };

    struct ModelInfo {
        std::string name = "Qwen3.5";
        std::string version = "0.1.0";
        int64_t num_parameters = 0;
        int64_t context_length = 0;
        int64_t vocab_size = 0;
        int64_t num_layers = 0;
    };

    struct ModelStats {
        int64_t num_tokens_generated = 0;
        double avg_time_per_token = 0.0;
        double total_time = 0.0;
    };

    struct SessionStats {
        int64_t tokens_in_state = 0;
        int64_t prompt_tokens_evaluated = 0;
        int64_t generated_tokens = 0;
        int64_t reused_prefix_tokens = 0;
        int64_t last_prompt_tokens_evaluated = 0;
        int64_t last_generated_tokens = 0;
    };

    using StreamCallback = std::function<void(const std::string&)>;

    class Session {
    public:
        Session();
        ~Session();
        Session(Session&&) noexcept;
        Session& operator=(Session&&) noexcept;
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;

    private:
        friend class Qwen3_5;
        struct State;
        std::unique_ptr<State> state_;
    };

private:
    struct LayeredRuntimeState;

    Config config_;
    gguf::QwenConfig model_config_;
    ModelInfo info_;
    ModelStats stats_;
    bool loaded_ = false;

    std::unique_ptr<gguf::QwenWeightLoader> weights_;
    std::unique_ptr<QwenTokenizer> tokenizer_;

public:
    explicit Qwen3_5(const Config& config);

    bool Load();
    bool IsLoaded() const { return loaded_; }

    GenerationResult Generate(
        const std::string& prompt,
        const GenerationConfig& config = {});

    std::vector<GenerationResult> GenerateBatch(
        const std::vector<std::string>& prompts,
        const GenerationConfig& config = {});

    void GenerateStream(
        const std::string& prompt,
        StreamCallback callback,
        const GenerationConfig& config = {});

    Session CreateSession() const;
    void ResetSession(Session& session) const;
    GenerationResult GenerateWithSession(
        Session& session,
        const std::string& prompt_delta,
        const GenerationConfig& config = {});
    SessionStats GetSessionStats(const Session& session) const;

    ModelInfo GetInfo() const { return info_; }
    const ModelStats& GetStats() const { return stats_; }

private:
    int SelectDeterministicToken(const std::vector<int>& context, int step) const;
    int SelectDcaHeadOnlyToken(
        const std::vector<int>& context,
        const GenerationConfig& config) const;
    int SelectDcaLayeredSingleToken(const std::vector<int>& context) const;
    std::vector<int> SelectDcaLayeredTokens(
        const std::vector<int>& context,
        int max_tokens,
        const GenerationConfig& config,
        const std::function<void(int)>& token_callback = {}) const;
    std::vector<int> RunDcaLayeredTokens(
        LayeredRuntimeState& state,
        const std::vector<int>& prompt_tokens,
        int max_tokens,
        const GenerationConfig& config,
        const std::function<void(int)>& token_callback = {}) const;
};

class InferenceEngine {
    std::unique_ptr<Qwen3_5> model_;

public:
    explicit InferenceEngine(const std::string& model_path);

    Qwen3_5::GenerationResult Infer(
        const std::string& prompt,
        const Qwen3_5::GenerationConfig& config = {});

    std::vector<Qwen3_5::GenerationResult> InferBatch(
        const std::vector<std::string>& prompts,
        const Qwen3_5::GenerationConfig& config = {});

    Qwen3_5* GetModel() { return model_.get(); }
};

} // namespace model
} // namespace dca
