# API Notes

This file tracks the public API shape that is active in the current CMake
target. It intentionally omits older exploratory float-based prototypes.

## Model

```cpp
namespace dca::model {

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
        float perplexity = 0.0f; // n/a unless a future evaluator fills it
        int num_tokens = 0;
    };

    struct SessionStats {
        int64_t tokens_in_state = 0;
        int64_t prompt_tokens_evaluated = 0;
        int64_t generated_tokens = 0;
        int64_t reused_prefix_tokens = 0;
        int64_t last_prompt_tokens_evaluated = 0;
        int64_t last_generated_tokens = 0;
    };

    class Session;

    explicit Qwen3_5(const Config& config);
    bool Load();
    bool IsLoaded() const;

    GenerationResult Generate(
        const std::string& prompt,
        const GenerationConfig& config = {});

    void GenerateStream(
        const std::string& prompt,
        std::function<void(const std::string&)> callback,
        const GenerationConfig& config = {});

    Session CreateSession() const;
    void ResetSession(Session& session) const;

    GenerationResult GenerateWithSession(
        Session& session,
        const std::string& prompt_delta,
        const GenerationConfig& config = {});

    SessionStats GetSessionStats(const Session& session) const;
};

} // namespace dca::model
```

## Sampling

```cpp
namespace dca::sampling {

struct DcaSamplingConfig {
    int32_t temperature_q16 = 0;
    int top_k = 1;
    int32_t top_p_q16 = 65536;
    int64_t seed = -1;
};

DcaSampleResult SampleLogitsQ16(
    const std::vector<int64_t>& logits_q16,
    const DcaSamplingConfig& config,
    const std::vector<int>& history,
    int step);

} // namespace dca::sampling
```

The sampler consumes Q16 logits and keeps temperature, Top-K, Top-P and random
draws inside finite integer arithmetic.

## Session Reuse

`GenerateWithSession` appends only `prompt_delta` to an existing finite
conversation state. In the layered path, the session keeps token ids, Q8.8
hidden state, Q16 recurrent state, Q16 full-attention K/V state and explicit
positions. `GetSessionStats` reports how many prefix tokens were reused and
how many prompt tokens were newly evaluated on the last call.

## Tokenizer

```cpp
namespace dca {

class QwenTokenizer {
public:
    bool LoadFromGGUF(const gguf::GGUFReader& reader);
    std::vector<int> Encode(const std::string& text);
    std::vector<std::vector<int>> EncodeBatch(const std::vector<std::string>& texts);
    std::string Decode(const std::vector<int>& token_ids);
    std::string Decode(int token_id);
    int PadTokenID() const;
    int EosTokenID() const;
    int BosTokenID() const;
    int UnkTokenID() const;
};

} // namespace dca
```

The tokenizer loads GGUF token, token-type and merge tables. It applies greedy
special-token matching, Qwen3.5 regex pre-tokenization and ranked byte-level
BPE merges.

## GGUF

```cpp
namespace dca::gguf {

class GGUFReader {
public:
    explicit GGUFReader(const std::string& path);
    bool Open();
    bool ReadHeader();
    bool ReadMetadata();
    bool ReadTensorInfos();
    const GGUFHeader& GetHeader() const;
    uint64_t GetTensorDataOffset() const;
    uint64_t GetAlignment() const;
    const GGUFMetadataValue& GetMetadata(const std::string& key) const;
    const GGUFTensorInfo& GetTensorInfo(const std::string& name) const;
    std::vector<uint8_t> LoadTensor(const std::string& name);
    QwenConfig GetQwenConfig() const;
    bool Validate() const;
};

class WeightLoader {
public:
    bool Open(const std::string& path);
    const QwenConfig& GetModelConfig() const;
    const std::unordered_map<std::string, WeightInfo>& GetWeightInfos() const;
    std::shared_ptr<LoadedWeight> LoadWeight(
        const std::string& name,
        bool dequantize = false);
};

} // namespace dca::gguf
```

The CI fixture in `src/test_e2e.cpp` is the smallest executable example of the
GGUF reader contract.
