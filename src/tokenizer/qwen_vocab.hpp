#pragma once

#include "../gguf_reader/gguf.hpp"

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dca {

class BPETokenizer {
public:
    struct MergeRule {
        std::string left;
        std::string right;
        std::string result;
    };

private:
    std::unordered_map<std::string, int> vocab_;
    std::vector<std::string> inverse_vocab_;
    std::vector<MergeRule> merge_rules_;
    std::unordered_map<std::string, int> merge_ranks_;
    std::unordered_map<std::string, int> special_token_ids_;
    std::unordered_set<int> special_ids_;
    std::vector<std::pair<std::string, int>> special_tokens_by_length_;
    std::string pre_tokenizer_type_;
    int pad_token_id_;
    int eos_token_id_;
    int bos_token_id_;
    int unk_token_id_;

public:
    explicit BPETokenizer(int vocab_size = 248320);
    ~BPETokenizer() = default;

    bool LoadVocab(const std::string& vocab_path);
    bool LoadVocabFromGGUF(const gguf::GGUFReader& reader);

    std::vector<int> Encode(const std::string& text);
    std::vector<std::vector<int>> EncodeBatch(const std::vector<std::string>& texts);

    std::string Decode(const std::vector<int>& token_ids);
    std::string Decode(int token_id);

    int PadTokenID() const { return pad_token_id_; }
    int EosTokenID() const { return eos_token_id_; }
    int BosTokenID() const { return bos_token_id_; }
    int UnkTokenID() const { return unk_token_id_; }

    int64_t VocabSize() const { return static_cast<int64_t>(vocab_.size()); }
    bool Contains(const std::string& token) const;

private:
    void EncodePlainSegment(const std::string& text, std::vector<int>& ids) const;
    bool MatchSpecialToken(const std::string& text, size_t offset, int& token_id,
                           size_t& token_bytes) const;
    void RebuildSpecialTokenOrder();
    std::vector<std::string> ApplyBPE(const std::vector<std::string>& tokens) const;
    MergeRule GetNextMerge(const std::string& left, const std::string& right) const;
};

class QwenTokenizer {
    std::unique_ptr<BPETokenizer> bpe_;

public:
    explicit QwenTokenizer();
    ~QwenTokenizer() = default;

    bool Load(const std::string& vocab_path);
    bool LoadFromGGUF(const gguf::GGUFReader& reader);

    std::vector<int> Encode(const std::string& text);
    std::vector<std::vector<int>> EncodeBatch(const std::vector<std::string>& texts);

    std::string Decode(const std::vector<int>& token_ids);
    std::string Decode(int token_id);

    int PadTokenID() const { return bpe_->PadTokenID(); }
    int EosTokenID() const { return bpe_->EosTokenID(); }
    int BosTokenID() const { return bpe_->BosTokenID(); }
    int UnkTokenID() const { return bpe_->UnkTokenID(); }

    int64_t VocabSize() const { return bpe_->VocabSize(); }
    BPETokenizer* GetBPETokenizer() { return bpe_.get(); }
};

class ChatTemplate {
public:
    enum class Role {
        System,
        User,
        Assistant
    };

    struct Message {
        Role role;
        std::string content;
    };

    using Conversation = std::vector<Message>;

private:
    std::string template_str_;

public:
    explicit ChatTemplate();
    ~ChatTemplate() = default;

    std::string Apply(const Conversation& messages) const;
    std::string ApplySingle(
        const std::string& user_message,
        const std::string& system_prompt = "") const;
    std::string ApplyMulti(const Conversation& messages) const;
};

} // namespace dca
