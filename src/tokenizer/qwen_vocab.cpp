#include "qwen_vocab.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace dca {

namespace {

std::string Utf8FromCodePoint(uint32_t cp) {
    std::string out;
    if (cp <= 0x7f) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
    return out;
}

bool ReadUtf8CodePoint(const std::string& text, size_t& offset, uint32_t& cp) {
    if (offset >= text.size()) return false;
    const uint8_t first = static_cast<uint8_t>(text[offset]);
    if (first < 0x80) {
        cp = first;
        ++offset;
        return true;
    }

    uint32_t value = 0;
    size_t count = 0;
    if ((first & 0xe0) == 0xc0) {
        value = first & 0x1f;
        count = 2;
    } else if ((first & 0xf0) == 0xe0) {
        value = first & 0x0f;
        count = 3;
    } else if ((first & 0xf8) == 0xf0) {
        value = first & 0x07;
        count = 4;
    } else {
        cp = first;
        ++offset;
        return true;
    }

    if (offset + count > text.size()) {
        cp = first;
        ++offset;
        return true;
    }
    for (size_t i = 1; i < count; ++i) {
        const uint8_t ch = static_cast<uint8_t>(text[offset + i]);
        if ((ch & 0xc0) != 0x80) {
            cp = first;
            ++offset;
            return true;
        }
        value = (value << 6) | (ch & 0x3f);
    }
    cp = value;
    offset += count;
    return true;
}

const std::array<uint32_t, 256>& ByteToUnicodeTable() {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> out{};
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) {
            const bool direct =
                (b >= 33 && b <= 126) ||
                (b >= 161 && b <= 172) ||
                (b >= 174 && b <= 255);
            out[b] = direct ? b : 256 + extra++;
        }
        return out;
    }();
    return table;
}

std::string ByteToUnicodeSymbol(uint8_t byte) {
    return Utf8FromCodePoint(ByteToUnicodeTable()[byte]);
}

bool UnicodeToByte(uint32_t cp, uint8_t& byte) {
    const auto& table = ByteToUnicodeTable();
    for (size_t i = 0; i < table.size(); ++i) {
        if (table[i] == cp) {
            byte = static_cast<uint8_t>(i);
            return true;
        }
    }
    return false;
}

std::string PairKey(const std::string& left, const std::string& right) {
    const uint32_t n = static_cast<uint32_t>(left.size());
    std::string key;
    key.reserve(sizeof(uint32_t) + left.size() + right.size());
    key.push_back(static_cast<char>(n & 0xff));
    key.push_back(static_cast<char>((n >> 8) & 0xff));
    key.push_back(static_cast<char>((n >> 16) & 0xff));
    key.push_back(static_cast<char>((n >> 24) & 0xff));
    key += left;
    key += right;
    return key;
}

bool IsAsciiLetter(uint8_t ch) {
    return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z');
}

bool IsAsciiContraction(const std::string& text, size_t offset, size_t& bytes) {
    if (offset >= text.size() || text[offset] != '\'') return false;
    const auto lower_at = [&](size_t pos) -> char {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(text[pos])));
    };

    const size_t remaining = text.size() - offset;
    if (remaining >= 2) {
        const char c1 = lower_at(offset + 1);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            bytes = 2;
            return true;
        }
    }
    if (remaining >= 3) {
        const char c1 = lower_at(offset + 1);
        const char c2 = lower_at(offset + 2);
        if ((c1 == 'r' && c2 == 'e') ||
            (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            bytes = 3;
            return true;
        }
    }
    return false;
}

struct Utf8Unit {
    uint32_t cp = 0;
    size_t begin = 0;
    size_t end = 0;
};

std::vector<Utf8Unit> DecodeUtf8Units(const std::string& text) {
    std::vector<Utf8Unit> units;
    units.reserve(text.size());
    size_t offset = 0;
    while (offset < text.size()) {
        const size_t begin = offset;
        uint32_t cp = 0;
        ReadUtf8CodePoint(text, offset, cp);
        units.push_back({cp, begin, offset});
    }
    return units;
}

bool InRange(uint32_t cp, uint32_t lo, uint32_t hi) {
    return cp >= lo && cp <= hi;
}

#ifdef _WIN32
bool WindowsCharType(uint32_t cp, DWORD type, WORD flag) {
    wchar_t buf[2]{};
    int len = 1;
    if (cp <= 0xFFFF) {
        buf[0] = static_cast<wchar_t>(cp);
    } else if (cp <= 0x10FFFF) {
        const uint32_t value = cp - 0x10000;
        buf[0] = static_cast<wchar_t>(0xD800u + (value >> 10));
        buf[1] = static_cast<wchar_t>(0xDC00u + (value & 0x3FFu));
        len = 2;
    } else {
        return false;
    }

    WORD out[2]{};
    if (!GetStringTypeW(type, buf, len, out)) return false;
    return (out[0] & flag) != 0;
}
#endif

bool IsUnicodeWhitespace(uint32_t cp) {
    if (cp == 0x20 || InRange(cp, 0x09, 0x0D)) return true;
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
    if (InRange(cp, 0x2000, 0x200A)) return true;
    return cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000;
}

bool IsUnicodeNumber(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
#ifdef _WIN32
    if (WindowsCharType(cp, CT_CTYPE1, C1_DIGIT)) return true;
#endif
    return InRange(cp, 0x0660, 0x0669) || InRange(cp, 0x06F0, 0x06F9) ||
           InRange(cp, 0x0966, 0x096F) || InRange(cp, 0x09E6, 0x09EF) ||
           InRange(cp, 0x0A66, 0x0A6F) || InRange(cp, 0x0AE6, 0x0AEF) ||
           InRange(cp, 0x0B66, 0x0B6F) || InRange(cp, 0x0BE6, 0x0BEF) ||
           InRange(cp, 0x0C66, 0x0C6F) || InRange(cp, 0x0CE6, 0x0CEF) ||
           InRange(cp, 0x0D66, 0x0D6F) || InRange(cp, 0x0E50, 0x0E59) ||
           InRange(cp, 0x0ED0, 0x0ED9) || InRange(cp, 0x1040, 0x1049);
}

bool IsUnicodeMark(uint32_t cp) {
#ifdef _WIN32
    if (WindowsCharType(cp, CT_CTYPE3, C3_NONSPACING | C3_DIACRITIC)) return true;
#endif
    return InRange(cp, 0x0300, 0x036F) || InRange(cp, 0x0483, 0x0489) ||
           InRange(cp, 0x0591, 0x05BD) || cp == 0x05BF ||
           InRange(cp, 0x05C1, 0x05C2) || InRange(cp, 0x05C4, 0x05C5) ||
           cp == 0x05C7 || InRange(cp, 0x0610, 0x061A) ||
           InRange(cp, 0x064B, 0x065F) || cp == 0x0670 ||
           InRange(cp, 0x06D6, 0x06DC) || InRange(cp, 0x06DF, 0x06E4) ||
           InRange(cp, 0x06E7, 0x06E8) || InRange(cp, 0x06EA, 0x06ED) ||
           InRange(cp, 0x0900, 0x0903) || InRange(cp, 0x093A, 0x093C) ||
           InRange(cp, 0x0941, 0x0948) || InRange(cp, 0x094D, 0x094D) ||
           InRange(cp, 0x0951, 0x0957) || InRange(cp, 0x1AB0, 0x1AFF) ||
           InRange(cp, 0x1DC0, 0x1DFF) || InRange(cp, 0x20D0, 0x20FF) ||
           InRange(cp, 0xFE20, 0xFE2F);
}

bool IsUnicodeLetter(uint32_t cp) {
    if (cp < 0x80) return IsAsciiLetter(static_cast<uint8_t>(cp));
#ifdef _WIN32
    if (WindowsCharType(cp, CT_CTYPE1, C1_ALPHA)) return true;
#endif
    return InRange(cp, 0x00C0, 0x02AF) || InRange(cp, 0x0370, 0x052F) ||
           InRange(cp, 0x0531, 0x058F) || InRange(cp, 0x05D0, 0x05EA) ||
           InRange(cp, 0x0600, 0x06FF) || InRange(cp, 0x0750, 0x077F) ||
           InRange(cp, 0x08A0, 0x08FF) || InRange(cp, 0x0900, 0x097F) ||
           InRange(cp, 0x0980, 0x0DFF) || InRange(cp, 0x0E00, 0x0E7F) ||
           InRange(cp, 0x1000, 0x109F) || InRange(cp, 0x1100, 0x11FF) ||
           InRange(cp, 0x3040, 0x30FF) || InRange(cp, 0x3100, 0x312F) ||
           InRange(cp, 0x3130, 0x318F) || InRange(cp, 0x3400, 0x4DBF) ||
           InRange(cp, 0x4E00, 0x9FFF) || InRange(cp, 0xA000, 0xA4CF) ||
           InRange(cp, 0xAC00, 0xD7AF) || InRange(cp, 0xF900, 0xFAFF) ||
           InRange(cp, 0x10000, 0x100FA) || InRange(cp, 0x10280, 0x102D0) ||
           InRange(cp, 0x10300, 0x1039D) || InRange(cp, 0x10400, 0x1049D) ||
           InRange(cp, 0x10500, 0x10736) || InRange(cp, 0x10800, 0x10855) ||
           InRange(cp, 0x10900, 0x10A58) || InRange(cp, 0x11000, 0x11FFF) ||
           InRange(cp, 0x1E900, 0x1E95F) || InRange(cp, 0x20000, 0x2FA1F);
}

bool IsNewline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

bool IsLetterBody(uint32_t cp, const std::string& pre_type) {
    if (IsUnicodeLetter(cp)) return true;
    return pre_type == "qwen35" && IsUnicodeMark(cp);
}

bool IsPunctuationBody(uint32_t cp, const std::string& pre_type) {
    if (IsUnicodeWhitespace(cp) || IsUnicodeLetter(cp) || IsUnicodeNumber(cp)) return false;
    if (pre_type == "qwen35" && IsUnicodeMark(cp)) return false;
    return true;
}

size_t MatchQwenLetterRun(const std::vector<Utf8Unit>& units, size_t idx,
                          const std::string& pre_type) {
    const size_t n = units.size();
    if (idx >= n) return idx;

    const uint32_t cp = units[idx].cp;
    if (!IsNewline(cp) && !IsUnicodeLetter(cp) && !IsUnicodeNumber(cp) &&
        idx + 1 < n && IsLetterBody(units[idx + 1].cp, pre_type)) {
        size_t end = idx + 2;
        while (end < n && IsLetterBody(units[end].cp, pre_type)) ++end;
        return end;
    }

    if (IsLetterBody(cp, pre_type)) {
        size_t end = idx + 1;
        while (end < n && IsLetterBody(units[end].cp, pre_type)) ++end;
        return end;
    }

    return idx;
}

size_t MatchQwenPunctuationRun(const std::vector<Utf8Unit>& units, size_t idx,
                               const std::string& pre_type) {
    const size_t n = units.size();
    if (idx >= n) return idx;

    size_t start = idx;
    if (units[start].cp == ' ') {
        if (start + 1 >= n || !IsPunctuationBody(units[start + 1].cp, pre_type)) {
            return idx;
        }
        ++start;
    } else if (!IsPunctuationBody(units[start].cp, pre_type)) {
        return idx;
    }

    size_t end = start;
    while (end < n && IsPunctuationBody(units[end].cp, pre_type)) ++end;
    while (end < n && IsNewline(units[end].cp)) ++end;
    return end;
}

size_t MatchQwenNewlineRun(const std::vector<Utf8Unit>& units, size_t idx) {
    if (idx >= units.size() || !IsUnicodeWhitespace(units[idx].cp)) return idx;

    size_t end = idx;
    size_t last_newline_end = idx;
    while (end < units.size() && IsUnicodeWhitespace(units[end].cp)) {
        if (IsNewline(units[end].cp)) last_newline_end = end + 1;
        ++end;
    }
    return last_newline_end == idx ? idx : last_newline_end;
}

size_t MatchQwenWhitespaceRun(const std::vector<Utf8Unit>& units, size_t idx,
                              bool trailing_only) {
    if (idx >= units.size() || !IsUnicodeWhitespace(units[idx].cp)) return idx;

    size_t end = idx;
    while (end < units.size() && IsUnicodeWhitespace(units[end].cp)) ++end;
    if (trailing_only && end != units.size()) return idx;
    return end;
}

std::vector<std::string> PreTokenize(const std::string& text, const std::string& pre_type) {
    std::vector<std::string> segments;
    const auto units = DecodeUtf8Units(text);
    size_t i = 0;
    while (i < units.size()) {
        size_t end = i;
        size_t contraction_bytes = 0;

        if (IsAsciiContraction(text, units[i].begin, contraction_bytes)) {
            const size_t contraction_end = units[i].begin + contraction_bytes;
            while (end < units.size() && units[end].end <= contraction_end) ++end;
            segments.push_back(text.substr(units[i].begin, contraction_bytes));
            i = end;
            continue;
        }

        end = MatchQwenLetterRun(units, i, pre_type);
        if (end != i) {
            segments.push_back(text.substr(units[i].begin, units[end - 1].end - units[i].begin));
            i = end;
            continue;
        }

        if (IsUnicodeNumber(units[i].cp)) {
            segments.push_back(text.substr(units[i].begin, units[i].end - units[i].begin));
            ++i;
            continue;
        }

        end = MatchQwenPunctuationRun(units, i, pre_type);
        if (end != i) {
            segments.push_back(text.substr(units[i].begin, units[end - 1].end - units[i].begin));
            i = end;
            continue;
        }

        end = MatchQwenNewlineRun(units, i);
        if (end != i) {
            segments.push_back(text.substr(units[i].begin, units[end - 1].end - units[i].begin));
            i = end;
            continue;
        }

        end = MatchQwenWhitespaceRun(units, i, true);
        if (end == i) end = MatchQwenWhitespaceRun(units, i, false);
        if (end != i) {
            segments.push_back(text.substr(units[i].begin, units[end - 1].end - units[i].begin));
            i = end;
            continue;
        }

        segments.push_back(text.substr(units[i].begin, units[i].end - units[i].begin));
        ++i;
    }
    return segments;
}

std::vector<std::string> ByteEncodeSegment(const std::string& segment) {
    std::vector<std::string> out;
    out.reserve(segment.size());
    for (uint8_t byte : segment) {
        out.push_back(ByteToUnicodeSymbol(byte));
    }
    return out;
}

std::string DecodeByteUnicodeToken(const std::string& token) {
    std::string out;
    size_t offset = 0;
    while (offset < token.size()) {
        const size_t before = offset;
        uint32_t cp = 0;
        if (!ReadUtf8CodePoint(token, offset, cp)) break;
        uint8_t byte = 0;
        if (UnicodeToByte(cp, byte)) {
            out.push_back(static_cast<char>(byte));
        } else {
            out.append(token.data() + before, offset - before);
        }
    }
    return out;
}

} // namespace

BPETokenizer::BPETokenizer(int vocab_size)
    : pad_token_id_(0),
      eos_token_id_(151643),
      bos_token_id_(151643),
      unk_token_id_(0) {
    pre_tokenizer_type_ = "qwen35";
    inverse_vocab_.reserve(static_cast<size_t>(std::max(vocab_size, 256)));
    for (int i = 0; i < 256; ++i) {
        std::string token = ByteToUnicodeSymbol(static_cast<uint8_t>(i));
        vocab_[token] = i;
        inverse_vocab_.push_back(token);
    }
}

bool BPETokenizer::LoadVocab(const std::string&) {
    return true;
}

bool BPETokenizer::LoadVocabFromGGUF(const gguf::GGUFReader& reader) {
    if (!reader.HasMetadata("tokenizer.ggml.tokens")) return false;
    const auto& tokens = reader.GetMetadata("tokenizer.ggml.tokens");
    if (!tokens.IsArray()) return false;

    vocab_.clear();
    inverse_vocab_.clear();
    merge_rules_.clear();
    merge_ranks_.clear();
    special_token_ids_.clear();
    special_ids_.clear();
    special_tokens_by_length_.clear();
    inverse_vocab_.reserve(tokens.array_values.size());

    if (reader.HasMetadata("tokenizer.ggml.pre") &&
        reader.GetMetadata("tokenizer.ggml.pre").IsString()) {
        pre_tokenizer_type_ = reader.GetMetadata("tokenizer.ggml.pre").AsString();
    }

    std::vector<int> token_types(tokens.array_values.size(), 1);
    if (reader.HasMetadata("tokenizer.ggml.token_type")) {
        const auto& types = reader.GetMetadata("tokenizer.ggml.token_type");
        if (types.IsArray()) {
            const size_t n = std::min(types.array_values.size(), token_types.size());
            for (size_t i = 0; i < n; ++i) {
                if (types.array_values[i].IsInt()) {
                    token_types[i] = static_cast<int>(types.array_values[i].AsInt64());
                }
            }
        }
    }

    for (size_t i = 0; i < tokens.array_values.size(); ++i) {
        const auto& value = tokens.array_values[i];
        inverse_vocab_.push_back(value.IsString() ? value.AsString() : std::string{});
        if (!value.IsString()) continue;
        if (vocab_.find(value.AsString()) == vocab_.end()) {
            vocab_[value.AsString()] = static_cast<int>(i);
        }
        if (token_types[i] != 1 && token_types[i] != 5 && !value.AsString().empty()) {
            special_token_ids_[value.AsString()] = static_cast<int>(i);
            special_ids_.insert(static_cast<int>(i));
        }
    }
    RebuildSpecialTokenOrder();

    if (reader.HasMetadata("tokenizer.ggml.merges")) {
        const auto& merges = reader.GetMetadata("tokenizer.ggml.merges");
        if (merges.IsArray()) {
            merge_rules_.reserve(merges.array_values.size());
            for (size_t rank = 0; rank < merges.array_values.size(); ++rank) {
                const auto& value = merges.array_values[rank];
                if (!value.IsString()) continue;
                const std::string& merge = value.AsString();
                const size_t split = merge.find(' ');
                if (split == std::string::npos || split == 0 || split + 1 >= merge.size()) {
                    continue;
                }
                MergeRule rule{merge.substr(0, split), merge.substr(split + 1), {}};
                rule.result = rule.left + rule.right;
                merge_ranks_.emplace(PairKey(rule.left, rule.right), static_cast<int>(rank));
                merge_rules_.push_back(std::move(rule));
            }
        }
    }

    if (reader.HasMetadata("tokenizer.ggml.eos_token_id")) {
        eos_token_id_ = static_cast<int>(reader.GetMetadata("tokenizer.ggml.eos_token_id").AsInt64());
    }
    if (reader.HasMetadata("tokenizer.ggml.padding_token_id")) {
        pad_token_id_ = static_cast<int>(reader.GetMetadata("tokenizer.ggml.padding_token_id").AsInt64());
    }
    if (reader.HasMetadata("tokenizer.ggml.bos_token_id")) {
        bos_token_id_ = static_cast<int>(reader.GetMetadata("tokenizer.ggml.bos_token_id").AsInt64());
    }
    if (reader.HasMetadata("tokenizer.ggml.unknown_token_id")) {
        unk_token_id_ = static_cast<int>(reader.GetMetadata("tokenizer.ggml.unknown_token_id").AsInt64());
    }

    return !inverse_vocab_.empty();
}

std::vector<int> BPETokenizer::Encode(const std::string& text) {
    std::vector<int> ids;
    ids.reserve(text.size());

    size_t offset = 0;
    while (offset < text.size()) {
        int special_id = -1;
        size_t special_bytes = 0;
        if (MatchSpecialToken(text, offset, special_id, special_bytes)) {
            ids.push_back(special_id);
            offset += special_bytes;
            continue;
        }

        size_t next = offset + 1;
        while (next < text.size()) {
            if (MatchSpecialToken(text, next, special_id, special_bytes)) break;
            ++next;
        }
        EncodePlainSegment(text.substr(offset, next - offset), ids);
        offset = next;
    }
    return ids;
}

void BPETokenizer::EncodePlainSegment(const std::string& text, std::vector<int>& ids) const {
    for (const auto& segment : PreTokenize(text, pre_tokenizer_type_)) {
        const auto symbols = ApplyBPE(ByteEncodeSegment(segment));
        for (const auto& token : symbols) {
            auto it = vocab_.find(token);
            if (it != vocab_.end()) {
                ids.push_back(it->second);
                continue;
            }

            size_t offset = 0;
            while (offset < token.size()) {
                const size_t before = offset;
                uint32_t cp = 0;
                ReadUtf8CodePoint(token, offset, cp);
                const std::string piece(token.data() + before, offset - before);
                auto piece_it = vocab_.find(piece);
                ids.push_back(piece_it == vocab_.end() ? unk_token_id_ : piece_it->second);
            }
        }
    }
}

std::vector<std::vector<int>> BPETokenizer::EncodeBatch(
    const std::vector<std::string>& texts) {
    std::vector<std::vector<int>> out;
    out.reserve(texts.size());
    for (const auto& text : texts) out.push_back(Encode(text));
    return out;
}

std::string BPETokenizer::Decode(const std::vector<int>& token_ids) {
    std::string out;
    for (int id : token_ids) out += Decode(id);
    return out;
}

std::string BPETokenizer::Decode(int token_id) {
    if (token_id >= 0 && static_cast<size_t>(token_id) < inverse_vocab_.size()) {
        std::string token = inverse_vocab_[static_cast<size_t>(token_id)];
        if (special_ids_.find(token_id) != special_ids_.end() ||
            token.rfind("<|", 0) == 0) {
            return token;
        }
        return DecodeByteUnicodeToken(token);
    }
    if (token_id >= 0 && token_id < 256) {
        return DecodeByteUnicodeToken(ByteToUnicodeSymbol(static_cast<uint8_t>(token_id)));
    }
    return "";
}

bool BPETokenizer::Contains(const std::string& token) const {
    return vocab_.find(token) != vocab_.end();
}

void BPETokenizer::RebuildSpecialTokenOrder() {
    special_tokens_by_length_.clear();
    special_tokens_by_length_.reserve(special_token_ids_.size());
    for (const auto& kv : special_token_ids_) {
        special_tokens_by_length_.push_back(kv);
    }
    std::sort(
        special_tokens_by_length_.begin(),
        special_tokens_by_length_.end(),
        [](const auto& a, const auto& b) {
            if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
            return a.first < b.first;
        });
}

bool BPETokenizer::MatchSpecialToken(
    const std::string& text,
    size_t offset,
    int& token_id,
    size_t& token_bytes) const {
    for (const auto& kv : special_tokens_by_length_) {
        const std::string& token = kv.first;
        if (token.empty() || offset + token.size() > text.size()) continue;
        if (text.compare(offset, token.size(), token) == 0) {
            token_id = kv.second;
            token_bytes = token.size();
            return true;
        }
    }
    return false;
}

std::vector<std::string> BPETokenizer::ApplyBPE(const std::vector<std::string>& tokens) const {
    if (tokens.size() < 2 || merge_ranks_.empty()) return tokens;

    std::vector<std::string> current = tokens;
    while (current.size() >= 2) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_index = current.size();

        for (size_t i = 0; i + 1 < current.size(); ++i) {
            const auto it = merge_ranks_.find(PairKey(current[i], current[i + 1]));
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_index = i;
            }
        }

        if (best_index == current.size()) break;

        current[best_index] += current[best_index + 1];
        current.erase(current.begin() + static_cast<std::ptrdiff_t>(best_index + 1));
    }

    return current;
}

BPETokenizer::MergeRule BPETokenizer::GetNextMerge(
    const std::string& left,
    const std::string& right) const {
    const auto it = merge_ranks_.find(PairKey(left, right));
    if (it == merge_ranks_.end()) return {};
    return {left, right, left + right};
}

QwenTokenizer::QwenTokenizer() : bpe_(std::make_unique<BPETokenizer>()) {}

bool QwenTokenizer::Load(const std::string& vocab_path) {
    return bpe_->LoadVocab(vocab_path);
}

bool QwenTokenizer::LoadFromGGUF(const gguf::GGUFReader& reader) {
    return bpe_->LoadVocabFromGGUF(reader);
}

std::vector<int> QwenTokenizer::Encode(const std::string& text) {
    return bpe_->Encode(text);
}

std::vector<std::vector<int>> QwenTokenizer::EncodeBatch(
    const std::vector<std::string>& texts) {
    return bpe_->EncodeBatch(texts);
}

std::string QwenTokenizer::Decode(const std::vector<int>& token_ids) {
    return bpe_->Decode(token_ids);
}

std::string QwenTokenizer::Decode(int token_id) {
    return bpe_->Decode(token_id);
}

ChatTemplate::ChatTemplate()
    : template_str_("<|im_start|>{role}\n{content}<|im_end|>\n") {}

std::string ChatTemplate::Apply(const Conversation& messages) const {
    std::ostringstream oss;
    for (const auto& msg : messages) {
        const char* role = "user";
        if (msg.role == Role::System) role = "system";
        if (msg.role == Role::Assistant) role = "assistant";
        oss << "<|im_start|>" << role << "\n" << msg.content << "<|im_end|>\n";
    }
    oss << "<|im_start|>assistant\n";
    return oss.str();
}

std::string ChatTemplate::ApplySingle(
    const std::string& user_message,
    const std::string& system_prompt) const {
    Conversation conv;
    if (!system_prompt.empty()) conv.push_back({Role::System, system_prompt});
    conv.push_back({Role::User, user_message});
    return Apply(conv);
}

std::string ChatTemplate::ApplyMulti(const Conversation& messages) const {
    return Apply(messages);
}

} // namespace dca
