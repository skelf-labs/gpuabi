#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string_view>

namespace gpuabi {

namespace {

// Simple JSON value extraction helpers
// These are minimal implementations for parsing tokenizer.json

std::string read_file(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) return "";

    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// Skip whitespace
const char* skip_ws(const char* p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        p++;
    }
    return p;
}

// Parse a JSON string
const char* parse_json_string(const char* p, const char* end, std::string& out) {
    out.clear();
    if (p >= end || *p != '"') return nullptr;
    p++;

    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) {
            p++;
            switch (*p) {
                case 'n':
                    out += '\n';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case '"':
                    out += '"';
                    break;
                case '\\':
                    out += '\\';
                    break;
                case 'u':
                    // Unicode escape - simplified handling
                    if (p + 4 < end) {
                        // Parse 4 hex digits
                        uint32_t code = 0;
                        for (int i = 0; i < 4; i++) {
                            p++;
                            char c = *p;
                            if (c >= '0' && c <= '9')
                                code = code * 16 + (c - '0');
                            else if (c >= 'a' && c <= 'f')
                                code = code * 16 + (c - 'a' + 10);
                            else if (c >= 'A' && c <= 'F')
                                code = code * 16 + (c - 'A' + 10);
                        }
                        // Convert to UTF-8
                        if (code < 0x80) {
                            out += static_cast<char>(code);
                        } else if (code < 0x800) {
                            out += static_cast<char>(0xC0 | (code >> 6));
                            out += static_cast<char>(0x80 | (code & 0x3F));
                        } else {
                            out += static_cast<char>(0xE0 | (code >> 12));
                            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (code & 0x3F));
                        }
                    }
                    break;
                default:
                    out += *p;
                    break;
            }
        } else {
            out += *p;
        }
        p++;
    }

    if (p >= end) return nullptr;
    return p + 1;
}

// Read one BPE rule in either the legacy "token1 token2" form or the newer
// ["token1", "token2"] form. Return nullptr for an incomplete/malformed rule.
const char* parse_merge_rule(const char* p, const char* end, std::string& t1, std::string& t2) {
    if (p >= end) return nullptr;
    if (*p == '"') {
        std::string rule;
        p = parse_json_string(p, end, rule);
        if (!p) return nullptr;
        size_t space_pos = rule.find(' ');
        if (space_pos == std::string::npos) return nullptr;
        t1 = rule.substr(0, space_pos);
        t2 = rule.substr(space_pos + 1);
    } else if (*p == '[') {
        p = parse_json_string(skip_ws(p + 1, end), end, t1);
        if (!p) return nullptr;
        p = skip_ws(p, end);
        if (p >= end || *p != ',') return nullptr;
        p = parse_json_string(skip_ws(p + 1, end), end, t2);
        if (!p) return nullptr;
        p = skip_ws(p, end);
        if (p >= end || *p != ']') return nullptr;
        ++p;
    } else {
        return nullptr;
    }
    return t1.empty() || t2.empty() ? nullptr : p;
}

// Parse a JSON number (integer)
const char* parse_json_number(const char* p, const char* end, int64_t& out) {
    out = 0;
    bool negative = false;

    if (p < end && *p == '-') {
        negative = true;
        p++;
    }

    while (p < end && *p >= '0' && *p <= '9') {
        out = out * 10 + (*p - '0');
        p++;
    }

    if (negative) out = -out;
    return p;
}

// Find a key in JSON object and return pointer to value
const char* find_json_key(const char* json, const char* end, const std::string& key) {
    const char* p = json;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') return nullptr;

        if (*p != '"') {
            p++;
            continue;
        }

        std::string found_key;
        p = parse_json_string(p, end, found_key);
        if (!p) return nullptr;

        p = skip_ws(p, end);
        if (p >= end || *p != ':') return nullptr;
        p++;
        p = skip_ws(p, end);

        if (found_key == key) {
            return p;
        }

        // Skip value
        int depth = 0;
        bool in_string = false;
        while (p < end) {
            if (in_string) {
                if (*p == '\\' && p + 1 < end) {
                    p += 2;
                    continue;
                }
                if (*p == '"') in_string = false;
            } else {
                if (*p == '"')
                    in_string = true;
                else if (*p == '{' || *p == '[')
                    depth++;
                else if (*p == '}' || *p == ']') {
                    if (depth == 0) break;
                    depth--;
                } else if (*p == ',' && depth == 0)
                    break;
            }
            p++;
        }
    }

    return nullptr;
}

bool uses_gpt2_split(const char* start, const char* end) {
    const char* pre = find_json_key(start, end, "pre_tokenizer");
    if (!pre || pre == end || *pre != '{') return false;

    auto string_field = [end](const char* obj, const char* key) {
        const char* value = find_json_key(obj, end, key);
        std::string field;
        if (value) parse_json_string(value, end, field);
        return field;
    };
    std::string type = string_field(pre, "type");
    if (type == "ByteLevel") {
        const char* use_regex = find_json_key(pre, end, "use_regex");
        return !use_regex || std::string_view(use_regex, end - use_regex).substr(0, 4) == "true";
    }
    if (type != "Split") return false;
    const char* pattern = find_json_key(pre, end, "pattern");
    return pattern && pattern != end && *pattern == '{' &&
           string_field(pattern, "Regex") ==
               R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
}

// Scan the GPT-2 alternatives in order. Non-ASCII bytes stay together until
// full byte-level mapping and Unicode classification are supported (#21).
std::vector<std::string> split_gpt2(std::string_view text) {
    enum class Kind { Space, Letter, Number, Other };
    auto kind = [](unsigned char c) {
        if (std::isspace(c)) return Kind::Space;
        if (std::isalpha(c) || c >= 128) return Kind::Letter;
        if (std::isdigit(c)) return Kind::Number;
        return Kind::Other;
    };

    std::vector<std::string> tokens;
    while (!text.empty()) {
        size_t n = 0;
        if (text.front() == '\'') {
            for (std::string_view suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
                if (text.substr(0, suffix.size()) == suffix) {
                    n = suffix.size();
                    break;
                }
            }
        }
        if (!n) {
            // Only a literal space can prefix a non-whitespace run.
            if (text.front() == ' ' && text.size() > 1 && kind(text[1]) != Kind::Space) ++n;
            Kind group = kind(text[n]);
            while (n < text.size() && kind(text[n]) == group) ++n;
            // The negative lookahead in \s+(?!\S) leaves the final whitespace
            // for the next match unless this run ends the string.
            if (group == Kind::Space && n > 1 && n < text.size()) --n;
        }
        std::string piece;
        for (char c : text.substr(0, n)) {
            if (c == ' ')
                piece += "Ġ";
            else
                piece += c;
        }
        tokens.push_back(std::move(piece));
        text.remove_prefix(n);
    }
    return tokens;
}

}  // namespace

// ============================================================================
// BPETokenizer Implementation
// ============================================================================

Status BPETokenizer::load(const std::string& path) {
    std::string json = read_file(path);
    if (json.empty()) {
        return Status::INVALID_REQUEST;
    }

    const char* start = json.c_str();
    const char* end = start + json.size();

    gpt2_split_ = uses_gpt2_split(start, end);

    // Parse vocabulary from "model" -> "vocab"
    const char* model_ptr = find_json_key(start, end, "model");
    if (!model_ptr) {
        return Status::INVALID_REQUEST;
    }

    const char* vocab_ptr = find_json_key(model_ptr, end, "vocab");
    if (!vocab_ptr) {
        return Status::INVALID_REQUEST;
    }

    // Parse vocab object: {"token": id, ...}
    vocab_ptr = skip_ws(vocab_ptr, end);
    if (vocab_ptr >= end || *vocab_ptr != '{') {
        return Status::INVALID_REQUEST;
    }
    vocab_ptr++;

    size_t max_id = 0;
    while (vocab_ptr < end) {
        vocab_ptr = skip_ws(vocab_ptr, end);
        if (vocab_ptr >= end) break;

        if (*vocab_ptr == '}') break;

        std::string token;
        vocab_ptr = parse_json_string(vocab_ptr, end, token);
        if (!vocab_ptr) break;

        vocab_ptr = skip_ws(vocab_ptr, end);
        if (vocab_ptr >= end || *vocab_ptr != ':') break;
        vocab_ptr++;

        vocab_ptr = skip_ws(vocab_ptr, end);
        int64_t id;
        vocab_ptr = parse_json_number(vocab_ptr, end, id);

        vocab_[token] = static_cast<uint32_t>(id);
        if (static_cast<size_t>(id) >= max_id) {
            max_id = static_cast<size_t>(id) + 1;
        }

        vocab_ptr = skip_ws(vocab_ptr, end);
        if (vocab_ptr < end && *vocab_ptr == ',') {
            vocab_ptr++;
        }
    }

    // Build reverse vocabulary
    id_to_token_.resize(max_id);
    for (const auto& [token, id] : vocab_) {
        if (id < id_to_token_.size()) {
            id_to_token_[id] = token;
        }
    }

    // Parse merges from "model" -> "merges" in their original rank order.
    const char* merges_ptr = find_json_key(model_ptr, end, "merges");
    if (merges_ptr) {
        merges_ptr = skip_ws(merges_ptr, end);
        if (merges_ptr >= end || *merges_ptr != '[') return Status::INVALID_REQUEST;
        merges_ptr = skip_ws(merges_ptr + 1, end);

        decltype(merges_) parsed_merges;
        while (merges_ptr < end && *merges_ptr != ']') {
            std::string t1, t2;
            merges_ptr = parse_merge_rule(merges_ptr, end, t1, t2);
            if (!merges_ptr) return Status::INVALID_REQUEST;
            parsed_merges.emplace_back(t1, t2);

            merges_ptr = skip_ws(merges_ptr, end);
            if (merges_ptr >= end || *merges_ptr == ']') break;
            if (*merges_ptr != ',') return Status::INVALID_REQUEST;
            merges_ptr = skip_ws(merges_ptr + 1, end);
            if (merges_ptr >= end || *merges_ptr == ']') return Status::INVALID_REQUEST;
        }
        if (merges_ptr >= end || *merges_ptr != ']') return Status::INVALID_REQUEST;

        merges_ = std::move(parsed_merges);
        merge_ranks_.clear();
        int rank = 0;
        for (const auto& [t1, t2] : merges_) {
            merge_ranks_[t1 + " " + t2] = rank++;
        }
    }

    // Parse added_tokens
    const char* added_ptr = find_json_key(start, end, "added_tokens");
    if (added_ptr) {
        added_ptr = skip_ws(added_ptr, end);
        if (added_ptr < end && *added_ptr == '[') {
            added_ptr++;

            while (added_ptr < end) {
                added_ptr = skip_ws(added_ptr, end);
                if (added_ptr >= end) break;
                if (*added_ptr == ']') break;

                if (*added_ptr == '{') {
                    // Parse object with "content" and "id"
                    const char* obj_end = added_ptr;
                    int depth = 1;
                    while (obj_end < end && depth > 0) {
                        obj_end++;
                        if (*obj_end == '{')
                            depth++;
                        else if (*obj_end == '}')
                            depth--;
                    }

                    const char* content_ptr = find_json_key(added_ptr, obj_end, "content");
                    const char* id_ptr = find_json_key(added_ptr, obj_end, "id");

                    if (content_ptr && id_ptr) {
                        std::string content;
                        int64_t id;
                        parse_json_string(content_ptr, obj_end, content);
                        parse_json_number(id_ptr, obj_end, id);
                        added_tokens_[content] = static_cast<uint32_t>(id);

                        // Check for special tokens
                        if (content == "<s>" || content == "<|begin_of_text|>") {
                            bos_id_ = static_cast<uint32_t>(id);
                        } else if (content == "</s>" || content == "<|end_of_text|>") {
                            eos_id_ = static_cast<uint32_t>(id);
                        } else if (content == "<pad>") {
                            pad_id_ = static_cast<uint32_t>(id);
                        } else if (content == "<unk>") {
                            unk_id_ = static_cast<uint32_t>(id);
                        }
                    }

                    added_ptr = obj_end + 1;
                }

                added_ptr = skip_ws(added_ptr, end);
                if (added_ptr < end && *added_ptr == ',') {
                    added_ptr++;
                }
            }
        }
    }

    // Try to find special token IDs in vocab if not in added_tokens
    if (vocab_.count("<s>")) bos_id_ = vocab_["<s>"];
    if (vocab_.count("</s>")) eos_id_ = vocab_["</s>"];
    if (vocab_.count("<pad>")) pad_id_ = vocab_["<pad>"];
    if (vocab_.count("<unk>")) unk_id_ = vocab_["<unk>"];

    loaded_ = !vocab_.empty();
    return loaded_ ? Status::OK : Status::INVALID_REQUEST;
}

std::vector<std::string> BPETokenizer::pre_tokenize(const std::string& text) const {
    if (gpt2_split_) return split_gpt2(text);

    std::vector<std::string> tokens;
    std::string current;

    for (size_t i = 0; i < text.size(); i++) {
        char c = text[i];

        // GPT-2 style: space becomes "Ġ" (U+0120)
        if (c == ' ') {
            if (!current.empty()) {
                tokens.push_back(current);
                current.clear();
            }
            // Add space prefix to next word
            current = "\xC4\xA0";  // UTF-8 for Ġ
        } else if (std::ispunct(static_cast<unsigned char>(c))) {
            if (!current.empty()) {
                tokens.push_back(current);
                current.clear();
            }
            tokens.push_back(std::string(1, c));
        } else {
            current += c;
        }
    }

    if (!current.empty()) {
        tokens.push_back(current);
    }

    return tokens;
}

void BPETokenizer::bpe_encode(const std::string& word, std::vector<uint32_t>* tokens) const {
    if (word.empty()) return;

    // A grouped punctuation or space run can be in the vocabulary even
    // when its ranked merges produce multiple tokens.
    auto it = vocab_.find(word);
    if (it != vocab_.end() && (!gpt2_split_ || merge_ranks_.empty())) {
        tokens->push_back(it->second);
        return;
    }

    // Split into characters (UTF-8 aware)
    std::vector<std::string> parts;
    for (size_t i = 0; i < word.size();) {
        size_t char_len = 1;
        unsigned char c = static_cast<unsigned char>(word[i]);
        if ((c & 0x80) == 0)
            char_len = 1;
        else if ((c & 0xE0) == 0xC0)
            char_len = 2;
        else if ((c & 0xF0) == 0xE0)
            char_len = 3;
        else if ((c & 0xF8) == 0xF0)
            char_len = 4;

        parts.push_back(word.substr(i, char_len));
        i += char_len;
    }

    auto rank = [&](const std::string& left, const std::string& right) {
        auto it = merge_ranks_.find(left + " " + right);
        return it == merge_ranks_.end() ? INT_MAX : it->second;
    };

    while (parts.size() > 1) {
        int best = INT_MAX;
        size_t first = 0;
        size_t last = 0;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            int r = rank(parts[i], parts[i + 1]);
            if (r < best) {
                best = r;
                first = last = i;
            } else if (r == best) {
                last = i;
            }
        }
        if (best == INT_MAX) break;
        if (!gpt2_split_ || first == last) {
            parts[first] += parts[first + 1];
            parts.erase(parts.begin() + first + 1);
            continue;
        }

        // Compact all non-overlapping occurrences of the winning pair in one pass.
        // If a merge introduces a higher priority neighbor, reselect before continuing.
        const auto& [left, right] = merges_[best];
        size_t out = first;
        for (size_t i = first; i < parts.size(); ++i) {
            if (out != i) parts[out] = std::move(parts[i]);
            if (i <= last && parts[out] == left && parts[i + 1] == right) {
                parts[out] += parts[++i];
                if (i < last && ((out && rank(parts[out - 1], parts[out]) < best) ||
                                 rank(parts[out], parts[i + 1]) < best)) {
                    last = i;
                }
            }
            ++out;
        }
        parts.resize(out);
    }

    // Convert to token IDs
    for (const auto& part : parts) {
        auto vocab_it = vocab_.find(part);
        if (vocab_it != vocab_.end()) {
            tokens->push_back(vocab_it->second);
        } else {
            tokens->push_back(unk_id_);
        }
    }
}

Status BPETokenizer::encode(const std::string& text, std::vector<uint32_t>* tokens,
                            bool add_special_tokens) const {
    if (!loaded_) return Status::INVALID_STATE;

    tokens->clear();

    if (add_special_tokens) {
        tokens->push_back(bos_id_);
    }

    // Check for added tokens first
    std::string remaining = text;
    for (const auto& [special, id] : added_tokens_) {
        size_t pos = 0;
        while ((pos = remaining.find(special, pos)) != std::string::npos) {
            // Encode text before special token
            if (pos > 0) {
                std::string before = remaining.substr(0, pos);
                auto pre_tokens = pre_tokenize(before);
                for (const auto& pt : pre_tokens) {
                    bpe_encode(pt, tokens);
                }
            }
            tokens->push_back(id);
            remaining = remaining.substr(pos + special.size());
            pos = 0;
        }
    }

    // Encode remaining text
    auto pre_tokens = pre_tokenize(remaining);
    for (const auto& pt : pre_tokens) {
        bpe_encode(pt, tokens);
    }

    return Status::OK;
}

Status BPETokenizer::decode(const std::vector<uint32_t>& tokens, std::string* text,
                            bool skip_special_tokens) const {
    if (!loaded_) return Status::INVALID_STATE;

    text->clear();

    for (uint32_t id : tokens) {
        if (skip_special_tokens) {
            if (id == bos_id_ || id == eos_id_ || id == pad_id_) {
                continue;
            }
        }

        if (id < id_to_token_.size()) {
            std::string token = id_to_token_[id];

            // Convert Ġ back to space
            size_t pos = 0;
            while ((pos = token.find("\xC4\xA0", pos)) != std::string::npos) {
                token.replace(pos, 2, " ");
                pos++;
            }

            *text += token;
        }
    }

    return Status::OK;
}

// ============================================================================
// SentencePieceTokenizer Implementation (Placeholder)
// ============================================================================

Status SentencePieceTokenizer::load(const std::string& path) {
    // TODO: Implement SentencePiece .model loading
    // For now, just check if file exists
    std::ifstream file(path);
    if (!file.is_open()) {
        return Status::INVALID_REQUEST;
    }
    file.close();

    // Set placeholder values (LLaMA defaults)
    bos_id_ = 1;
    eos_id_ = 2;
    pad_id_ = 0;
    unk_id_ = 0;
    vocab_size_ = 32000;
    loaded_ = true;

    return Status::OK;
}

Status SentencePieceTokenizer::encode(const std::string& text, std::vector<uint32_t>* tokens,
                                      bool add_special_tokens) const {
    if (!loaded_) return Status::INVALID_STATE;

    tokens->clear();

    if (add_special_tokens) {
        tokens->push_back(bos_id_);
    }

    // Placeholder: simple byte encoding
    for (unsigned char c : text) {
        // Map bytes to token range [3, 258]
        tokens->push_back(static_cast<uint32_t>(c) + 3);
    }

    return Status::OK;
}

Status SentencePieceTokenizer::decode(const std::vector<uint32_t>& tokens, std::string* text,
                                      bool skip_special_tokens) const {
    if (!loaded_) return Status::INVALID_STATE;

    text->clear();

    for (uint32_t id : tokens) {
        if (skip_special_tokens && (id == bos_id_ || id == eos_id_ || id == pad_id_)) {
            continue;
        }

        // Placeholder: reverse byte encoding
        if (id >= 3 && id <= 258) {
            *text += static_cast<char>(id - 3);
        }
    }

    return Status::OK;
}

// ============================================================================
// Factory Function
// ============================================================================

std::unique_ptr<Tokenizer> create_tokenizer(const std::string& path) {
    // Determine tokenizer type from file extension
    if (path.size() >= 5 && path.substr(path.size() - 5) == ".json") {
        auto tokenizer = std::make_unique<BPETokenizer>();
        if (tokenizer->load(path) == Status::OK) {
            return tokenizer;
        }
    } else if (path.size() >= 6 && path.substr(path.size() - 6) == ".model") {
        auto tokenizer = std::make_unique<SentencePieceTokenizer>();
        if (tokenizer->load(path) == Status::OK) {
            return tokenizer;
        }
    }

    // Try both types
    auto bpe = std::make_unique<BPETokenizer>();
    if (bpe->load(path) == Status::OK) {
        return bpe;
    }

    auto sp = std::make_unique<SentencePieceTokenizer>();
    if (sp->load(path) == Status::OK) {
        return sp;
    }

    return nullptr;
}

}  // namespace gpuabi
