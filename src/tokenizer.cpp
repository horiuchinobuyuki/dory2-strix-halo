#include "d2s/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace d2s {

namespace {

// -----------------------------------------------------------------------------
// UTF-8 decoding & Unicode General Category classification for Tekken regex
// -----------------------------------------------------------------------------

struct CodepointSpan {
    uint32_t cp;
    size_t byte_start;
    size_t byte_end;
};

static std::vector<CodepointSpan> decode_utf8(std::string_view s) {
    std::vector<CodepointSpan> out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        size_t start = i;
        unsigned char b0 = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0xFFFD;
        if (b0 < 0x80) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            if ((b1 & 0xC0) == 0x80) {
                cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F);
                i += 2;
            } else {
                i += 1;
            }
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
                i += 3;
            } else {
                i += 1;
            }
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
                i += 4;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
        out.push_back(CodepointSpan{cp, start, i});
    }
    return out;
}

static void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

enum CharCat : uint8_t {
    CAT_OTHER = 0,
    CAT_LU_LT, // Uppercase or Titlecase letter (\p{Lu}, \p{Lt})
    CAT_LL,    // Lowercase letter (\p{Ll})
    CAT_LM_LO, // Modifier or Other letter (\p{Lm}, \p{Lo})
    CAT_M,     // Mark (\p{M})
    CAT_N,     // Number (\p{N})
    CAT_WS,    // Whitespace (\s)
};

static CharCat classify_cp(uint32_t cp) {
    // Fast path ASCII
    if (cp < 0x80) {
        if (cp >= 'A' && cp <= 'Z') return CAT_LU_LT;
        if (cp >= 'a' && cp <= 'z') return CAT_LL;
        if (cp >= '0' && cp <= '9') return CAT_N;
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return CAT_WS;
        return CAT_OTHER;
    }
    // Unicode Whitespace (\s)
    if (cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 ||
        (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000) {
        return CAT_WS;
    }
    // Combining marks (\p{M})
    if ((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
        (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
        (cp >= 0xFE00 && cp <= 0xFE0F) || (cp >= 0xFE20 && cp <= 0xFE2F) ||
        cp == 0x3099 || cp == 0x309A) {
        return CAT_M;
    }
    // Latin-1 Supplement
    if (cp <= 0x00FF) {
        if (cp == 0x00AA || cp == 0x00BA) return CAT_LM_LO;
        if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE)) return CAT_N;
        if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) return CAT_LU_LT;
        if ((cp >= 0x00DF && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x00FF)) return CAT_LL;
        return CAT_OTHER;
    }
    // Latin Extended-A/B (alternating upper/lower in most ranges)
    if (cp >= 0x0100 && cp <= 0x017F) {
        if (cp == 0x0138 || cp == 0x0149 || cp == 0x017F) return CAT_LL;
        if (cp == 0x0178) return CAT_LU_LT;
        if (cp <= 0x0137) return (cp % 2 == 0) ? CAT_LU_LT : CAT_LL;
        if (cp <= 0x0148) return (cp % 2 == 1) ? CAT_LU_LT : CAT_LL;
        if (cp <= 0x0177) return (cp % 2 == 0) ? CAT_LU_LT : CAT_LL;
        return (cp % 2 == 1) ? CAT_LU_LT : CAT_LL;
    }
    if (cp >= 0x0180 && cp <= 0x024F) {
        // Approximate Extended-B uppercase vs lowercase
        if ((cp >= 0x01C4 && cp <= 0x01CC) && (cp % 3 != 0)) return CAT_LU_LT;
        if (cp >= 0x01CD && cp <= 0x01DC) return (cp % 2 == 1) ? CAT_LU_LT : CAT_LL;
        if (cp >= 0x01DE && cp <= 0x01EF) return (cp % 2 == 0) ? CAT_LU_LT : CAT_LL;
        return CAT_LL;
    }
    // Greek & Coptic
    if (cp >= 0x0370 && cp <= 0x03FF) {
        if ((cp >= 0x0386 && cp <= 0x038A) || cp == 0x038C || (cp >= 0x038E && cp <= 0x038F) ||
            (cp >= 0x0391 && cp <= 0x03A1) || (cp >= 0x03A3 && cp <= 0x03AB)) return CAT_LU_LT;
        if ((cp >= 0x03AC && cp <= 0x03CE) || (cp >= 0x03D0 && cp <= 0x03FF)) return CAT_LL;
        return CAT_OTHER;
    }
    // Cyrillic
    if (cp >= 0x0400 && cp <= 0x04FF) {
        if (cp <= 0x042F) return CAT_LU_LT;
        if (cp <= 0x045F) return CAT_LL;
        if (cp >= 0x0460 && cp <= 0x0481) return (cp % 2 == 0) ? CAT_LU_LT : CAT_LL;
        if (cp >= 0x048A && cp <= 0x04BF) return (cp % 2 == 0) ? CAT_LU_LT : CAT_LL;
        if (cp >= 0x04C0 && cp <= 0x04FF) return (cp % 2 == 0) ? CAT_LU_LT : CAT_LL;
        return CAT_OTHER;
    }
    // Arabic / Hebrew / Devanagari / Thai
    if ((cp >= 0x05D0 && cp <= 0x05EA) || (cp >= 0x0620 && cp <= 0x064A) ||
        (cp >= 0x066E && cp <= 0x06D3) || (cp >= 0x0904 && cp <= 0x0939) ||
        (cp >= 0x0E01 && cp <= 0x0E30)) {
        return CAT_LM_LO;
    }
    if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9) ||
        (cp >= 0xFF10 && cp <= 0xFF19)) {
        return CAT_N;
    }
    // Japanese Hiragana / Katakana / Iteration marks / Prolonged sound mark
    if (cp == 0x3005 || cp == 0x3006 || cp == 0x3031 || cp == 0x3032 || cp == 0x303B ||
        cp == 0x303C || cp == 0x30FC || cp == 0x309D || cp == 0x309E || cp == 0x30FD || cp == 0x30FE) {
        return CAT_LM_LO;
    }
    if ((cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30A1 && cp <= 0x30FA) ||
        (cp >= 0x31F0 && cp <= 0x31FF) || (cp >= 0xFF66 && cp <= 0xFF9F)) {
        return CAT_LM_LO;
    }
    // CJK Unified Ideographs & Extensions & Hangul
    if ((cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0x20000 && cp <= 0x2CEAF)) {
        return CAT_LM_LO;
    }
    // Fullwidth Latin letters
    if (cp >= 0xFF21 && cp <= 0xFF3A) return CAT_LU_LT;
    if (cp >= 0xFF41 && cp <= 0xFF5A) return CAT_LL;
    return CAT_OTHER;
}

static inline bool is_letter(CharCat c) {
    return c == CAT_LU_LT || c == CAT_LL || c == CAT_LM_LO;
}
static inline bool is_ulmo(CharCat c) { // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    return c == CAT_LU_LT || c == CAT_LM_LO || c == CAT_M;
}
static inline bool is_llmo(CharCat c) { // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    return c == CAT_LL || c == CAT_LM_LO || c == CAT_M;
}
static inline bool is_cr_lf(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

// Match Branch 1 body: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// Returns end index > p if matched, else p.
static size_t match_branch1_body(const std::vector<CharCat>& cats, size_t p) {
    const size_t n = cats.size();
    size_t i = p;
    size_t last_llmo = p;
    while (i < n && is_ulmo(cats[i])) {
        if (is_llmo(cats[i])) last_llmo = i + 1;
        ++i;
    }
    size_t j = i;
    while (j < n && is_llmo(cats[j])) {
        ++j;
    }
    if (j > i) return j;
    if (last_llmo > p) return last_llmo;
    return p;
}

// Match Branch 2 body: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
static size_t match_branch2_body(const std::vector<CharCat>& cats, size_t p) {
    const size_t n = cats.size();
    size_t i = p;
    while (i < n && is_ulmo(cats[i])) ++i;
    if (i == p) return p;
    size_t j = i;
    while (j < n && is_llmo(cats[j])) ++j;
    return j;
}

static std::vector<std::pair<size_t, size_t>> pretokenize_tekken(std::string_view text) {
    std::vector<std::pair<size_t, size_t>> spans;
    if (text.empty()) return spans;

    auto cps = decode_utf8(text);
    const size_t n = cps.size();
    std::vector<CharCat> cats(n);
    for (size_t i = 0; i < n; ++i) cats[i] = classify_cp(cps[i].cp);

    size_t pos = 0;
    while (pos < n) {
        size_t next = pos;

        // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        {
            bool can_prefix = !is_cr_lf(cps[pos].cp) && !is_letter(cats[pos]) && cats[pos] != CAT_N;
            if (can_prefix && pos + 1 < n) {
                size_t e = match_branch1_body(cats, pos + 1);
                if (e > pos + 1) next = e;
            }
            if (next == pos) {
                size_t e = match_branch1_body(cats, pos);
                if (e > pos) next = e;
            }
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        if (next == pos) {
            bool can_prefix = !is_cr_lf(cps[pos].cp) && !is_letter(cats[pos]) && cats[pos] != CAT_N;
            if (can_prefix && pos + 1 < n) {
                size_t e = match_branch2_body(cats, pos + 1);
                if (e > pos + 1) next = e;
            }
            if (next == pos) {
                size_t e = match_branch2_body(cats, pos);
                if (e > pos) next = e;
            }
        }

        // Branch 3: \p{N} (single digit/number)
        if (next == pos && cats[pos] == CAT_N) {
            next = pos + 1;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if (next == pos) {
            size_t p = pos;
            if (cps[p].cp == ' ') ++p;
            size_t q = p;
            while (q < n && cats[q] != CAT_WS && !is_letter(cats[q]) && cats[q] != CAT_N) {
                ++q;
            }
            if (q > p) {
                while (q < n && (cps[q].cp == '\r' || cps[q].cp == '\n' || cps[q].cp == '/')) {
                    ++q;
                }
                next = q;
            }
        }

        // Branch 5: \s*[\r\n]+
        if (next == pos) {
            size_t q = pos;
            size_t last_nl = pos;
            while (q < n && cats[q] == CAT_WS) {
                if (is_cr_lf(cps[q].cp)) last_nl = q + 1;
                ++q;
            }
            if (last_nl > pos) next = last_nl;
        }

        // Branch 6: \s+(?!\S)
        // Branch 7: \s+
        if (next == pos && cats[pos] == CAT_WS) {
            size_t q = pos;
            while (q < n && cats[q] == CAT_WS) ++q;
            if (q < n && (q - pos) > 1) {
                next = q - 1; // Branch 6
            } else {
                next = q;     // Branch 6 (at EOF) or Branch 7 (single space before non-ws)
            }
        }

        if (next == pos) next = pos + 1; // safety fallback
        spans.emplace_back(cps[pos].byte_start, cps[next - 1].byte_end);
        pos = next;
    }
    return spans;
}

// -----------------------------------------------------------------------------
// Fast streaming JSON scanner for 17 MB tokenizer.json (avoids 1M-node AST)
// -----------------------------------------------------------------------------

class FastJsonScanner {
public:
    explicit FastJsonScanner(std::string_view src) : src_(src) {}

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() const { return pos_ < src_.size() ? src_[pos_] : '\0'; }
    char get() { return pos_ < src_.size() ? src_[pos_++] : '\0'; }
    bool eof() const { return pos_ >= src_.size(); }

    void expect(char c) {
        skip_ws();
        if (get() != c) throw std::runtime_error(std::string("tokenizer.json: expected '") + c + "'");
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size()) throw std::runtime_error("tokenizer.json: truncated \\u");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("tokenizer.json: invalid hex");
        }
        return v;
    }

    std::string parse_string() {
        skip_ws();
        if (get() != '"') throw std::runtime_error("tokenizer.json: expected string");
        std::string out;
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("tokenizer.json: truncated escape");
                char e = src_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF &&
                            pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            size_t saved = pos_;
                            pos_ += 2;
                            uint32_t low = parse_hex4();
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            } else {
                                pos_ = saved;
                                cp = 0xFFFD;
                            }
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("tokenizer.json: unterminated string");
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (peek() == '-') { neg = true; ++pos_; }
        int64_t v = 0;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            v = v * 10 + (src_[pos_++] - '0');
        }
        return neg ? -v : v;
    }

    bool parse_bool() {
        skip_ws();
        if (src_.substr(pos_, 4) == "true") { pos_ += 4; return true; }
        if (src_.substr(pos_, 5) == "false") { pos_ += 5; return false; }
        throw std::runtime_error("tokenizer.json: expected bool");
    }

    void skip_value() {
        skip_ws();
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++pos_;
            skip_ws();
            if (peek() == '}') { ++pos_; return; }
            while (!eof()) {
                (void)parse_string();
                expect(':');
                skip_value();
                skip_ws();
                char sep = get();
                if (sep == '}') return;
                if (sep != ',') throw std::runtime_error("tokenizer.json: expected ',' or '}'");
            }
        } else if (c == '[') {
            ++pos_;
            skip_ws();
            if (peek() == ']') { ++pos_; return; }
            while (!eof()) {
                skip_value();
                skip_ws();
                char sep = get();
                if (sep == ']') return;
                if (sep != ',') throw std::runtime_error("tokenizer.json: expected ',' or ']'");
            }
        } else if (c == 't') {
            pos_ += 4;
        } else if (c == 'f') {
            pos_ += 5;
        } else if (c == 'n') {
            pos_ += 4;
        } else {
            while (pos_ < src_.size() &&
                   (src_[pos_] == '-' || src_[pos_] == '+' || src_[pos_] == '.' ||
                    src_[pos_] == 'e' || src_[pos_] == 'E' ||
                    (src_[pos_] >= '0' && src_[pos_] <= '9'))) {
                ++pos_;
            }
        }
    }

private:
    std::string_view src_;
    size_t pos_ = 0;
};

static std::string trim_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

} // namespace

// -----------------------------------------------------------------------------
// Tokenizer implementation
// -----------------------------------------------------------------------------

void Tokenizer::build_byte_tables() {
    cp_to_byte_.clear();
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : next_cp++;
        byte_to_utf8_[b].clear();
        append_utf8_cp(byte_to_utf8_[b], cp);
        cp_to_byte_[cp] = static_cast<uint8_t>(b);
        byte_to_token_id_[b] = -1;
    }
}

void Tokenizer::load_mock_byte_tokenizer() {
    mock_mode_ = true;
    build_byte_tables();
    id_to_piece_.assign(512, "");
    is_special_.assign(512, 0);
    is_added_.assign(512, 0);
    piece_to_id_.clear();
    added_tokens_.clear();
    bpe_table_.clear();
    bpe_mask_ = 0;

    bos_id_ = 1;
    eos_id_ = 11;
    pad_id_ = 11;
    im_start_id_ = 10;
    im_end_id_ = 11;
    think_start_id_ = 12;
    think_end_id_ = 13;

    auto reg = [&](int32_t id, const std::string& tok, bool special) {
        id_to_piece_[id] = tok;
        is_special_[id] = special ? 1 : 0;
        is_added_[id] = 1;
        piece_to_id_[tok] = id;
        added_tokens_.emplace_back(tok, id);
    };
    reg(0, "<unk>", true);
    reg(1, "<s>", true);
    reg(2, "</s>", true);
    reg(10, "<|im_start|>", true);
    reg(11, "<|im_end|>", true);
    reg(12, "<think>", false);
    reg(13, "</think>", false);
    for (int b = 0; b < 256; ++b) {
        id_to_piece_[256 + b] = byte_to_utf8_[b];
        piece_to_id_[byte_to_utf8_[b]] = 256 + b;
        byte_to_token_id_[b] = 256 + b;
    }
    build_added_trie();
}

void Tokenizer::load_from_dir(const std::string& model_dir) {
    fs::path p = fs::path(model_dir) / "tokenizer.json";
    load_hf_json(p.string());
}

void Tokenizer::load_hf_json(const std::string& tokenizer_json_path) {
    mock_mode_ = false;
    build_byte_tables();

    std::ifstream ifs(tokenizer_json_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Tokenizer: failed to open " + tokenizer_json_path);
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    id_to_piece_.clear();
    is_special_.clear();
    is_added_.clear();
    piece_to_id_.clear();
    added_tokens_.clear();
    bpe_table_.clear();
    bpe_mask_ = 0;

    struct AddedRec {
        int32_t id = -1;
        std::string content;
        bool special = false;
    };
    std::vector<AddedRec> added_recs;
    std::vector<std::pair<std::string, std::string>> merges_raw;
    merges_raw.reserve(280000);

    FastJsonScanner sc(content);
    sc.expect('{');
    sc.skip_ws();
    if (sc.peek() != '}') {
        while (!sc.eof()) {
            std::string key = sc.parse_string();
            sc.expect(':');
            if (key == "added_tokens") {
                sc.expect('[');
                sc.skip_ws();
                if (sc.peek() != ']') {
                    while (!sc.eof()) {
                        sc.expect('{');
                        AddedRec rec;
                        sc.skip_ws();
                        if (sc.peek() != '}') {
                            while (!sc.eof()) {
                                std::string ak = sc.parse_string();
                                sc.expect(':');
                                if (ak == "id") rec.id = static_cast<int32_t>(sc.parse_int());
                                else if (ak == "content") rec.content = sc.parse_string();
                                else if (ak == "special") rec.special = sc.parse_bool();
                                else sc.skip_value();
                                sc.skip_ws();
                                char sep = sc.get();
                                if (sep == '}') break;
                                if (sep != ',') throw std::runtime_error("tokenizer.json: bad added_token");
                            }
                        } else {
                            sc.get();
                        }
                        if (rec.id >= 0 && !rec.content.empty()) added_recs.push_back(std::move(rec));
                        sc.skip_ws();
                        char sep = sc.get();
                        if (sep == ']') break;
                        if (sep != ',') throw std::runtime_error("tokenizer.json: bad added_tokens array");
                    }
                } else {
                    sc.get();
                }
            } else if (key == "model") {
                sc.expect('{');
                sc.skip_ws();
                if (sc.peek() != '}') {
                    while (!sc.eof()) {
                        std::string mk = sc.parse_string();
                        sc.expect(':');
                        if (mk == "vocab") {
                            sc.expect('{');
                            sc.skip_ws();
                            piece_to_id_.reserve(140000);
                            id_to_piece_.reserve(140000);
                            if (sc.peek() != '}') {
                                while (!sc.eof()) {
                                    std::string tok = sc.parse_string();
                                    sc.expect(':');
                                    int32_t id = static_cast<int32_t>(sc.parse_int());
                                    if (id >= 0) {
                                        if (static_cast<size_t>(id) >= id_to_piece_.size()) {
                                            id_to_piece_.resize(static_cast<size_t>(id) + 1);
                                        }
                                        piece_to_id_[tok] = id;
                                        id_to_piece_[static_cast<size_t>(id)] = std::move(tok);
                                    }
                                    sc.skip_ws();
                                    char sep = sc.get();
                                    if (sep == '}') break;
                                    if (sep != ',') throw std::runtime_error("tokenizer.json: bad vocab");
                                }
                            } else {
                                sc.get();
                            }
                        } else if (mk == "merges") {
                            sc.expect('[');
                            sc.skip_ws();
                            if (sc.peek() != ']') {
                                while (!sc.eof()) {
                                    sc.skip_ws();
                                    if (sc.peek() == '[') {
                                        sc.get();
                                        std::string l = sc.parse_string();
                                        sc.expect(',');
                                        std::string r = sc.parse_string();
                                        sc.expect(']');
                                        merges_raw.emplace_back(std::move(l), std::move(r));
                                    } else {
                                        std::string s = sc.parse_string();
                                        auto sp = s.find(' ');
                                        if (sp != std::string::npos) {
                                            merges_raw.emplace_back(s.substr(0, sp), s.substr(sp + 1));
                                        }
                                    }
                                    sc.skip_ws();
                                    char sep = sc.get();
                                    if (sep == ']') break;
                                    if (sep != ',') throw std::runtime_error("tokenizer.json: bad merges");
                                }
                            } else {
                                sc.get();
                            }
                        } else {
                            sc.skip_value();
                        }
                        sc.skip_ws();
                        char sep = sc.get();
                        if (sep == '}') break;
                        if (sep != ',') throw std::runtime_error("tokenizer.json: bad model");
                    }
                } else {
                    sc.get();
                }
            } else {
                sc.skip_value();
            }
            sc.skip_ws();
            char sep = sc.get();
            if (sep == '}') break;
            if (sep != ',') throw std::runtime_error("tokenizer.json: bad root");
        }
    }

    for (const auto& rec : added_recs) {
        if (static_cast<size_t>(rec.id) >= id_to_piece_.size()) {
            id_to_piece_.resize(static_cast<size_t>(rec.id) + 1);
        }
        id_to_piece_[static_cast<size_t>(rec.id)] = rec.content;
        piece_to_id_[rec.content] = rec.id;
    }

    is_special_.assign(id_to_piece_.size(), 0);
    is_added_.assign(id_to_piece_.size(), 0);
    for (const auto& rec : added_recs) {
        is_added_[static_cast<size_t>(rec.id)] = 1;
        if (rec.special) is_special_[static_cast<size_t>(rec.id)] = 1;
        added_tokens_.emplace_back(rec.content, rec.id);
        if (rec.content == "<s>") bos_id_ = rec.id;
        else if (rec.content == "<|im_start|>") im_start_id_ = rec.id;
        else if (rec.content == "<|im_end|>") { eos_id_ = rec.id; pad_id_ = rec.id; im_end_id_ = rec.id; }
        else if (rec.content == "<think>") think_start_id_ = rec.id;
        else if (rec.content == "</think>") think_end_id_ = rec.id;
    }

    for (int b = 0; b < 256; ++b) {
        auto it = piece_to_id_.find(byte_to_utf8_[b]);
        byte_to_token_id_[b] = (it != piece_to_id_.end()) ? it->second : -1;
    }

    // Build flat open-addressed BPE merge rank table
    if (!merges_raw.empty()) {
        size_t cap = 1024;
        while (cap < merges_raw.size() * 2) cap <<= 1;
        bpe_table_.assign(cap, BpeEntry{});
        bpe_mask_ = static_cast<uint32_t>(cap - 1);

        for (size_t rank = 0; rank < merges_raw.size(); ++rank) {
            const auto& [left, right] = merges_raw[rank];
            auto it_l = piece_to_id_.find(left);
            auto it_r = piece_to_id_.find(right);
            if (it_l == piece_to_id_.end() || it_r == piece_to_id_.end()) continue;
            auto it_m = piece_to_id_.find(left + right);
            if (it_m == piece_to_id_.end()) continue;

            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_l->second)) << 32) |
                           static_cast<uint32_t>(it_r->second);
            uint64_t h = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9ULL;
            uint32_t idx = static_cast<uint32_t>(h ^ (h >> 31)) & bpe_mask_;
            while (bpe_table_[idx].key != UINT64_MAX && bpe_table_[idx].key != key) {
                idx = (idx + 1) & bpe_mask_;
            }
            if (bpe_table_[idx].key == UINT64_MAX) {
                bpe_table_[idx] = BpeEntry{key, static_cast<uint32_t>(rank), it_m->second};
            }
        }
    }

    build_added_trie();
}

void Tokenizer::build_added_trie() {
    struct BuildNode {
        int32_t token_id = -1;
        std::vector<std::pair<uint8_t, int32_t>> children;
    };
    std::vector<BuildNode> bnodes(1);
    for (const auto& [tok, id] : added_tokens_) {
        if (tok.empty()) continue;
        int32_t cur = 0;
        for (unsigned char c : tok) {
            int32_t nxt = -1;
            for (const auto& [ec, idx] : bnodes[cur].children) {
                if (ec == c) { nxt = idx; break; }
            }
            if (nxt < 0) {
                nxt = static_cast<int32_t>(bnodes.size());
                bnodes[cur].children.emplace_back(c, nxt);
                bnodes.emplace_back();
            }
            cur = nxt;
        }
        bnodes[cur].token_id = id;
    }

    added_nodes_.resize(bnodes.size());
    added_edges_.clear();
    for (int i = 0; i < 256; ++i) added_root_next_[i] = -1;

    for (size_t ni = 0; ni < bnodes.size(); ++ni) {
        auto& ch = bnodes[ni].children;
        std::sort(ch.begin(), ch.end());
        added_nodes_[ni].token_id = bnodes[ni].token_id;
        added_nodes_[ni].edge_begin = static_cast<uint32_t>(added_edges_.size());
        for (const auto& [ec, idx] : ch) {
            added_edges_.push_back(AddedTrieEdge{ec, idx});
            if (ni == 0) added_root_next_[ec] = idx;
        }
        added_nodes_[ni].edge_end = static_cast<uint32_t>(added_edges_.size());
    }
}

bool Tokenizer::bpe_lookup(int32_t left, int32_t right, uint32_t& out_rank, int32_t& out_merged) const {
    if (bpe_table_.empty()) return false;
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
                   static_cast<uint32_t>(right);
    uint64_t h = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9ULL;
    uint32_t idx = static_cast<uint32_t>(h ^ (h >> 31)) & bpe_mask_;
    while (bpe_table_[idx].key != UINT64_MAX) {
        if (bpe_table_[idx].key == key) {
            out_rank = bpe_table_[idx].rank;
            out_merged = bpe_table_[idx].merged_id;
            return true;
        }
        idx = (idx + 1) & bpe_mask_;
    }
    return false;
}

void Tokenizer::bpe_encode_piece(std::string_view raw_bytes, std::vector<int32_t>& out) const {
    if (raw_bytes.empty()) return;

    // Fast path: check if entire ByteLevel-mapped piece is directly in vocab (only valid when
    // no BPE merge could split it differently? Actually in BPE, a single-byte piece is always exact;
    // multi-byte pieces must follow merge ranks!)
    const size_t n = raw_bytes.size();
    if (n == 1) {
        int32_t id = byte_to_token_id_[static_cast<unsigned char>(raw_bytes[0])];
        if (id >= 0) out.push_back(id);
        return;
    }

    struct Node {
        int32_t id;
        int32_t prev;
        int32_t next;
        bool alive;
    };
    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i) {
        int32_t tid = byte_to_token_id_[static_cast<unsigned char>(raw_bytes[i])];
        nodes[i] = Node{
            tid >= 0 ? tid : 0,
            i > 0 ? static_cast<int32_t>(i - 1) : -1,
            (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1,
            true
        };
    }

    struct Cand {
        uint32_t rank;
        int32_t left;
        int32_t right;
        int32_t merged_id;
        bool operator>(const Cand& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

    auto try_push = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) return;
        uint32_t rank = 0;
        int32_t merged = -1;
        if (bpe_lookup(nodes[l].id, nodes[r].id, rank, merged)) {
            pq.push(Cand{rank, l, r, merged});
        }
    };

    for (size_t i = 0; i + 1 < n; ++i) {
        try_push(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
    }

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        if (!nodes[c.left].alive || !nodes[c.right].alive || nodes[c.left].next != c.right) {
            continue;
        }
        // Re-verify pair still matches (in case left was already merged into something else)
        uint32_t cur_rank = 0;
        int32_t cur_merged = -1;
        if (!bpe_lookup(nodes[c.left].id, nodes[c.right].id, cur_rank, cur_merged) ||
            cur_rank != c.rank) {
            continue;
        }
        nodes[c.left].id = cur_merged;
        int32_t rr = nodes[c.right].next;
        nodes[c.left].next = rr;
        if (rr >= 0) nodes[rr].prev = c.left;
        nodes[c.right].alive = false;

        try_push(nodes[c.left].prev, c.left);
        try_push(c.left, rr);
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        if (nodes[cur].alive) out.push_back(nodes[cur].id);
    }
}

void Tokenizer::encode_segment(std::string_view seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    auto spans = pretokenize_tekken(seg);
    for (const auto& [b, e] : spans) {
        bpe_encode_piece(seg.substr(b, e - b), out);
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);
    if (text.empty()) return out;

    const size_t n = text.size();
    size_t seg_start = 0;
    size_t pos = 0;

    while (pos < n) {
        int32_t cur = added_root_next_[static_cast<unsigned char>(text[pos])];
        int32_t best_id = -1;
        size_t best_end = pos;
        if (cur >= 0) {
            size_t j = pos + 1;
            if (added_nodes_[cur].token_id >= 0) {
                best_id = added_nodes_[cur].token_id;
                best_end = j;
            }
            while (j < n) {
                uint8_t ch = static_cast<unsigned char>(text[j]);
                uint32_t lo = added_nodes_[cur].edge_begin;
                uint32_t hi = added_nodes_[cur].edge_end;
                int32_t nxt = -1;
                while (lo < hi) {
                    uint32_t mid = lo + (hi - lo) / 2;
                    if (added_edges_[mid].ch == ch) { nxt = added_edges_[mid].child; break; }
                    if (added_edges_[mid].ch < ch) lo = mid + 1;
                    else hi = mid;
                }
                if (nxt < 0) break;
                cur = nxt;
                ++j;
                if (added_nodes_[cur].token_id >= 0) {
                    best_id = added_nodes_[cur].token_id;
                    best_end = j;
                }
            }
        }
        if (best_id >= 0) {
            if (pos > seg_start) {
                encode_segment(text.substr(seg_start, pos - seg_start), out);
            }
            out.push_back(best_id);
            pos = best_end;
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (seg_start < n) {
        encode_segment(text.substr(seg_start, n - seg_start), out);
    }
    return out;
}

bool Tokenizer::is_special(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= is_special_.size()) return false;
    return is_special_[static_cast<size_t>(id)] != 0;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return "";
    if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) return "";
    const std::string& piece = id_to_piece_[static_cast<size_t>(id)];
    if (is_added_[static_cast<size_t>(id)]) return piece;

    std::string out;
    out.reserve(piece.size());
    auto cps = decode_utf8(piece);
    for (const auto& cs : cps) {
        auto it = cp_to_byte_.find(cs.cp);
        if (it != cp_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(piece.data() + cs.byte_start, cs.byte_end - cs.byte_start);
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        out += decode_token(id, skip_special_tokens);
    }
    return out;
}

// Exact match to NVIDIA-Nemotron-Labs-Dory2.0-4B chat_template.jinja
std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                           const ChatTemplateOptions& opts) {
    std::string system_message;
    size_t start_idx = 0;
    if (!messages.empty() && messages[0].role == "system") {
        system_message = messages[0].content;
        start_idx = 1;
    }

    int last_user_idx = -1;
    for (size_t i = start_idx; i < messages.size(); ++i) {
        if (messages[i].role == "user") {
            last_user_idx = static_cast<int>(i - start_idx);
        }
    }

    std::string out;
    out.reserve(1024);

    // System header is always emitted (system_message is always defined in chat_template.jinja)
    out += "<|im_start|>system\n";
    out += system_message;

    if (!opts.tools.empty()) {
        if (!system_message.empty()) out += "\n\n";
        out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        auto format_str_array = [](const std::vector<std::string>& vals) {
            std::string s = "[";
            for (size_t i = 0; i < vals.size(); ++i) {
                if (i > 0) s += ", ";
                s.push_back('"');
                for (char c : vals[i]) {
                    if (c == '"' || c == '\\') s.push_back('\\');
                    s.push_back(c);
                }
                s.push_back('"');
            }
            s.push_back(']');
            return s;
        };
        for (const auto& tool : opts.tools) {
            out += "\n<function>\n<name>" + tool.name + "</name>";
            if (!tool.description.empty()) {
                out += "\n<description>" + trim_ws(tool.description) + "</description>";
            }
            out += "\n<parameters>";
            for (const auto& param : tool.parameters) {
                out += "\n<parameter>";
                out += "\n<name>" + param.name + "</name>";
                if (!param.type.empty()) {
                    out += "\n<type>" + param.type + "</type>";
                }
                if (!param.description.empty()) {
                    out += "\n<description>" + trim_ws(param.description) + "</description>";
                }
                if (!param.enum_values.empty()) {
                    out += "\n<enum>" + format_str_array(param.enum_values) + "</enum>";
                }
                for (const auto& [ek, ev] : param.extra_keys) {
                    out += "\n<" + ek + ">" + ev + "</" + ek + ">";
                }
                out += "\n</parameter>";
            }
            for (const auto& [ek, ev] : tool.extra_param_keys) {
                out += "\n<" + ek + ">" + ev + "</" + ek + ">";
            }
            if (!tool.required.empty()) {
                out += "\n<required>" + format_str_array(tool.required) + "</required>";
            }
            out += "\n</parameters>";
            for (const auto& [ek, ev] : tool.extra_tool_keys) {
                out += "\n<" + ek + ">" + ev + "</" + ek + ">";
            }
            out += "\n</function>";
        }
        out += "\n</tools>";
        out += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
               "<tool_call>\n"
               "<function=example_function_name>\n"
               "<parameter=example_parameter_1>\n"
               "value_1\n"
               "</parameter>\n"
               "<parameter=example_parameter_2>\n"
               "This is the value for the second parameter\n"
               "that can span\n"
               "multiple lines\n"
               "</parameter>\n"
               "</function>\n"
               "</tool_call>\n\n"
               "<IMPORTANT>\n"
               "Reminder:\n"
               "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n"
               "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
               "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
               "</IMPORTANT>";
    }

    out += "<|im_end|>\n";

    const size_t loop_len = messages.size() - start_idx;
    for (size_t li = 0; li < loop_len; ++li) {
        const auto& m = messages[start_idx + li];
        if (m.role == "assistant") {
            std::string content;
            if (!trim_ws(m.reasoning_content).empty()) {
                content = "<think>\n" + m.reasoning_content + "</think>" + m.content;
            } else {
                content = m.content;
                if (content.find("<think>") == std::string::npos &&
                    content.find("</think>") == std::string::npos) {
                    content = "<think></think>" + content;
                }
            }

            bool is_old_turn = opts.truncate_history_thinking &&
                               static_cast<int>(li) < last_user_idx;

            if (!m.tool_calls.empty()) {
                out += "<|im_start|>assistant\n";
                if (!trim_ws(content).empty()) {
                    if (!is_old_turn) {
                        out += trim_ws(content) + "\n";
                    } else {
                        std::string c = content;
                        auto close_pos = c.rfind("</think>");
                        if (close_pos != std::string::npos) {
                            c = c.substr(close_pos + 8);
                        } else {
                            auto open_pos = c.find("<think>");
                            if (open_pos != std::string::npos) {
                                c = c.substr(0, open_pos);
                            }
                        }
                        c = "<think></think>" + c;
                        if (!c.empty()) out += c + "\n";
                    }
                } else {
                    out += "<think></think>";
                }
                for (const auto& tc : m.tool_calls) {
                    out += "<tool_call>\n<function=" + tc.name + ">\n";
                    for (const auto& [ak, av] : tc.arguments) {
                        out += "<parameter=" + ak + ">\n" + av + "\n</parameter>\n";
                    }
                    out += "</function>\n</tool_call>\n";
                }
                out += "<|im_end|>\n";
            } else {
                if (!is_old_turn) {
                    out += "<|im_start|>assistant\n" + trim_ws(content) + "<|im_end|>\n";
                } else {
                    std::string c = content;
                    if (c.find("<think>") != std::string::npos &&
                        c.find("</think>") != std::string::npos) {
                        auto close_pos = c.rfind("</think>");
                        c = "<think></think>" + c.substr(close_pos + 8);
                    }
                    c = trim_ws(c);
                    if (!c.empty()) {
                        out += "<|im_start|>assistant\n" + c + "<|im_end|>\n";
                    } else {
                        out += "<|im_start|>assistant\n<|im_end|>\n";
                    }
                }
            }
        } else if (m.role == "user" || m.role == "system") {
            out += "<|im_start|>" + m.role + "\n";
            if (m.role == "user" && static_cast<int>(li) == last_user_idx && opts.medium_effort) {
                out += m.content + "\n\n{reasoning effort: efficient}";
            } else {
                out += m.content;
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (li > 0 && messages[start_idx + li - 1].role != "tool") {
                out += "<|im_start|>user\n";
            }
            out += "<tool_response>\n" + m.content + "\n</tool_response>\n";
            if ((li + 1 < loop_len && messages[start_idx + li + 1].role != "tool") ||
                (li + 1 == loop_len)) {
                out += "<|im_end|>\n";
            }
        } else {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
    }

    if (opts.add_generation_prompt) {
        if (opts.enable_thinking) {
            out += "<|im_start|>assistant\n<think>\n";
        } else {
            out += "<|im_start|>assistant\n<think></think>";
        }
    }
    return out;
}

} // namespace d2s
