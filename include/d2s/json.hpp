#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace d2s {

struct JsonValue {
    using Object = std::map<std::string, JsonValue>;
    using Array = std::vector<JsonValue>;
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    Storage data = nullptr;

    JsonValue() = default;
    JsonValue(std::nullptr_t) : data(nullptr) {}
    JsonValue(bool b) : data(b) {}
    JsonValue(int v) : data(static_cast<int64_t>(v)) {}
    JsonValue(int64_t v) : data(v) {}
    JsonValue(double v) : data(v) {}
    JsonValue(const char* s) : data(std::string(s)) {}
    JsonValue(std::string s) : data(std::move(s)) {}
    JsonValue(Array a) : data(std::move(a)) {}
    JsonValue(Object o) : data(std::move(o)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_int() const { return std::holds_alternative<int64_t>(data); }
    bool is_double() const { return std::holds_alternative<double>(data); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_object() const { return std::holds_alternative<Object>(data); }

    bool as_bool(bool def = false) const {
        return is_bool() ? std::get<bool>(data) : def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (is_int()) return std::get<int64_t>(data);
        if (is_double()) {
            double d = std::get<double>(data);
            if (std::isfinite(d) && d >= -9223372036854775808.0 && d < 9223372036854775808.0) {
                return static_cast<int64_t>(d);
            }
        }
        return def;
    }
    double as_double(double def = 0.0) const {
        if (is_double()) return std::get<double>(data);
        if (is_int()) return static_cast<double>(std::get<int64_t>(data));
        return def;
    }
    const std::string& as_string() const {
        static const std::string empty;
        return is_string() ? std::get<std::string>(data) : empty;
    }
    const Array& as_array() const {
        static const Array empty;
        return is_array() ? std::get<Array>(data) : empty;
    }
    const Object& as_object() const {
        static const Object empty;
        return is_object() ? std::get<Object>(data) : empty;
    }

    bool contains(const std::string& key) const {
        if (!is_object()) return false;
        const auto& o = std::get<Object>(data);
        return o.find(key) != o.end();
    }
    const JsonValue& at(const std::string& key) const {
        static const JsonValue null_val;
        if (!is_object()) return null_val;
        const auto& o = std::get<Object>(data);
        auto it = o.find(key);
        return (it != o.end()) ? it->second : null_val;
    }
    JsonValue& operator[](const std::string& key) {
        if (!is_object()) data = Object{};
        return std::get<Object>(data)[key];
    }

    static std::string escape_string(std::string_view s) {
        std::string out;
        out.reserve(s.size() + 2);
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
        return out;
    }

    std::string dump() const {
        if (is_null()) return "null";
        if (is_bool()) return std::get<bool>(data) ? "true" : "false";
        if (is_int()) return std::to_string(std::get<int64_t>(data));
        if (is_double()) {
            double v = std::get<double>(data);
            if (!std::isfinite(v)) return "null";
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.10g", v);
            return std::string(buf);
        }
        if (is_string()) return escape_string(std::get<std::string>(data));
        if (is_array()) {
            std::string out = "[";
            const auto& arr = std::get<Array>(data);
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += arr[i].dump();
            }
            out.push_back(']');
            return out;
        }
        std::string out = "{";
        const auto& obj = std::get<Object>(data);
        bool first = true;
        for (const auto& [k, v] : obj) {
            if (!first) out.push_back(',');
            first = false;
            out += escape_string(k);
            out.push_back(':');
            out += v.dump();
        }
        out.push_back('}');
        return out;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : src_(src) {}

    static JsonValue parse(std::string_view src) {
        JsonParser p(src);
        p.skip_ws();
        JsonValue v = p.parse_value();
        p.skip_ws();
        if (p.pos_ != p.src_.size()) {
            throw std::runtime_error("JSON trailing garbage at offset " + std::to_string(p.pos_));
        }
        return v;
    }

private:
    static constexpr int kMaxDepth = 64;
    std::string_view src_;
    size_t pos_ = 0;
    int depth_ = 0;

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() const { return pos_ < src_.size() ? src_[pos_] : '\0'; }
    char get() { return pos_ < src_.size() ? src_[pos_++] : '\0'; }

    JsonValue parse_value() {
        if (++depth_ > kMaxDepth) {
            throw std::runtime_error("JSON nesting depth exceeded");
        }
        struct DepthGuard { int& d; ~DepthGuard() { --d; } } dg{depth_};
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonValue(parse_string());
        if (c == 't') { consume("true"); return JsonValue(true); }
        if (c == 'f') { consume("false"); return JsonValue(false); }
        if (c == 'n') { consume("null"); return JsonValue(nullptr); }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error("JSON parse error at offset " + std::to_string(pos_));
    }

    void consume(std::string_view kw) {
        if (src_.substr(pos_, kw.size()) != kw) {
            throw std::runtime_error("JSON expected keyword: " + std::string(kw));
        }
        pos_ += kw.size();
    }

    static void append_utf8(std::string& out, uint32_t cp) {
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

    uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size()) throw std::runtime_error("JSON truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
            else throw std::runtime_error("JSON invalid hex digit");
        }
        return v;
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("JSON expected '\"'");
        std::string out;
        while (pos_ < src_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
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
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                size_t saved = pos_;
                                pos_ += 2;
                                uint32_t low = parse_hex4();
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                } else {
                                    pos_ = saved;
                                    cp = 0xFFFD;
                                }
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else if (static_cast<unsigned char>(c) < 0x20) {
                throw std::runtime_error("JSON unescaped control character in string");
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (peek() == '-') ++pos_;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        bool is_float = false;
        if (peek() == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            is_float = true;
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        std::string num(src_.substr(start, pos_ - start));
        if (is_float) return JsonValue(std::strtod(num.c_str(), nullptr));
        return JsonValue(static_cast<int64_t>(std::strtoll(num.c_str(), nullptr, 10)));
    }

    JsonValue parse_array() {
        get();
        JsonValue::Array arr;
        skip_ws();
        if (peek() == ']') { get(); return JsonValue(std::move(arr)); }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("JSON expected ',' or ']'");
        }
        return JsonValue(std::move(arr));
    }

    JsonValue parse_object() {
        get();
        JsonValue::Object obj;
        skip_ws();
        if (peek() == ']') throw std::runtime_error("JSON unexpected ']'");
        if (peek() == '}') { get(); return JsonValue(std::move(obj)); }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("JSON expected ':'");
            obj[std::move(key)] = parse_value();
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("JSON expected ',' or '}'");
        }
        return JsonValue(std::move(obj));
    }
};

} // namespace d2s
