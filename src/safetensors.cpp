#include "d2s/safetensors.hpp"
#include "d2s/json.hpp"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace d2s {

static TensorDType parse_dtype(const std::string& s) {
    if (s == "BF16") return TensorDType::BF16;
    if (s == "F16")  return TensorDType::F16;
    if (s == "F32")  return TensorDType::F32;
    if (s == "F8_E4M3" || s == "FP8_E4M3") return TensorDType::F8_E4M3;
    if (s == "U8")   return TensorDType::U8;
    if (s == "I8")   return TensorDType::I8;
    if (s == "I32")  return TensorDType::I32;
    if (s == "I64")  return TensorDType::I64;
    return TensorDType::Unknown;
}

const char* dtype_name(TensorDType dt) {
    switch (dt) {
        case TensorDType::BF16:    return "BF16";
        case TensorDType::F16:     return "F16";
        case TensorDType::F32:     return "F32";
        case TensorDType::F8_E4M3: return "F8_E4M3";
        case TensorDType::U8:      return "U8";
        case TensorDType::I8:      return "I8";
        case TensorDType::I32:     return "I32";
        case TensorDType::I64:     return "I64";
        default:                   return "UNKNOWN";
    }
}

size_t dtype_size(TensorDType dt) {
    switch (dt) {
        case TensorDType::BF16:    return 2;
        case TensorDType::F16:     return 2;
        case TensorDType::F32:     return 4;
        case TensorDType::F8_E4M3: return 1;
        case TensorDType::U8:      return 1;
        case TensorDType::I8:      return 1;
        case TensorDType::I32:     return 4;
        case TensorDType::I64:     return 8;
        default:                   return 0;
    }
}

SafetensorsStore::~SafetensorsStore() { close(); }

void SafetensorsStore::close() {
    tensors_.clear();
    for (auto& s : shards_) {
        if (s.base && s.base != MAP_FAILED) ::munmap(s.base, s.size);
        if (s.fd >= 0) ::close(s.fd);
    }
    shards_.clear();
    total_mapped_bytes_ = 0;
}

void SafetensorsStore::map_file(const std::string& file_path) {
    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("SafetensorsStore: failed to open " + file_path);

    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("SafetensorsStore: invalid file size " + file_path);
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("SafetensorsStore: mmap failed for " + file_path);
    }

    auto* base = static_cast<uint8_t*>(ptr);
    shards_.push_back(MappedShard{fd, base, fsize});
    total_mapped_bytes_ += fsize;

    uint64_t header_len = 0;
    std::memcpy(&header_len, base, sizeof(uint64_t));
    if (header_len > fsize - 8ULL) {
        throw std::runtime_error("SafetensorsStore: corrupt header length in " + file_path);
    }

    std::string_view header_sv(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(header_len));
    JsonValue header = JsonParser::parse(header_sv);
    if (!header.is_object()) {
        throw std::runtime_error("SafetensorsStore: header is not JSON object in " + file_path);
    }

    const uint8_t* data_start = base + 8 + header_len;
    const size_t data_region_bytes = fsize - (8 + header_len);

    for (const auto& [name, meta] : header.as_object()) {
        if (name == "__metadata__" || !meta.is_object()) continue;
        TensorView tv;
        tv.name = name;
        tv.dtype = parse_dtype(meta.at("dtype").as_string());
        if (tv.dtype == TensorDType::Unknown) {
            throw std::runtime_error("SafetensorsStore: unsupported dtype for " + name);
        }
        size_t expected_elems = 1;
        for (const auto& dim : meta.at("shape").as_array()) {
            int64_t d = dim.as_int(-1);
            if (d < 0) throw std::runtime_error("SafetensorsStore: negative shape dim for " + name);
            tv.shape.push_back(d);
            if (d > 0 && expected_elems > (SIZE_MAX / static_cast<size_t>(d))) {
                throw std::runtime_error("SafetensorsStore: shape overflow for " + name);
            }
            expected_elems *= static_cast<size_t>(d);
        }
        const auto& offs = meta.at("data_offsets").as_array();
        if (offs.size() != 2) throw std::runtime_error("SafetensorsStore: invalid data_offsets for " + name);
        int64_t raw_begin = offs[0].as_int(-1);
        int64_t raw_end = offs[1].as_int(-1);
        if (raw_begin < 0 || raw_end < raw_begin || static_cast<size_t>(raw_end) > data_region_bytes) {
            throw std::runtime_error("SafetensorsStore: out-of-bounds offset for " + name);
        }
        tv.data = data_start + static_cast<size_t>(raw_begin);
        tv.nbytes = static_cast<size_t>(raw_end - raw_begin);
        size_t ds = dtype_size(tv.dtype);
        if (ds > 0 && expected_elems > (SIZE_MAX / ds)) {
            throw std::runtime_error("SafetensorsStore: byte size overflow for " + name);
        }
        if (tv.nbytes != expected_elems * ds) {
            throw std::runtime_error("SafetensorsStore: byte size mismatch for " + name);
        }
        tensors_[name] = std::move(tv);
    }
}

void SafetensorsStore::open(const std::string& path) {
    close();
    fs::path p(path);
    if (fs::is_regular_file(p)) {
        map_file(p.string());
        return;
    }
    if (!fs::is_directory(p)) {
        throw std::runtime_error("SafetensorsStore: path does not exist: " + path);
    }

    fs::path index_path = p / "model.safetensors.index.json";
    if (fs::exists(index_path)) {
        std::ifstream ifs(index_path);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        JsonValue idx = JsonParser::parse(ss.str());
        std::set<std::string> unique_files;
        for (const auto& [tname, fname] : idx.at("weight_map").as_object()) {
            unique_files.insert(fname.as_string());
        }
        for (const auto& f : unique_files) map_file((p / f).string());
        return;
    }

    fs::path single_path = p / "model.safetensors";
    if (fs::exists(single_path)) {
        map_file(single_path.string());
        return;
    }

    std::set<std::string> found;
    for (const auto& entry : fs::directory_iterator(p)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            found.insert(entry.path().string());
        }
    }
    if (found.empty()) {
        throw std::runtime_error("SafetensorsStore: no .safetensors files found in " + path);
    }
    for (const auto& f : found) map_file(f);
}

bool SafetensorsStore::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorView& SafetensorsStore::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("SafetensorsStore: missing tensor " + name);
    return it->second;
}

std::vector<std::string> SafetensorsStore::tensor_names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& [k, _] : tensors_) out.push_back(k);
    return out;
}

uint64_t SafetensorsStore::compute_dir_fingerprint(const std::string& model_dir) {
    auto mix64 = [](uint64_t h, uint64_t v) -> uint64_t {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ULL;
        return h ^ (h >> 31);
    };
    auto hash_bytes = [](uint64_t h, const void* ptr, size_t n) -> uint64_t {
        const auto* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 0x100000001B3ULL;
        }
        return h;
    };

    fs::path dir(model_dir);
    std::vector<fs::path> files;
    if (fs::is_regular_file(dir)) {
        files.push_back(dir);
    } else if (fs::is_directory(dir)) {
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
    }
    if (files.empty()) return 0ULL;
    uint64_t h = 0xCBF29CE484222325ULL;
    for (const auto& fp : files) {
        std::string fname = fp.filename().string();
        h = hash_bytes(h, fname.data(), fname.size());
        struct stat st {};
        if (::stat(fp.c_str(), &st) != 0) continue;
        h = mix64(h, static_cast<uint64_t>(st.st_size));
        int fd = ::open(fp.c_str(), O_RDONLY);
        if (fd < 0) continue;
        uint64_t hlen = 0;
        if (::read(fd, &hlen, sizeof(hlen)) == static_cast<ssize_t>(sizeof(hlen))) {
            h = mix64(h, hlen);
            size_t to_read = static_cast<size_t>(std::min<uint64_t>(hlen, 4ULL << 20));
            std::vector<uint8_t> buf(to_read);
            ssize_t r = ::read(fd, buf.data(), to_read);
            if (r > 0) h = hash_bytes(h, buf.data(), static_cast<size_t>(r));
        }
        ::close(fd);
    }
    return h;
}

} // namespace d2s
