#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace d2s {

enum class TensorDType {
    BF16,
    F16,
    F32,
    F8_E4M3,
    U8,
    I8,
    I32,
    I64,
    Unknown,
};

struct TensorView {
    std::string name;
    TensorDType dtype = TensorDType::Unknown;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    size_t numel() const {
        if (shape.empty()) return 0;
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        return n;
    }
};

class SafetensorsStore {
public:
    SafetensorsStore() = default;
    ~SafetensorsStore();

    SafetensorsStore(const SafetensorsStore&) = delete;
    SafetensorsStore& operator=(const SafetensorsStore&) = delete;

    void open(const std::string& path);
    void close();

    bool has(const std::string& name) const;
    const TensorView& get(const std::string& name) const;
    std::vector<std::string> tensor_names() const;
    size_t num_tensors() const { return tensors_.size(); }
    size_t total_mapped_bytes() const { return total_mapped_bytes_; }

    static uint64_t compute_dir_fingerprint(const std::string& model_dir);

private:
    struct MappedShard {
        int fd = -1;
        uint8_t* base = nullptr;
        size_t size = 0;
    };

    void map_file(const std::string& file_path);

    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, TensorView> tensors_;
    size_t total_mapped_bytes_ = 0;
};

const char* dtype_name(TensorDType dt);
size_t dtype_size(TensorDType dt);

} // namespace d2s
