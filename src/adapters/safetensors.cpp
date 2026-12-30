#include "safetensors.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <unordered_set>

namespace gpuabi {

// Simple JSON parser for safetensors header
// Safetensors header format:
// {
//   "tensor_name": {"dtype": "F16", "shape": [1024, 768], "data_offsets": [0, 1572864]},
//   ...
//   "__metadata__": {"key": "value"}  // optional
// }

namespace {

// Skip whitespace
const char* skip_ws(const char* p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        p++;
    }
    return p;
}

// Parse a JSON string (assumes starting at opening quote)
const char* parse_string(const char* p, const char* end, std::string& out) {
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
    return p + 1;  // Skip closing quote
}

// Parse a JSON number (integer only for offsets/shapes)
const char* parse_number(const char* p, const char* end, size_t& out) {
    out = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        out = out * 10 + (*p - '0');
        p++;
    }
    return p;
}

// Parse a JSON array of numbers
const char* parse_number_array(const char* p, const char* end, std::vector<size_t>& out) {
    out.clear();
    p = skip_ws(p, end);
    if (p >= end || *p != '[') return nullptr;
    p++;

    while (true) {
        p = skip_ws(p, end);
        if (p >= end) return nullptr;

        if (*p == ']') {
            return p + 1;
        }

        size_t val;
        p = parse_number(p, end, val);
        out.push_back(val);

        p = skip_ws(p, end);
        if (p >= end) return nullptr;

        if (*p == ',') {
            p++;
        } else if (*p == ']') {
            return p + 1;
        } else {
            return nullptr;
        }
    }
}

// Parse tensor info object
const char* parse_tensor_info(const char* p, const char* end, TensorInfo& info) {
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return nullptr;
    p++;

    std::vector<size_t> data_offsets;

    while (true) {
        p = skip_ws(p, end);
        if (p >= end) return nullptr;

        if (*p == '}') {
            return p + 1;
        }

        // Parse key
        std::string key;
        p = parse_string(p, end, key);
        if (!p) return nullptr;

        p = skip_ws(p, end);
        if (p >= end || *p != ':') return nullptr;
        p++;
        p = skip_ws(p, end);

        if (key == "dtype") {
            std::string dtype_str;
            p = parse_string(p, end, dtype_str);
            if (!p) return nullptr;
            info.dtype = parse_dtype(dtype_str);
        } else if (key == "shape") {
            p = parse_number_array(p, end, info.shape);
            if (!p) return nullptr;
        } else if (key == "data_offsets") {
            p = parse_number_array(p, end, data_offsets);
            if (!p) return nullptr;
            if (data_offsets.size() >= 2) {
                info.data_offset = data_offsets[0];
                info.data_size = data_offsets[1] - data_offsets[0];
            }
        } else {
            // Skip unknown value
            int depth = 0;
            bool in_string = false;
            while (p < end) {
                if (in_string) {
                    if (*p == '\\' && p + 1 < end) {
                        p += 2;
                        continue;
                    }
                    if (*p == '"') {
                        in_string = false;
                    }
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

        p = skip_ws(p, end);
        if (p >= end) return nullptr;

        if (*p == ',') {
            p++;
        }
    }
}

// Parse entire header
bool parse_header(const char* json, size_t len,
                  std::unordered_map<std::string, TensorInfo>& tensors) {
    const char* p = json;
    const char* end = json + len;

    p = skip_ws(p, end);
    if (p >= end || *p != '{') return false;
    p++;

    while (true) {
        p = skip_ws(p, end);
        if (p >= end) return false;

        if (*p == '}') {
            return true;
        }

        // Parse tensor name
        std::string name;
        p = parse_string(p, end, name);
        if (!p) return false;

        p = skip_ws(p, end);
        if (p >= end || *p != ':') return false;
        p++;

        // Skip __metadata__
        if (name == "__metadata__") {
            p = skip_ws(p, end);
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
                    else if (*p == '{')
                        depth++;
                    else if (*p == '}') {
                        if (depth == 0) {
                            p++;
                            break;
                        }
                        depth--;
                    }
                }
                p++;
            }
        } else {
            // Parse tensor info
            TensorInfo info;
            info.name = name;
            p = parse_tensor_info(p, end, info);
            if (!p) return false;
            tensors[name] = std::move(info);
        }

        p = skip_ws(p, end);
        if (p >= end) return false;

        if (*p == ',') {
            p++;
        }
    }
}

using ShardTensors = std::map<std::string, std::vector<std::string>>;

// Parse just the index's weight_map, validating and skipping all other JSON values.
class IndexParser {
public:
    explicit IndexParser(const std::string& json) : p_(json.data()), end_(p_ + json.size()) {}

    bool parse(ShardTensors& shards) {
        bool found = false;
        std::unordered_set<std::string> names;
        bool valid = object([&](const std::string& key) {
            if (key != "weight_map") return skip_value(0);
            if (found) return false;
            found = true;
            return object([&](const std::string& name) {
                std::string shard;
                if (!string(shard) || shard.empty() || shard == "." ||
                    shard.find('/') != std::string::npos || shard.find("..") != std::string::npos ||
                    shard.find('\\') != std::string::npos ||
                    shard.find('\0') != std::string::npos || !names.insert(name).second) {
                    return false;
                }
                shards[shard].push_back(name);
                return true;
            });
        });
        return valid && found && !shards.empty() && skip_ws(p_, end_) == end_;
    }

private:
    bool consume(char c) {
        p_ = skip_ws(p_, end_);
        if (p_ == end_ || *p_ != c) return false;
        ++p_;
        return true;
    }

    bool hex4(uint32_t& value) {
        value = 0;
        for (int i = 0; i < 4; ++i) {
            if (p_ == end_) return false;
            char c = *p_++;
            uint32_t digit;
            if (c >= '0' && c <= '9')
                digit = c - '0';
            else if (c >= 'a' && c <= 'f')
                digit = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F')
                digit = c - 'A' + 10;
            else
                return false;
            value = value * 16 + digit;
        }
        return true;
    }

    bool string(std::string& out) {
        if (!consume('"')) return false;
        out.clear();
        while (p_ < end_) {
            unsigned char c = *p_++;
            if (c == '"') return true;
            if (c < 0x20) return false;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (p_ == end_) return false;
            switch (*p_++) {
                case '"':
                    out += '"';
                    break;
                case '\\':
                    out += '\\';
                    break;
                case '/':
                    out += '/';
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u': {
                    uint32_t code;
                    if (!hex4(code)) return false;
                    if (code >= 0xd800 && code <= 0xdbff) {
                        if (end_ - p_ < 2 || *p_++ != '\\' || *p_++ != 'u') return false;
                        uint32_t low;
                        if (!hex4(low) || low < 0xdc00 || low > 0xdfff) return false;
                        code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                    } else if (code >= 0xdc00 && code <= 0xdfff) {
                        return false;
                    }
                    if (code <= 0x7f) {
                        out += static_cast<char>(code);
                    } else {
                        if (code > 0xffff) out += static_cast<char>(0xf0 | (code >> 18));
                        if (code > 0x7ff)
                            out += static_cast<char>((code > 0xffff ? 0x80 : 0xe0) |
                                                     ((code >> 12) & 0x3f));
                        out +=
                            static_cast<char>((code > 0x7ff ? 0x80 : 0xc0) | ((code >> 6) & 0x3f));
                        out += static_cast<char>(0x80 | (code & 0x3f));
                    }
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    }

    template <typename Entry>
    bool object(Entry entry) {
        if (!consume('{')) return false;
        if (consume('}')) return true;
        do {
            std::string key;
            if (!string(key) || !consume(':') || !entry(key)) return false;
        } while (consume(','));
        return consume('}');
    }

    bool skip_value(size_t depth) {
        p_ = skip_ws(p_, end_);
        if (p_ == end_ || depth > 64) return false;
        if (*p_ == '{') {
            return object([&](const std::string&) { return skip_value(depth + 1); });
        }
        if (consume('[')) {
            if (consume(']')) return true;
            do {
                if (!skip_value(depth + 1)) return false;
            } while (consume(','));
            return consume(']');
        }
        if (*p_ == '"') {
            std::string ignored;
            return string(ignored);
        }
        for (const char* literal : {"true", "false", "null"}) {
            size_t length = std::strlen(literal);
            if (static_cast<size_t>(end_ - p_) >= length && std::memcmp(p_, literal, length) == 0) {
                p_ += length;
                return true;
            }
        }
        // Validate the JSON number grammar without converting the value.
        auto digits = [&]() {
            const char* start = p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            return p_ != start;
        };
        if (*p_ == '-') ++p_;
        if (p_ == end_) return false;
        if (*p_ == '0')
            ++p_;
        else if (!digits())
            return false;
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            if (!digits()) return false;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (!digits()) return false;
        }
        return true;
    }

    const char* p_;
    const char* end_;
};

}  // namespace

// ============================================================================
// SafetensorsReader Implementation
// ============================================================================

SafetensorsReader::~SafetensorsReader() { close(); }

Status SafetensorsReader::open(const std::string& path) {
    close();
    path_ = path;

    // Open file
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        return Status::INVALID_REQUEST;
    }

    // Get file size
    struct stat st;
    if (fstat(fd_, &st) < 0) {
        close();
        return Status::INVALID_REQUEST;
    }
    file_size_ = static_cast<size_t>(st.st_size);

    if (file_size_ < 8) {
        close();
        return Status::INVALID_REQUEST;
    }

    // Memory map the file
    data_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (data_ == MAP_FAILED) {
        data_ = nullptr;
        close();
        return Status::OUT_OF_MEMORY;
    }

    // Read header size (first 8 bytes, little-endian)
    const uint8_t* bytes = static_cast<const uint8_t*>(data_);
    header_size_ = 0;
    for (int i = 0; i < 8; i++) {
        header_size_ |= static_cast<size_t>(bytes[i]) << (i * 8);
    }

    if (8 + header_size_ > file_size_) {
        close();
        return Status::INVALID_REQUEST;
    }

    data_offset_ = 8 + header_size_;

    // Parse header JSON
    const char* header_json = reinterpret_cast<const char*>(bytes + 8);
    if (!parse_header(header_json, header_size_, tensors_)) {
        close();
        return Status::INVALID_REQUEST;
    }

    return Status::OK;
}

void SafetensorsReader::close() {
    if (data_) {
        munmap(data_, file_size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    tensors_.clear();
    file_size_ = 0;
    header_size_ = 0;
    data_offset_ = 0;
}

std::vector<std::string> SafetensorsReader::get_tensor_names() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& [name, _] : tensors_) {
        names.push_back(name);
    }
    return names;
}

const TensorInfo* SafetensorsReader::get_tensor_info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return &it->second;
}

const void* SafetensorsReader::get_tensor_data(const std::string& name) const {
    const TensorInfo* info = get_tensor_info(name);
    if (!info || !data_) {
        return nullptr;
    }

    const uint8_t* bytes = static_cast<const uint8_t*>(data_);
    return bytes + data_offset_ + info->data_offset;
}

// ============================================================================
// WeightLoader Implementation
// ============================================================================

Status WeightLoader::load(const std::string& path, MemoryPool* pool) {
    if (!pool) return Status::INVALID_REQUEST;

    // Check if path is a directory or file
    struct stat st;
    if (stat(path.c_str(), &st) < 0) {
        return Status::INVALID_REQUEST;
    }

    ShardTensors files;
    bool indexed = false;
    const bool directory = S_ISDIR(st.st_mode);
    if (directory) {
        const std::string index_path = path + "/model.safetensors.index.json";
        if (lstat(index_path.c_str(), &st) == 0) {
            if (stat(index_path.c_str(), &st) < 0 || !S_ISREG(st.st_mode))
                return Status::INVALID_MODEL;
            std::ifstream index(index_path, std::ios::binary);
            if (!index) return Status::INVALID_MODEL;
            std::string json((std::istreambuf_iterator<char>(index)),
                             std::istreambuf_iterator<char>());
            if (index.bad() || !IndexParser(json).parse(files)) return Status::INVALID_MODEL;
            indexed = true;
        } else {
            if (errno != ENOENT) return Status::INVALID_MODEL;
            DIR* dir = opendir(path.c_str());
            if (!dir) return Status::INVALID_MODEL;

            size_t count = 0;
            bool has_model = false;
            struct dirent* entry;
            while ((entry = readdir(dir)) != nullptr) {
                std::string name = entry->d_name;
                if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                    ++count;
                    has_model = has_model || name == "model.safetensors";
                }
            }
            closedir(dir);
            // Multiple files require an index; never guess which checkpoint to load.
            if (count != 1 || !has_model) return Status::INVALID_MODEL;
            files["model.safetensors"] = {};
        }
    } else {
        files[path] = {};
    }

    const size_t previous_size = total_size_;
    const size_t previous_readers = readers_.size();
    std::vector<std::string> loaded_names;
    for (const auto& [file, names] : files) {
        Status status = load_file(directory ? path + "/" + file : file, pool,
                                  indexed ? &names : nullptr, loaded_names);
        if (status != Status::OK) {
            for (const auto& name : loaded_names) {
                pool->free(weights_.at(name).buffer);
                weights_.erase(name);
            }
            total_size_ = previous_size;
            readers_.resize(previous_readers);
            return status;
        }
    }

    return Status::OK;
}

Status WeightLoader::load_file(const std::string& path, MemoryPool* pool,
                               const std::vector<std::string>* tensor_names,
                               std::vector<std::string>& loaded_names) {
    auto reader = std::make_unique<SafetensorsReader>();
    Status status = reader->open(path);
    if (status != Status::OK) {
        return status == Status::INVALID_REQUEST ? Status::INVALID_MODEL : status;
    }

    auto names = tensor_names ? *tensor_names : reader->get_tensor_names();
    std::sort(names.begin(), names.end());
    // For each tensor, allocate device memory and copy data
    for (const auto& name : names) {
        if (has_weight(name)) return Status::INVALID_MODEL;
        const TensorInfo* info = reader->get_tensor_info(name);
        if (!info) return Status::INVALID_MODEL;

        const void* src_data = reader->get_tensor_data(name);
        if (!src_data) return Status::INVALID_MODEL;

        // Allocate buffer
        BufferHandle handle;
        status = pool->allocate(info->data_size, &handle);
        if (status != Status::OK) {
            return status;
        }

        // Copy data to buffer (for mock, this is just CPU memory)
        void* dst = pool->get_pointer(handle);
        if (!dst) {
            pool->free(handle);
            return Status::INVALID_BUFFER;
        }
        std::memcpy(dst, src_data, info->data_size);

        // Store weight handle
        WeightHandle wh;
        wh.buffer = handle;
        wh.offset = 0;
        wh.size = info->data_size;
        wh.dtype = static_cast<uint32_t>(info->dtype);

        weights_.emplace(name, wh);
        loaded_names.push_back(name);
        total_size_ += info->data_size;
    }

    readers_.push_back(std::move(reader));
    return Status::OK;
}

WeightHandle WeightLoader::get_weight(const std::string& name) const {
    auto it = weights_.find(name);
    if (it == weights_.end()) {
        return WeightHandle{};
    }
    return it->second;
}

bool WeightLoader::has_weight(const std::string& name) const {
    return weights_.find(name) != weights_.end();
}

std::vector<std::string> WeightLoader::get_weight_names() const {
    std::vector<std::string> names;
    names.reserve(weights_.size());
    for (const auto& [name, _] : weights_) {
        names.push_back(name);
    }
    return names;
}

}  // namespace gpuabi
