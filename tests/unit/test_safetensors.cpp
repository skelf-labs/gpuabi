#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "../../src/adapters/safetensors.h"
#include "gpuabi/memory.h"

using namespace gpuabi;

class SafetensorsTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Keep fixtures isolated, including when ctest runs in parallel.
        char directory[] = "safetensors-XXXXXX";
        ASSERT_NE(mkdtemp(directory), nullptr);
        test_dir_ = std::filesystem::absolute(directory).string();
        test_file_ = test_dir_ + "/model.safetensors";
        // Create a simple test safetensors file
        create_test_file(test_file_);
    }

    void TearDown() override {
        if (!test_dir_.empty()) std::filesystem::remove_all(test_dir_);
    }

    void create_test_file(const std::string& path,
                          const std::vector<std::string>& names = {"weight"}) {
        // Safetensors format:
        // 8 bytes: header length (little endian)
        // N bytes: JSON header
        // M bytes: tensor data

        std::string header = "{";
        for (size_t i = 0; i < names.size(); ++i) {
            if (i != 0) header += ',';
            header += "\"" + names[i] + "\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[" +
                      std::to_string(i * 64) + "," + std::to_string((i + 1) * 64) + "]}";
        }
        header += '}';

        // Pad header to align data
        while (header.size() % 8 != 0) {
            header += ' ';
        }

        uint64_t header_size = header.size();

        // Each tensor contains 4x4 floats (64 bytes).
        std::vector<float> tensor_data(names.size() * 16);
        for (size_t i = 0; i < tensor_data.size(); i++) {
            tensor_data[i] = static_cast<float>(i);
        }

        // Write file
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&header_size), 8);
        file.write(header.c_str(), header.size());
        file.write(reinterpret_cast<const char*>(tensor_data.data()),
                   tensor_data.size() * sizeof(float));
        file.close();
        ASSERT_TRUE(file.good());
    }

    std::string test_dir_;
    std::string test_file_;
};

TEST_F(SafetensorsTest, OpenValidFile) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);
    EXPECT_TRUE(reader.is_open());
    reader.close();
    EXPECT_FALSE(reader.is_open());
}

TEST_F(SafetensorsTest, OpenNonexistentFile) {
    SafetensorsReader reader;
    EXPECT_NE(reader.open("/nonexistent/path.safetensors"), Status::OK);
    EXPECT_FALSE(reader.is_open());
}

TEST_F(SafetensorsTest, GetTensorNames) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    auto names = reader.get_tensor_names();
    ASSERT_EQ(names.size(), 1);
    EXPECT_EQ(names[0], "weight");
}

TEST_F(SafetensorsTest, GetTensorInfo) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    const TensorInfo* info = reader.get_tensor_info("weight");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->name, "weight");
    EXPECT_EQ(info->dtype, SafetensorsDtype::F32);
    ASSERT_EQ(info->shape.size(), 2);
    EXPECT_EQ(info->shape[0], 4);
    EXPECT_EQ(info->shape[1], 4);
    EXPECT_EQ(info->data_size, 64);
}

TEST_F(SafetensorsTest, GetTensorInfoNonexistent) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    const TensorInfo* info = reader.get_tensor_info("nonexistent");
    EXPECT_EQ(info, nullptr);
}

TEST_F(SafetensorsTest, GetTensorData) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    const void* data = reader.get_tensor_data("weight");
    ASSERT_NE(data, nullptr);

    const float* float_data = static_cast<const float*>(data);
    for (int i = 0; i < 16; i++) {
        EXPECT_FLOAT_EQ(float_data[i], static_cast<float>(i));
    }
}

TEST_F(SafetensorsTest, DtypeSizes) {
    EXPECT_EQ(dtype_size(SafetensorsDtype::F16), 2);
    EXPECT_EQ(dtype_size(SafetensorsDtype::BF16), 2);
    EXPECT_EQ(dtype_size(SafetensorsDtype::F32), 4);
    EXPECT_EQ(dtype_size(SafetensorsDtype::F64), 8);
    EXPECT_EQ(dtype_size(SafetensorsDtype::I8), 1);
    EXPECT_EQ(dtype_size(SafetensorsDtype::I16), 2);
    EXPECT_EQ(dtype_size(SafetensorsDtype::I32), 4);
    EXPECT_EQ(dtype_size(SafetensorsDtype::I64), 8);
    EXPECT_EQ(dtype_size(SafetensorsDtype::U8), 1);
    EXPECT_EQ(dtype_size(SafetensorsDtype::BOOL), 1);
}

TEST_F(SafetensorsTest, ParseDtype) {
    EXPECT_EQ(parse_dtype("F16"), SafetensorsDtype::F16);
    EXPECT_EQ(parse_dtype("BF16"), SafetensorsDtype::BF16);
    EXPECT_EQ(parse_dtype("F32"), SafetensorsDtype::F32);
    EXPECT_EQ(parse_dtype("F64"), SafetensorsDtype::F64);
    EXPECT_EQ(parse_dtype("I8"), SafetensorsDtype::I8);
    EXPECT_EQ(parse_dtype("I32"), SafetensorsDtype::I32);
    EXPECT_EQ(parse_dtype("UNKNOWN"), SafetensorsDtype::F32);  // Default
}

// Test WeightLoader with mock memory pool
class WeightLoaderTest : public SafetensorsTest {
protected:
    void SetUp() override {
        SafetensorsTest::SetUp();
        pool_ = create_memory_pool(1024 * 1024);  // 1 MB pool
    }

    void create_index(const std::string& json) {
        std::ofstream file(test_dir_ + "/model.safetensors.index.json");
        file << json;
        file.close();
        ASSERT_TRUE(file.good());
    }

    void expect_empty(const WeightLoader& loader) {
        EXPECT_TRUE(loader.get_weight_names().empty());
        EXPECT_EQ(loader.get_total_size(), 0);
        EXPECT_EQ(pool_->get_allocated_size(), 0);
    }

    std::unique_ptr<MemoryPool> pool_;
};

TEST_F(WeightLoaderTest, LoadFile) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    EXPECT_TRUE(loader.has_weight("weight"));
    EXPECT_FALSE(loader.has_weight("nonexistent"));
}

TEST_F(WeightLoaderTest, GetWeight) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    WeightHandle handle = loader.get_weight("weight");
    EXPECT_NE(handle.buffer, 0);
    EXPECT_EQ(handle.size, 64);
    EXPECT_EQ(handle.dtype, static_cast<uint32_t>(SafetensorsDtype::F32));
}

TEST_F(WeightLoaderTest, GetWeightNames) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    auto names = loader.get_weight_names();
    ASSERT_EQ(names.size(), 1);
    EXPECT_EQ(names[0], "weight");
}

TEST_F(WeightLoaderTest, TotalSize) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    EXPECT_EQ(loader.get_total_size(), 64);
}

TEST_F(WeightLoaderTest, LoadIndexedShardsIgnoresUnlistedFilesAndTensors) {
    create_test_file(test_dir_ + "/shard-1.safetensors", {"first", "unused", "third"});
    create_test_file(test_dir_ + "/shard-2.safetensors", {"second"});
    create_test_file(test_dir_ + "/consolidated.safetensors", {"first", "original"});
    create_index(R"({
        "metadata": {"nested": [null, true, false, -1.25e+3, {"text": "} , \" [ \\"}]},
        "weight_map": {
            "first": "shard-1.safetensors",
            "second": "shard-2.safetensors",
            "third": "shard-1.safetensors"
        },
        "extra": [[], {}, "\b\f\n\r\t\/\u00e9\ud83d\ude00"]
    })");

    WeightLoader loader;
    ASSERT_EQ(loader.load(test_dir_, pool_.get()), Status::OK);
    EXPECT_EQ(loader.get_weight_names().size(), 3);
    EXPECT_TRUE(loader.has_weight("first"));
    EXPECT_TRUE(loader.has_weight("second"));
    EXPECT_TRUE(loader.has_weight("third"));
    EXPECT_FALSE(loader.has_weight("unused"));
    EXPECT_FALSE(loader.has_weight("original"));
    EXPECT_FALSE(loader.has_weight("weight"));
    EXPECT_EQ(loader.get_total_size(), 192);
    EXPECT_EQ(pool_->get_allocated_size(), 192);
    const float* data =
        static_cast<const float*>(pool_->get_pointer(loader.get_weight("third").buffer));
    ASSERT_NE(data, nullptr);
    for (int i = 0; i < 16; ++i) EXPECT_FLOAT_EQ(data[i], static_cast<float>(32 + i));
}

TEST_F(WeightLoaderTest, MissingShardRollsBackEarlierShards) {
    create_test_file(test_dir_ + "/a.safetensors", {"first"});
    create_index(R"({"weight_map":{"first":"a.safetensors","missing":"z.safetensors"}})");

    WeightLoader loader;
    EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::INVALID_MODEL);
    expect_empty(loader);

    // The same loader can retry successfully after the shard is supplied.
    create_test_file(test_dir_ + "/z.safetensors", {"missing"});
    EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::OK);
    EXPECT_EQ(loader.get_total_size(), 128);
    EXPECT_EQ(pool_->get_allocated_size(), 128);
}

TEST_F(WeightLoaderTest, MissingIndexedTensorRollsBackWholeLoad) {
    create_test_file(test_dir_ + "/a.safetensors", {"first"});
    create_test_file(test_dir_ + "/b.safetensors", {"second"});
    create_test_file(test_dir_ + "/stray.safetensors", {"z_missing"});
    create_index(R"({"weight_map":{
        "first":"a.safetensors","second":"b.safetensors","z_missing":"b.safetensors"
    }})");

    WeightLoader loader;
    EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::INVALID_MODEL);
    expect_empty(loader);
}

TEST_F(WeightLoaderTest, DuplicateNamesAcrossFilesPreserveExistingWeights) {
    create_test_file(test_dir_ + "/other.safetensors", {"a_new", "weight"});
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);
    const auto original = loader.get_weight("weight");

    EXPECT_EQ(loader.load(test_dir_ + "/other.safetensors", pool_.get()), Status::INVALID_MODEL);
    ASSERT_EQ(loader.get_weight_names().size(), 1);
    EXPECT_EQ(loader.get_weight("weight").buffer, original.buffer);
    EXPECT_EQ(loader.get_total_size(), 64);
    EXPECT_EQ(pool_->get_allocated_size(), 64);
    const float* data = static_cast<const float*>(pool_->get_pointer(original.buffer));
    ASSERT_NE(data, nullptr);
    EXPECT_FLOAT_EQ(data[15], 15.0f);
}

TEST_F(WeightLoaderTest, DuplicateIndexTensorNamesFail) {
    create_test_file(test_dir_ + "/other.safetensors");
    // Escapes must be decoded before checking duplicate names.
    create_index(R"({"weight_map":{
        "weight":"model.safetensors","\u0077eight":"other.safetensors"
    }})");
    WeightLoader loader;
    EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::INVALID_MODEL);
    expect_empty(loader);
}

TEST_F(WeightLoaderTest, LoadSingleModelWithoutIndex) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_dir_, pool_.get()), Status::OK);
    EXPECT_TRUE(loader.has_weight("weight"));
    EXPECT_EQ(loader.get_total_size(), 64);
}

TEST_F(WeightLoaderTest, MultipleFilesWithoutIndexFail) {
    create_test_file(test_dir_ + "/other.safetensors", {"other"});
    WeightLoader loader;
    EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::INVALID_MODEL);
    expect_empty(loader);
}

TEST_F(WeightLoaderTest, DirectoryWithoutModelOrIndexFails) {
    std::filesystem::rename(test_file_, test_dir_ + "/other.safetensors");
    WeightLoader loader;
    EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::INVALID_MODEL);
    expect_empty(loader);
    // Explicit paths can still load files with arbitrary names.
    EXPECT_EQ(loader.load(test_dir_ + "/other.safetensors", pool_.get()), Status::OK);
}

TEST_F(WeightLoaderTest, AllocationFailureWithinFileRollsBack) {
    create_test_file(test_file_, {"first", "second"});
    pool_ = create_memory_pool(64);
    WeightLoader loader;
    EXPECT_EQ(loader.load(test_file_, pool_.get()), Status::OUT_OF_MEMORY);
    expect_empty(loader);
}

TEST_F(WeightLoaderTest, AllocationFailureAcrossShardsPreservesExistingWeights) {
    pool_ = create_memory_pool(128);
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);
    const auto original = loader.get_weight("weight");
    create_test_file(test_dir_ + "/a.safetensors", {"first"});
    create_test_file(test_dir_ + "/b.safetensors", {"second"});
    create_index(R"({"weight_map":{"first":"a.safetensors","second":"b.safetensors"}})");

    EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::OUT_OF_MEMORY);
    EXPECT_EQ(loader.get_weight_names().size(), 1);
    EXPECT_EQ(loader.get_weight("weight").buffer, original.buffer);
    EXPECT_EQ(loader.get_total_size(), 64);
    EXPECT_EQ(pool_->get_allocated_size(), 64);
}

TEST_F(WeightLoaderTest, EscapedIndexNamesLoad) {
    create_test_file(test_dir_ + u8"/shard-é-😀.safetensors");
    create_index(R"({"weight_map":{
        "\u0077eight":"shard-\u00e9-\ud83d\ude00.safetensors"
    }})");
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_dir_, pool_.get()), Status::OK);
    EXPECT_TRUE(loader.has_weight("weight"));
}

TEST_F(WeightLoaderTest, InvalidShardPathsFail) {
    for (const auto* shard :
         {"", ".", "../model.safetensors", "sub/model.safetensors", "/model.safetensors",
          "model..safetensors", R"(sub\\model.safetensors)", R"(sub\/model.safetensors)",
          R"(\u002e\u002e\u002fmodel.safetensors)", R"(model.safetensors\u0000ignored)"}) {
        SCOPED_TRACE(shard);
        create_index(std::string(R"({"weight_map":{"weight":")") + shard + R"("}})");
        WeightLoader loader;
        EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::INVALID_MODEL);
        expect_empty(loader);
    }
}

TEST_F(WeightLoaderTest, MalformedIndexFailsWithoutFallback) {
    const std::vector<std::string> invalid = {
        "",
        "[]",
        "{}",
        R"({"weight_map":{}})",
        R"({"weight_map":[]})",
        R"({"weight_map":{"weight":7}})",
        R"({"weight_map":{"weight":"model.safetensors",}})",
        R"({"weight_map":{"weight":"model.safetensors"},})",
        R"({"weight_map":{"weight":"model.safetensors"}} trailing)",
        R"({"weight_map":{"weight":"model.safetensors"},"weight_map":{}})",
        R"({"weight_map":{"weight":"model.safetensors"} "metadata":{}})",
        R"({"weight_map":{"weight":"model.safetensors"},"metadata":[true,]})",
        R"({"weight_map":{"weight":"model.safetensors"},"metadata":01})",
        R"({"weight_map":{"weight":"model.safetensors"},"metadata":1e})",
        R"({"weight_map":{"weight":"model.safetensors"},"metadata":1.})",
        R"({"weight_map":{"weight":"model.safetensors"},"metadata":tru})",
        R"({"weight_map":{"weight":"model.safetensors"},"metadata":"\q"})",
        R"({"weight_map":{"weight":"model.safetensors"},"metadata":"\ud800"})",
        R"({"weight_map":{"weight":"model.safetensors"},"metadata":"\udc00"})",
        R"({"weight_map":{"weight":"model.safetensors"},"metadata":"\uXYZ0"})",
        "{\"metadata\":\"raw\nnewline\",\"weight_map\":{\"weight\":\"model.safetensors\"}}",
        "{\"metadata\":" + std::string(70, '[') + "0" + std::string(70, ']') +
            ",\"weight_map\":{\"weight\":\"model.safetensors\"}}"};
    for (const auto& json : invalid) {
        SCOPED_TRACE(json);
        create_index(json);
        WeightLoader loader;
        EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::INVALID_MODEL);
        expect_empty(loader);
    }

    // Every incomplete prefix must also be rejected.
    const std::string valid = R"({"weight_map":{"weight":"model.safetensors"}})";
    for (size_t length = 0; length < valid.size(); ++length) {
        SCOPED_TRACE(length);
        create_index(valid.substr(0, length));
        WeightLoader loader;
        EXPECT_EQ(loader.load(test_dir_, pool_.get()), Status::INVALID_MODEL);
        expect_empty(loader);
    }
}

// Test with multiple tensors
class MultiTensorTest : public SafetensorsTest {
protected:
    void SetUp() override {
        SafetensorsTest::SetUp();

        // Create header with multiple tensors (compact JSON, no newlines)
        // Note: Skipping __metadata__ as it contains string values
        std::string header =
            "{\"embed.weight\":{\"dtype\":\"F16\",\"shape\":[32000,4096],\"data_offsets\":[0,32]},"
            "\"layer.0.attention.q_proj.weight\":{\"dtype\":\"F16\",\"shape\":[4096,4096],\"data_"
            "offsets\":[32,64]},"
            "\"layer.0.attention.k_proj.weight\":{\"dtype\":\"F16\",\"shape\":[4096,4096],\"data_"
            "offsets\":[64,96]}}";

        while (header.size() % 8 != 0) {
            header += ' ';
        }

        uint64_t header_size = header.size();

        // Create dummy tensor data
        std::vector<char> tensor_data(96, 0);

        std::ofstream file(test_file_, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&header_size), 8);
        file.write(header.c_str(), header.size());
        file.write(tensor_data.data(), tensor_data.size());
        file.close();

        pool_ = create_memory_pool(1024 * 1024);
    }

    std::unique_ptr<MemoryPool> pool_;
};

TEST_F(MultiTensorTest, ParseMultipleTensors) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    auto names = reader.get_tensor_names();
    EXPECT_EQ(names.size(), 3);

    const TensorInfo* embed = reader.get_tensor_info("embed.weight");
    ASSERT_NE(embed, nullptr);
    EXPECT_EQ(embed->dtype, SafetensorsDtype::F16);
    ASSERT_EQ(embed->shape.size(), 2);
    EXPECT_EQ(embed->shape[0], 32000);
    EXPECT_EQ(embed->shape[1], 4096);
}

TEST_F(MultiTensorTest, LoadMultipleTensors) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    EXPECT_TRUE(loader.has_weight("embed.weight"));
    EXPECT_TRUE(loader.has_weight("layer.0.attention.q_proj.weight"));
    EXPECT_TRUE(loader.has_weight("layer.0.attention.k_proj.weight"));
}
