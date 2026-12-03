#pragma once
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <vector>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <initializer_list>
#include <memory>
#include <string_view>

#include "ax_engine_api.h"
#include "ax_sys_api.h"

namespace vl_board {
using Clock = std::chrono::steady_clock;

inline void check(int result, const char *operation) {
    if (result != 0) throw std::runtime_error(std::string(operation) + ": " + std::to_string(result));
}

struct Device {
    explicit Device(bool split = false) {
        check(AX_SYS_Init(), "AX_SYS_Init");
        AX_ENGINE_NPU_ATTR_T options{};
        options.eHardMode = split ? AX_ENGINE_VIRTUAL_NPU_ENABLE : AX_ENGINE_VIRTUAL_NPU_DISABLE;
        const int result = AX_ENGINE_Init(&options);
        if (result) AX_SYS_Deinit();
        check(result, "AX_ENGINE_Init");
    }
    ~Device() {
        AX_ENGINE_Deinit();
        AX_SYS_Deinit();
    }
};

inline std::vector<char> read_file(const std::string &path) {
    std::ifstream f(path,std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0) throw std::runtime_error("Unable to read " + path);
    size_t len=static_cast<size_t>(f.tellg());
    std::vector<char> data(len);
    f.seekg(0);
    if (!f.read(data.data(),len)) throw std::runtime_error("Short read " + path);
    return data;
}

struct Buffer {
    explicit Buffer(unsigned bytes) {
        io.nSize = bytes;
        check(AX_SYS_MemAlloc(&io.phyAddr, &io.pVirAddr, bytes, 128,
                            reinterpret_cast<const AX_S8 *>("segmented-layer")), "AX_SYS_MemAlloc");
    }
    ~Buffer() {
        if (io.pVirAddr) AX_SYS_MemFree(io.phyAddr, io.pVirAddr);
    }
    AX_ENGINE_IO_BUFFER_T io{};
};

class Layer {
public:
    explicit Layer(const std::string &path, AX_ENGINE_NPU_SET_T affinity = 0,
                   std::initializer_list<std::string_view> external_inputs = {}) {
        auto bytes = read_file(path);
        try {
            if (affinity) {
                AX_ENGINE_HANDLE_EXTRA_T extra{};
                extra.nNpuSet = affinity;
                check(AX_ENGINE_CreateHandleV2(&handle_, bytes.data(), bytes.size(), &extra),
                      "AX_ENGINE_CreateHandleV2 with requested affinity");
                AX_ENGINE_NPU_SET_T observed = 0;
                check(AX_ENGINE_GetAffinity(handle_, &observed), "AX_ENGINE_GetAffinity");
                if (observed != affinity) throw std::runtime_error("Unexpected vNPU affinity");
            } else {
                check(AX_ENGINE_CreateHandle(&handle_, bytes.data(), bytes.size()), "AX_ENGINE_CreateHandle");
            }
            check(AX_ENGINE_GetGroupIOInfoCount(handle_, &groups_), "AX_ENGINE_GetGroupIOInfoCount");
            if (groups_ > 1) {
                check(AX_ENGINE_CreateContextV2(handle_, &context_), "AX_ENGINE_CreateContextV2");
                check(AX_ENGINE_GetGroupIOInfo(handle_, 0, &meta_), "AX_ENGINE_GetGroupIOInfo");
            } else {
                check(AX_ENGINE_CreateContext(handle_), "AX_ENGINE_CreateContext");
                check(AX_ENGINE_GetIOInfo(handle_, &meta_), "AX_ENGINE_GetIOInfo");
            }
            for (unsigned i = 0; i < meta_->nInputSize; ++i) {
                const auto &port = meta_->pInputs[i];
                if (std::find(external_inputs.begin(), external_inputs.end(), port.pName) != external_inputs.end()) {
                    AX_ENGINE_IO_BUFFER_T descriptor{};
                    descriptor.nSize = port.nSize;
                    inputs_.push_back(descriptor);
                } else {
                    allocate(inputs_, port.nSize);
                }
            }
            for (unsigned i = 0; i < meta_->nOutputSize; ++i)
                allocate(outputs_, meta_->pOutputs[i].nSize);
        } catch (...) {
            if (handle_) AX_ENGINE_DestroyHandle(handle_);
            throw;
        }
    }
    ~Layer() { AX_ENGINE_DestroyHandle(handle_); }

    void set_inputs(const std::string &folder) {
        for (unsigned i = 0; i < inputs_.size(); ++i) {
            const auto file = folder + "/" + meta_->pInputs[i].pName + ".bin";
            auto bytes = read_file(file);
            if (bytes.size() != inputs_[i].nSize) throw std::runtime_error("Size mismatch " + file);
            std::memcpy(inputs_[i].pVirAddr, bytes.data(), bytes.size());
        }
    }
    const char *input_name(unsigned i) const { return meta_->pInputs[i].pName; }
    unsigned input_count() const { return meta_->nInputSize; }
    void print_ports() const {
        const auto print = [](const char *direction, const AX_ENGINE_IOMETA_T &port) {
            std::cout << direction << " " << port.pName << " " << port.nSize << " "
                      << port.eDataType;
            for (unsigned i = 0; i < port.nShapeSize; ++i) std::cout << " " << port.pShape[i];
            std::cout << "\n";
        };
        for (unsigned i = 0; i < meta_->nInputSize; ++i) print("in", meta_->pInputs[i]);
        for (unsigned i = 0; i < meta_->nOutputSize; ++i) print("out", meta_->pOutputs[i]);
    }
    AX_ENGINE_IO_BUFFER_T &input(std::string_view name) { return inputs_.at(index(meta_->pInputs, inputs_.size(), name)); }
    AX_ENGINE_IO_BUFFER_T &output(std::string_view name) { return outputs_.at(index(meta_->pOutputs, outputs_.size(), name)); }
    void bind(AX_ENGINE_IO_BUFFER_T &port, const AX_ENGINE_IO_BUFFER_T &source, bool prefix = false) {
        if ((!prefix && port.nSize != source.nSize) || (prefix && port.nSize > source.nSize))
            throw std::runtime_error("Incompatible CMM binding size");
        port.phyAddr = source.phyAddr;
        port.pVirAddr = source.pVirAddr;
    }
    void run() {
        if (std::any_of(inputs_.begin(), inputs_.end(), [](const auto &input) { return input.pVirAddr == nullptr; }))
            throw std::runtime_error("Unbound model input");
        AX_ENGINE_IO_T io{};
        io.nInputSize = inputs_.size();
        io.nOutputSize = outputs_.size();
        io.pInputs = inputs_.data();
        io.pOutputs = outputs_.data();
        if (groups_ > 1)
            check(AX_ENGINE_RunGroupIOSync(handle_, context_, 0, &io), "AX_ENGINE_RunGroupIOSync");
        else
            check(AX_ENGINE_RunSync(handle_, &io), "AX_ENGINE_RunSync");
    }
    void save_output(const std::string &file, std::string_view tensor) {
        const auto &buffer = output(tensor);
        std::ofstream out(file, std::ios::binary);
        if (!out.write(static_cast<const char *>(buffer.pVirAddr), buffer.nSize))
            throw std::runtime_error("Unable to write " + file);
    }

private:
    static size_t index(const AX_ENGINE_IOMETA_T *tensors, size_t count, std::string_view name) {
        for (size_t i = 0; i < count; ++i) if (name == tensors[i].pName) return i;
        throw std::runtime_error("Missing tensor " + std::string(name));
    }
    void allocate(std::vector<AX_ENGINE_IO_BUFFER_T> &ports, unsigned bytes) {
        owned_.push_back(std::make_unique<Buffer>(bytes));
        ports.push_back(owned_.back()->io);
    }
    AX_ENGINE_HANDLE handle_ = nullptr;
    AX_ENGINE_CONTEXT_T context_{};
    AX_U32 groups_ = 0;
    AX_ENGINE_IO_INFO_T *meta_ = nullptr;
    std::vector<std::unique_ptr<Buffer>> owned_;
    std::vector<AX_ENGINE_IO_BUFFER_T> inputs_, outputs_;
};

inline double ms(Clock::duration value) {
    return std::chrono::duration<double, std::milli>(value).count();
}

}
