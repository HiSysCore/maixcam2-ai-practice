#include <array>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

#include <sys/prctl.h>
#include <unistd.h>

#include "board_layer.hpp"

int main(int argc, char **argv) {
    try {
        if (argc != 2) throw std::runtime_error("Expected the vision model directory");
        const auto parent = getppid();
        if (parent == 1 || prctl(PR_SET_PDEATHSIG, SIGTERM) || getppid() != parent)
            throw std::runtime_error("Cannot attach projections to the image worker");
        const int data_fd = dup(STDOUT_FILENO);
        if (data_fd < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
            throw std::runtime_error("Cannot open the vision projection pipe");
        std::unique_ptr<FILE, decltype(&fclose)> output(fdopen(data_fd, "wb"), fclose);
        if (!output) throw std::runtime_error("Cannot write projection output");
        std::ios::sync_with_stdio(false);

        const std::filesystem::path directory(argv[1]);
        const bool embedded_weights = std::filesystem::is_regular_file(directory / "projection0.axmodel");
        std::ifstream weights;
        if (!embedded_weights) {
            weights.open(directory / "weights.bf16", std::ios::binary);
            if (!weights) throw std::runtime_error("Missing vision projection weights");
        }
        vl_board::Device device;
        std::array<std::unique_ptr<vl_board::Layer>, 6> models;
        std::unique_ptr<vl_board::Layer> attention;
        constexpr size_t transformer_projections = 24 * 4;
        constexpr size_t projection_count = transformer_projections + 2;
        size_t projection_index = 0;
        const auto read_input = [](vl_board::Layer &layer, const char *name) {
            const auto &port = layer.input(name);
            if (!std::cin.read(static_cast<char *>(port.pVirAddr), port.nSize))
                throw std::runtime_error("Incomplete vision input");
        };
        for (int id; (id = std::cin.get()) != std::char_traits<char>::eof();) {
            constexpr int attention_id = 6;
            if (id > attention_id) throw std::runtime_error("Invalid vision operation ID");
            std::unique_ptr<vl_board::Layer> projection;
            vl_board::Layer *model;
            if (id == attention_id) {
                if (!attention)
                    attention = std::make_unique<vl_board::Layer>((directory / "attention.axmodel").string());
                model = attention.get();
                for (auto name : {"query", "key", "value"}) read_input(*model, name);
            } else if (embedded_weights) {
                const auto expected = projection_index < transformer_projections
                    ? projection_index % 4 : 4 + projection_index - transformer_projections;
                if (projection_index >= projection_count || static_cast<size_t>(id) != expected)
                    throw std::runtime_error("Unexpected vision projection order");
                const auto filename = "projection" + std::to_string(projection_index++) + ".axmodel";
                projection = std::make_unique<vl_board::Layer>((directory / filename).string());
                model = projection.get();
                read_input(*model, "input");
            } else {
                auto &kernel = models[id];
                if (!kernel) {
                    const auto path = directory / ("linear" + std::to_string(id) + ".axmodel");
                    kernel = std::make_unique<vl_board::Layer>(path.string());
                }
                model = kernel.get();
                read_input(*model, "x");
                const auto &y = model->input("y");
                if (!weights.read(static_cast<char *>(y.pVirAddr), y.nSize))
                    throw std::runtime_error("Incomplete vision projection weights");
            }
            model->run();
            const auto &result = model->output("output");
            if (fwrite(result.pVirAddr, 1, result.nSize, output.get()) != result.nSize || fflush(output.get()))
                throw std::runtime_error("Cannot return vision projection output");
        }
        if (embedded_weights && projection_index != projection_count)
            throw std::runtime_error("Incomplete vision projection sequence");
        if (!embedded_weights && weights.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Unused vision projection weights");
        return 0;
    } catch (const std::exception &exc) {
        std::cerr << exc.what() << '\n';
        return 1;
    }
}
