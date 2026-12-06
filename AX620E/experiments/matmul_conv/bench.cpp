#include "board_layer.hpp"

namespace fs = std::filesystem;
using vl_board::Layer;
using vl_board::Clock;

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: bench model-directory [paired-model-directory]\n";
        return 1;
    }
    try {
        vl_board::Device device;
        std::vector<std::unique_ptr<Layer>> layers;
        std::vector<std::string> dirs(argv + 1, argv + argc);
        for (const auto& dir : dirs) {
            auto layer = std::make_unique<Layer>(dir + "/build/compiled.axmodel");
            std::cout << "ports " << dir << "\n";
            layer->print_ports();
            for (int i = 0; fs::is_directory(dir + "/sample" + std::to_string(i)); ++i) {
                layer->set_inputs(dir + "/sample" + std::to_string(i));
                layer->run();
                layer->save_output(dir + "/out" + std::to_string(i) + ".bin", "y");
            }
            layer->set_inputs(dir + "/sample0");
            layers.push_back(std::move(layer));
        }
        // Alternate AB and BA. Keep allocation, loading, warmup and logging outside timing.
        for (int round = 0; round < 6; ++round) {
            for (size_t pos = 0; pos < layers.size(); ++pos) {
                size_t index = round % 2 ? layers.size() - 1 - pos : pos;
                Layer& layer = *layers[index];
                for (int i = 0; i < 20; ++i) layer.run();
                std::vector<long long> samples(100);
                for (auto& ns : samples) {
                    const auto start = Clock::now();
                    layer.run();
                    ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
                }
                for (size_t i = 0; i < samples.size(); ++i)
                    std::cout << "time," << dirs[index] << "," << round << "," << i << "," << samples[i] << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
