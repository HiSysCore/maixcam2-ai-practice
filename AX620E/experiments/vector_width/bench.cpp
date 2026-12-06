#include "board_layer.hpp"
#include <array>
#include <numeric>
#include <random>

using vl_board::Clock;

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    try {
        vl_board::Device device;
        const unsigned seed = std::stoul(argv[1]);
        std::mt19937 rng(seed);
        std::vector<std::string> names(argv + 2, argv + argc);
        std::vector<std::unique_ptr<vl_board::Layer>> models;
        std::vector<size_t> order(names.size());
        std::iota(order.begin(), order.end(), 0);
        for (const auto& name : names) {
            auto model = std::make_unique<vl_board::Layer>(name + "/build/compiled.axmodel");
            if (std::filesystem::is_directory(name + "/check")) {
                model->set_inputs(name + "/check");
                model->run();
                model->save_output(name + "/check_y.bin", "y");
            }
            model->set_inputs(name + "/input");
            for (int warmup = 0; warmup < 8; ++warmup) model->run();
            model->save_output(name + "/y.bin", "y");
            models.push_back(std::move(model));
        }
        std::ostringstream log;
        for (int round = 0; round < 24; ++round) {
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t i : order) {
                for (int j = 0; j < 2; ++j) models[i]->run();
                std::array<long long, 5> samples;
                for (auto& ns : samples) {
                    const auto start = Clock::now();
                    models[i]->run();
                    const auto end = Clock::now();
                    ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
                }
                for (size_t j = 0; j < samples.size(); ++j)
                    log << seed << ',' << round << ',' << names[i] << ',' << j << ',' << samples[j] << '\n';
            }
        }
        std::cout << log.str();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
