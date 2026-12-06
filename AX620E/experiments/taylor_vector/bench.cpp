#include "board_layer.hpp"
#include <array>
#include <numeric>
#include <random>

struct Sample {
    int round, position, n;
    long long ns;
};

int main() {
    try {
        vl_board::Device device;
        std::array<std::unique_ptr<vl_board::Layer>, 19> models;
        std::array<int, 19> order;
        std::iota(order.begin(), order.end(), 0);
        for (int i : order) {
            const int n = i + 2;
            std::string dir = "n" + std::string(n < 10 ? "0" : "") + std::to_string(n);
            models[i] = std::make_unique<vl_board::Layer>(dir + "/build/compiled.axmodel");
            auto& layer = *models[i];
            for (int j = 0; j < 2; ++j) {
                layer.set_inputs(dir + "/sample" + std::to_string(j));
                layer.run();
                layer.save_output(dir + "/y" + std::to_string(j) + ".bin", "y");
            }
            layer.set_inputs(dir + "/sample0");
            for (int warmup = 0; warmup < 10; ++warmup) layer.run();
        }
        std::mt19937 rng(620);
        std::vector<Sample> samples;
        samples.reserve(20 * order.size());
        for (int round = 0; round < 20; ++round) {
            std::shuffle(order.begin(), order.end(), rng);
            for (int pos = 0; pos < static_cast<int>(order.size()); ++pos) {
                const int i = order[pos];
                // Give every measurement the same warm-model condition after a switch.
                models[i]->run();
                const auto start = vl_board::Clock::now();
                models[i]->run();
                const auto end = vl_board::Clock::now();
                samples.push_back({round + 1, pos + 1, i + 2,
                    std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()});
            }
        }
        std::cout << "round,position,n,ns\n";
        for (const auto& s : samples)
            std::cout << s.round << ',' << s.position << ',' << s.n << ',' << s.ns << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
