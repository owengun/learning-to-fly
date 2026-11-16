#pragma once

#include <cmath>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

namespace learning_to_fly::rnn {

template <typename T, typename VisitorFn>
bool write_checkpoint_parameters(std::ostream& stream, VisitorFn&& visit) {
    stream.precision(std::numeric_limits<T>::max_digits10);
    visit([&](T value) { stream << value << '\n'; });
    stream.flush();
    return stream.good();
}

template <typename T>
bool read_checkpoint_parameters(std::istream& stream,
                                std::vector<T>& values,
                                std::size_t expected_count) {
    values.clear();
    values.reserve(expected_count);
    for (std::size_t i = 0; i < expected_count; ++i) {
        T value{};
        if (!(stream >> value) || !std::isfinite(value)) return false;
        values.push_back(value);
    }
    std::string extra;
    return !(stream >> extra);
}

template <typename Actor>
void update_target(Actor& target, const Actor& source, float polyak) {
    // Blend all parameters, including every gate, without copying live state.
    std::vector<float> source_weights;
    Actor::visit_parameters(source, [&](float value) { source_weights.push_back(value); });
    auto weight = source_weights.begin();
    Actor::visit_parameters(target, [&](float& value) {
        value = polyak * value + (1 - polyak) * *weight++;
    });
}

template <typename Actor>
bool save_actor(const Actor& actor, const std::filesystem::path& path) {
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path);
    file << "recurrent-actor-v1 " << Actor::name << '\n';
    return write_checkpoint_parameters<float>(file, [&](auto emit) {
        Actor::visit_parameters(actor, emit);
    });
}

template <typename Actor>
bool load_actor(Actor& actor, const std::filesystem::path& path) {
    std::ifstream file(path);
    std::string format, kind;
    file >> format >> kind;
    if (format == "18" && kind == "32" && std::string(Actor::name) == "vanilla") {
        unsigned output_dim = 0;
        if (!(file >> output_dim) || output_dim != 4) return false;
    } else if (format != "recurrent-actor-v1" || kind != Actor::name) {
        return false;
    }

    Actor loaded;
    std::size_t count = 0;
    Actor::visit_parameters(loaded, [&](float) { ++count; });
    std::vector<float> values;
    if (!read_checkpoint_parameters(file, values, count)) return false;
    auto position = values.begin();
    Actor::visit_parameters(loaded, [&](float& value) { value = *position++; });
    loaded.reset();
    actor = loaded;
    return true;
}

}
