#pragma once

#include "actor_checkpoint.h"
#include <type_traits>

namespace learning_to_fly {

template <typename Model, typename Visitor>
void visit_dense_weights(Model& model, Visitor& visitor) {
    auto visit_matrix = [&](auto& matrix) {
        using Matrix = std::remove_cv_t<std::remove_reference_t<decltype(matrix)>>;
        for (typename Matrix::TI row = 0; row < Matrix::ROWS; ++row)
            for (typename Matrix::TI col = 0; col < Matrix::COLS; ++col)
                visitor(matrix, row, col);
    };
    visit_matrix(model.content.weights.parameters);
    visit_matrix(model.content.biases.parameters);
    if constexpr (!std::is_same_v<typename Model::NEXT_MODULE,
                                  rlt::nn_models::sequential::OutputModule>) {
        visit_dense_weights(model.next_module, visitor);
    }
}

template <typename Model>
bool save_original_mlp(const Model& model, const std::filesystem::path& path) {
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    std::ofstream stream(path);
    stream << "original-mlp-v1 " << Model::INPUT_DIM << " " << Model::OUTPUT_DIM << "\n";
    return rnn::write_checkpoint_parameters<typename Model::T>(stream, [&](auto emit) {
        auto save = [&](const auto& matrix, auto row, auto col) {
            emit(rlt::get(matrix, row, col));
        };
        visit_dense_weights(model, save);
    });
}

template <typename Model>
bool load_original_mlp(Model& model, const std::filesystem::path& path) {
    std::ifstream stream(path);
    std::string format;
    unsigned input = 0, output = 0;
    if (!(stream >> format >> input >> output) || format != "original-mlp-v1" ||
        input != Model::INPUT_DIM || output != Model::OUTPUT_DIM) return false;
    std::size_t count = 0;
    auto count_fn = [&](const auto&, auto, auto) { ++count; };
    visit_dense_weights(model, count_fn);
    std::vector<typename Model::T> values;
    if (!rnn::read_checkpoint_parameters(stream, values, count)) return false;
    auto position = values.begin();
    auto apply = [&](auto& matrix, auto row, auto col) {
        rlt::set(matrix, row, col, *position++);
    };
    visit_dense_weights(model, apply);
    return true;
}
}
