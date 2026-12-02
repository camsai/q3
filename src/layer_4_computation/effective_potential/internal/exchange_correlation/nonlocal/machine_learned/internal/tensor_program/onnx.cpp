#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/tensor_program/onnx.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor.hpp"

namespace q3 {

/// The ONNX Runtime objects behind one loaded graph.
struct OnnxTensorProgram::Session {
    explicit Session(const std::string& bytes)
        : environment(ORT_LOGGING_LEVEL_WARNING, "q3")
        , session(environment, bytes.data(), bytes.size(), Ort::SessionOptions()) {
        Ort::AllocatorWithDefaultOptions allocator;
        for (std::size_t index = 0; index < session.GetInputCount(); ++index) {
            input_names.emplace_back(session.GetInputNameAllocated(index, allocator).get());
        }
        for (std::size_t index = 0; index < session.GetOutputCount(); ++index) {
            output_names.emplace_back(session.GetOutputNameAllocated(index, allocator).get());
        }
    }

    Ort::Env environment;
    Ort::Session session;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
};

OnnxTensorProgram::OnnxTensorProgram(const MachineLearnedModelContents& contents) {
    try {
        session_ = std::make_unique<Session>(contents.bytes());
    } catch (const Ort::Exception& error) {
        throw std::runtime_error("ONNX Runtime could not load the model '" + contents.file_path() +
                                 "': " + error.what());
    }
}

OnnxTensorProgram::~OnnxTensorProgram() = default;

NamedTensorSet OnnxTensorProgram::run(const NamedTensorSet& inputs) const {
    const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::vector<std::vector<std::int64_t>> shapes;
    std::vector<std::vector<std::int64_t>> integer_values;
    std::vector<Ort::Value> values;
    std::vector<const char*> input_names;
    shapes.reserve(session_->input_names.size());
    integer_values.reserve(session_->input_names.size());
    for (const std::string& name : session_->input_names) {
        // at() names the tensors that are present when the graph asks for one that is not.
        const NamedTensor& tensor = inputs.at(name);
        shapes.emplace_back(tensor.shape.begin(), tensor.shape.end());
        // ONNX Runtime borrows each buffer for the duration of Run() and does not write to it.
        if (tensor.holds_integers) {
            integer_values.emplace_back(tensor.values.begin(), tensor.values.end());
            values.push_back(Ort::Value::CreateTensor<std::int64_t>(memory,
                                                                    integer_values.back().data(),
                                                                    integer_values.back().size(),
                                                                    shapes.back().data(),
                                                                    shapes.back().size()));
        } else {
            values.push_back(
                Ort::Value::CreateTensor<double>(memory,
                                                 const_cast<double*>(tensor.values.data()),
                                                 tensor.values.size(),
                                                 shapes.back().data(),
                                                 shapes.back().size()));
        }
        input_names.push_back(name.c_str());
    }
    std::vector<const char*> output_names;
    for (const std::string& name : session_->output_names) {
        output_names.push_back(name.c_str());
    }

    std::vector<Ort::Value> results;
    try {
        results = session_->session.Run(Ort::RunOptions{nullptr},
                                        input_names.data(),
                                        values.data(),
                                        values.size(),
                                        output_names.data(),
                                        output_names.size());
    } catch (const Ort::Exception& error) {
        throw std::runtime_error(std::string("ONNX Runtime failed to evaluate the model: ") +
                                 error.what());
    }

    NamedTensorSet outputs;
    for (std::size_t index = 0; index < results.size(); ++index) {
        const Ort::TensorTypeAndShapeInfo information = results[index].GetTensorTypeAndShapeInfo();
        if (information.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) {
            throw std::runtime_error(
                "The model's output '" + session_->output_names[index] +
                "' is not double precision. Export the model in float64 throughout: an exporter "
                "that narrows part of it to single precision leaves an energy good to about seven "
                "digits.");
        }
        NamedTensor tensor;
        tensor.name = session_->output_names[index];
        for (std::int64_t extent : information.GetShape()) {
            tensor.shape.push_back(static_cast<std::size_t>(extent));
        }
        const double* data = results[index].GetTensorData<double>();
        tensor.values.assign(data, data + information.GetElementCount());
        outputs.add(std::move(tensor));
    }
    return outputs;
}

} // namespace q3
