#pragma once

/**
 * MachineLearnedTensorProgram — a loaded computation: named tensors in, named
 * tensors out.
 *
 * The primitive an inference-only runtime provides. ONNX Runtime, an
 * ahead-of-time compiled PyTorch export and a vendor's own library all do this
 * one thing -- evaluate a fixed graph -- and none of them differentiates it.
 * A runtime of that kind implements this class and nothing else:
 * GradientExportedEnergyModel turns any tensor program whose outputs include
 * the energy and its gradients into a MachineLearnedEnergyModel.
 *
 * A runtime that differentiates at run time (TorchScript) has no use for it and
 * implements MachineLearnedEnergyModel directly.
 *
 * Tensors are double precision in both directions. An implementation refuses a
 * program that returns anything else: an exporter that silently narrowed the
 * model to single precision yields an energy good to seven digits, which an SCF
 * converging to 1e-10 Ry cannot use and would not report.
 */

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"

namespace q3 {

/// A fixed computation from named input tensors to named output tensors.
class MachineLearnedTensorProgram {
  public:
    virtual ~MachineLearnedTensorProgram() = default;

    /**
     * Evaluate the program. `inputs` must hold every tensor the program reads,
     * under the name the program declares; tensors it does not read are ignored.
     */
    [[nodiscard]] virtual NamedTensorSet run(const NamedTensorSet& inputs) const = 0;
};

} // namespace q3
