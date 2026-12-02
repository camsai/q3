#pragma once

/**
 * DetachedExchangeCorrelationEvaluationKineticEnergyDensity — τ computed beforehand, for an
 * evaluation that is not fed back into the Hamiltonian.
 *
 * Holds τ built from converged orbitals (PlanewaveKineticEnergyDensityAccumulator)
 * and collects whatever ∂e/∂τ a functional returns. Nothing here applies that
 * derivative: this is the object behind a one-shot energy evaluation on a fixed
 * density, where only the energy is used. The derivative is kept and exposed so
 * that the same evaluation can be inspected, and later handed to a Hamiltonian
 * that knows the meta-GGA term.
 */

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/kinetic_energy_density/init.hpp"

namespace q3 {

/// τ held in memory, with the derivative a functional returned for it.
class DetachedExchangeCorrelationEvaluationKineticEnergyDensity
    : public ExchangeCorrelationEvaluationKineticEnergyDensity {
  public:
    /// Hold `kinetic_energy_density_by_spin`, [spin_index][grid_index].
    explicit DetachedExchangeCorrelationEvaluationKineticEnergyDensity(
        std::vector<std::vector<Real>> kinetic_energy_density_by_spin)
        : kinetic_energy_density_by_spin_(std::move(kinetic_energy_density_by_spin))
        , derivative_by_spin_(kinetic_energy_density_by_spin_.size()) {
        for (std::size_t spin = 0; spin < kinetic_energy_density_by_spin_.size(); ++spin) {
            derivative_by_spin_[spin].assign(kinetic_energy_density_by_spin_[spin].size(), 0.0);
        }
    }

    /// The stored τ of one spin channel.
    [[nodiscard]] const std::vector<Real>& values(int spin_index) const override {
        return kinetic_energy_density_by_spin_[static_cast<std::size_t>(spin_index)];
    }

    /// Accumulate ∂e/∂τ of one spin channel.
    void add_derivative(int spin_index, const std::vector<Real>& derivative) override {
        std::vector<Real>& total = derivative_by_spin_[static_cast<std::size_t>(spin_index)];
        if (derivative.size() != total.size()) {
            throw std::invalid_argument(
                "A kinetic-energy-density derivative must cover the grid: expected " +
                std::to_string(total.size()) + " values, got " + std::to_string(derivative.size()));
        }
        for (std::size_t point = 0; point < total.size(); ++point) {
            total[point] += derivative[point];
        }
    }

    /// Everything add_derivative() received, [spin_index][grid_index].
    [[nodiscard]] const std::vector<std::vector<Real>>& derivative_by_spin() const {
        return derivative_by_spin_;
    }

  private:
    std::vector<std::vector<Real>> kinetic_energy_density_by_spin_;
    std::vector<std::vector<Real>> derivative_by_spin_;
};

} // namespace q3
