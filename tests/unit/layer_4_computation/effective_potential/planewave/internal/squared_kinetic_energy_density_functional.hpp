#pragma once

/**
 * SquaredKineticEnergyDensityFunctional — E = ∫ τ² d³r in Hartree: a test
 * functional of the kinetic energy density alone.
 *
 * Its only derivative is ∂e/∂τ, so whatever potential an evaluation ends up
 * with came through τ: the tests of how a derivative with respect to τ reaches
 * the potential, and the forces, read exactly that part.
 */

#include <cstddef>
#include <string>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"

namespace q3::test_support {

/// E = ∫ τ² d³r in Hartree, for a single spin channel.
class SquaredKineticEnergyDensityFunctional : public XCFunctional {
  public:
    [[nodiscard]] Real evaluate(ExchangeCorrelationEvaluation& evaluation) const override {
        const std::vector<Real>& kinetic_energy_density = evaluation.kinetic_energy_density(0);
        const Real point_volume = evaluation.whole_cell_grid().point_volume();
        Real energy = 0.0;
        std::vector<Real> derivative(kinetic_energy_density.size());
        for (std::size_t point = 0; point < derivative.size(); ++point) {
            energy += kinetic_energy_density[point] * kinetic_energy_density[point];
            // Rydberg per unit of τ: twice the Hartree derivative 2τ.
            derivative[point] = 4.0 * kinetic_energy_density[point];
        }
        evaluation.add_kinetic_energy_density_derivative(0, derivative);
        return 2.0 * energy * point_volume;
    }

    [[nodiscard]] std::string name() const override {
        return "squared-kinetic-energy-density";
    }

    /// It reads τ, and says so: a run then gives its core charge a τ of its own.
    [[nodiscard]] bool reads_kinetic_energy_density() const override {
        return true;
    }
};

} // namespace q3::test_support
