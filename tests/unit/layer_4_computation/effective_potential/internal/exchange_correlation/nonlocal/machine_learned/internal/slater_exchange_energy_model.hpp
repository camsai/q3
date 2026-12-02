#pragma once

/**
 * SlaterExchangeEnergyModel — LDA exchange written as a "model", for tests.
 *
 *     E = −(3/4)(3/π)^(1/3) · w · Σ_i ρ(i)^(4/3)                      [Hartree]
 *     ∂E/∂ρ(i) = −(3/π)^(1/3) · w · ρ(i)^(1/3)
 *
 * The unpolarized Dirac-Slater exchange energy, evaluated the way a learned
 * model is: from the whole-grid `density` tensor, returning the energy and its
 * gradient per grid value. Its potential is known exactly, −(3/π)^(1/3) ρ^(1/3)
 * Hartree, so it checks every conversion on the path from a model's output to
 * V_xc: the Hartree → Rydberg factor and the division by the point volume.
 */

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"

namespace q3 {

/// Unpolarized LDA exchange as a whole-grid energy model.
class SlaterExchangeEnergyModel : public MachineLearnedEnergyModel {
  public:
    [[nodiscard]] MachineLearnedEnergyModelOutput
    evaluate(const NamedTensorSet& features) const override {
        const NamedTensor& density = features.at("density");
        if (density.shape[0] != 1) {
            throw std::invalid_argument("SlaterExchangeEnergyModel is unpolarized");
        }
        const NamedTensor& lattice = features.at("lattice_vectors");
        const std::vector<double>& rows = lattice.values;
        const double cell_volume = std::abs(Matrix3x3({rows[0], rows[1], rows[2]},
                                                      {rows[3], rows[4], rows[5]},
                                                      {rows[6], rows[7], rows[8]})
                                                .determinant());
        const double weight = cell_volume / static_cast<double>(density.values.size());
        const double prefactor = std::cbrt(3.0 / constants::pi);

        MachineLearnedEnergyModelOutput output;
        NamedTensor gradient;
        gradient.name = "density";
        gradient.shape = density.shape;
        gradient.values.resize(density.values.size());
        for (std::size_t point_index = 0; point_index < density.values.size(); ++point_index) {
            const double cube_root = std::cbrt(density.values[point_index]);
            output.energy -= 0.75 * prefactor * weight * cube_root * density.values[point_index];
            gradient.values[point_index] = -prefactor * weight * cube_root;
        }
        output.feature_gradients.add(std::move(gradient));
        return output;
    }
};

} // namespace q3
