#pragma once

/**
 * NeighbourCouplingEnergyModel — an analytic stand-in for a non-local learned
 * model, for tests.
 *
 *     E = coupling · w · Σ_σ Σ_i ρ_σ(i) · ρ_σ(i + a1-neighbour)        [Hartree]
 *
 * with w the volume of one grid point and the neighbour taken periodically
 * along the first lattice vector. The energy at a point depends on the density
 * at another point, so no point-by-point functional can reproduce it -- which
 * is the property the whole-cell path exists for -- and its gradient is known
 * in closed form:
 *
 *     ∂E/∂ρ_σ(i) = coupling · w · (ρ_σ(i + neighbour) + ρ_σ(i − neighbour))
 *
 * It reads the `density` and `lattice_vectors` features of
 * UniformGridExchangeCorrelationFeatureBuilder.
 */

#include <cmath>
#include <cstddef>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"

namespace q3 {

/// E = coupling · w · Σ ρ(i) ρ(i + neighbour along a1), with its exact gradient.
class NeighbourCouplingEnergyModel : public MachineLearnedEnergyModel {
  public:
    explicit NeighbourCouplingEnergyModel(double coupling) : coupling_(coupling) {}

    [[nodiscard]] MachineLearnedEnergyModelOutput
    evaluate(const NamedTensorSet& features) const override {
        const NamedTensor& density = features.at("density");
        const NamedTensor& lattice = features.at("lattice_vectors");
        const std::size_t spin_components = density.shape[0];
        const std::size_t dimension_1 = density.shape[1];
        const std::size_t plane = density.shape[2] * density.shape[3];
        const std::size_t points = dimension_1 * plane;
        const std::vector<double>& rows = lattice.values;
        const double cell_volume = std::abs(Matrix3x3({rows[0], rows[1], rows[2]},
                                                      {rows[3], rows[4], rows[5]},
                                                      {rows[6], rows[7], rows[8]})
                                                .determinant());
        const double weight = coupling_ * cell_volume / static_cast<double>(points);

        MachineLearnedEnergyModelOutput output;
        NamedTensor gradient;
        gradient.name = "density";
        gradient.shape = density.shape;
        gradient.values.assign(density.values.size(), 0.0);
        for (std::size_t spin_index = 0; spin_index < spin_components; ++spin_index) {
            const double* channel = density.values.data() + spin_index * points;
            double* channel_gradient = gradient.values.data() + spin_index * points;
            for (std::size_t index_1 = 0; index_1 < dimension_1; ++index_1) {
                const std::size_t next = (index_1 + 1) % dimension_1;
                for (std::size_t offset = 0; offset < plane; ++offset) {
                    const std::size_t here = index_1 * plane + offset;
                    const std::size_t neighbour = next * plane + offset;
                    output.energy += weight * channel[here] * channel[neighbour];
                    channel_gradient[here] += weight * channel[neighbour];
                    channel_gradient[neighbour] += weight * channel[here];
                }
            }
        }
        output.feature_gradients.add(std::move(gradient));
        return output;
    }

  private:
    double coupling_;
};

} // namespace q3
