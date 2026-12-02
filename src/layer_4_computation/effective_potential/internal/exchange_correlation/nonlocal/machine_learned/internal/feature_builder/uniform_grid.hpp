#pragma once

/**
 * UniformGridExchangeCorrelationFeatureBuilder — the density on the whole
 * uniform grid, as it is.
 *
 * For a model that reads the density everywhere at once and does its own
 * non-local operations on it (convolutions, graph or attention layers over grid
 * points). It passes two tensors:
 *
 *   density          (number_of_spin_components, d1, d2, d3), electrons per bohr³
 *   lattice_vectors  (3, 3), bohr, one lattice vector per row
 *
 * Grid point (i1, i2, i3) of the density sits at
 * (i1/d1)·a1 + (i2/d2)·a2 + (i3/d3)·a3; the grid is periodic in all three
 * directions and every point has the weight cell_volume / (d1·d2·d3). The
 * density includes the core charge of a nonlinear core correction.
 *
 * Only the gradient with respect to `density` is read back. With E a function
 * of the grid values, ∂E/∂ρ_i is the functional derivative times the point's
 * weight, so pull_back() divides by that weight before adding it to the
 * potential. The gradient with respect to `lattice_vectors` is the strain
 * derivative; nothing consumes it yet, so the stress is not available.
 */

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"

namespace q3 {

/// Features for a model that reads the whole-cell density on the uniform grid.
class UniformGridExchangeCorrelationFeatureBuilder : public ExchangeCorrelationFeatureBuilder {
  public:
    /// The `density` and `lattice_vectors` tensors for the whole cell.
    [[nodiscard]] NamedTensorSet build(ExchangeCorrelationEvaluation& evaluation) const override {
        const ExchangeCorrelationEvaluationGrid& grid = evaluation.whole_cell_grid();
        const std::size_t number_of_points = grid.number_of_points();
        const int spin_components = evaluation.number_of_spin_components();

        NamedTensor density;
        density.name = "density";
        density.shape = {static_cast<std::size_t>(spin_components),
                         static_cast<std::size_t>(grid.dimensions()[0]),
                         static_cast<std::size_t>(grid.dimensions()[1]),
                         static_cast<std::size_t>(grid.dimensions()[2])};
        density.values.reserve(static_cast<std::size_t>(spin_components) * number_of_points);
        for (int spin_index = 0; spin_index < spin_components; ++spin_index) {
            const std::vector<Real>& channel = evaluation.density(spin_index);
            density.values.insert(density.values.end(), channel.begin(), channel.end());
        }

        NamedTensor lattice_vectors;
        lattice_vectors.name = "lattice_vectors";
        lattice_vectors.shape = {3, 3};
        for (int vector_index = 0; vector_index < 3; ++vector_index) {
            const Vector3D& lattice_vector = grid.lattice_vectors()[vector_index];
            lattice_vectors.values.push_back(lattice_vector.x);
            lattice_vectors.values.push_back(lattice_vector.y);
            lattice_vectors.values.push_back(lattice_vector.z);
        }

        NamedTensorSet features;
        features.add(std::move(density));
        features.add(std::move(lattice_vectors));
        return features;
    }

    /// Add the gradient with respect to `density`, per unit point volume, to the potential.
    void pull_back(const NamedTensorSet& feature_gradients,
                   ExchangeCorrelationEvaluation& evaluation) const override {
        const ExchangeCorrelationEvaluationGrid& grid = evaluation.whole_cell_grid();
        const std::size_t number_of_points = grid.number_of_points();
        const int spin_components = evaluation.number_of_spin_components();
        const Real point_volume = grid.point_volume();

        const NamedTensor& density_gradient = feature_gradients.at("density");
        density_gradient.require_number_of_values(static_cast<std::size_t>(spin_components) *
                                                  number_of_points);

        std::vector<Real> derivative(number_of_points);
        for (int spin_index = 0; spin_index < spin_components; ++spin_index) {
            const std::size_t offset = static_cast<std::size_t>(spin_index) * number_of_points;
            for (std::size_t point_index = 0; point_index < number_of_points; ++point_index) {
                derivative[point_index] =
                    density_gradient.values[offset + point_index] / point_volume;
            }
            evaluation.add_density_derivative(spin_index, derivative);
        }
    }
};

} // namespace q3
