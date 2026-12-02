#pragma once

/**
 * RecordingExchangeCorrelationEvaluation — an ExchangeCorrelationEvaluation for
 * unit tests that holds its fields in memory and records what is pushed to it.
 *
 * It stands in for the plane-wave implementation wherever a test is about a
 * functional or a feature builder rather than about FFTs: the density is
 * whatever the test stores, the grid is whatever it declares, and every
 * derivative a functional adds is kept per spin channel for inspection.
 */

#include <stdexcept>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"

namespace q3 {

/// In-memory evaluation that records pushed derivatives and pointwise requests.
class RecordingExchangeCorrelationEvaluation : public ExchangeCorrelationEvaluation {
  public:
    RecordingExchangeCorrelationEvaluation(ExchangeCorrelationEvaluationGrid grid,
                                           std::vector<std::vector<Real>> density_by_spin)
        : grid_(grid)
        , density_by_spin_(std::move(density_by_spin))
        , density_derivative_by_spin(density_by_spin_.size(),
                                     std::vector<Real>(grid_.number_of_points(), 0.0)) {}

    [[nodiscard]] int number_of_spin_components() const override {
        return static_cast<int>(density_by_spin_.size());
    }
    [[nodiscard]] const std::vector<Real>& density(int spin_index) const override {
        return density_by_spin_[spin_index];
    }
    [[nodiscard]] const ExchangeCorrelationEvaluationVectorField&
    density_gradient(int /*spin_index*/) override {
        throw std::logic_error("RecordingExchangeCorrelationEvaluation holds no density gradient");
    }
    [[nodiscard]] const std::vector<Real>& kinetic_energy_density(int /*spin_index*/) override {
        throw std::logic_error("RecordingExchangeCorrelationEvaluation holds no kinetic density");
    }
    [[nodiscard]] const ExchangeCorrelationEvaluationGrid& whole_cell_grid() const override {
        return grid_;
    }
    void add_kinetic_energy_density_derivative(int /*spin_index*/,
                                               const std::vector<Real>& /*derivative*/) override {
        throw std::logic_error("RecordingExchangeCorrelationEvaluation holds no kinetic density");
    }
    [[nodiscard]] const std::vector<Vector3D>& atomic_positions() const override {
        return atomic_positions_;
    }
    [[nodiscard]] Real
    integrate_pointwise(const PointwiseExchangeCorrelation& /*kernel*/) override {
        ++number_of_pointwise_integrations;
        return pointwise_energy;
    }
    void add_position_derivative(const std::vector<Vector3D>& /*derivative*/) override {}

    void add_density_derivative(int spin_index, const std::vector<Real>& derivative) override {
        for (std::size_t point_index = 0; point_index < derivative.size(); ++point_index) {
            density_derivative_by_spin[spin_index][point_index] += derivative[point_index];
        }
    }
    void add_density_gradient_derivative(
        int /*spin_index*/,
        const ExchangeCorrelationEvaluationVectorField& /*derivative*/) override {
        ++number_of_gradient_derivatives;
    }

  private:
    ExchangeCorrelationEvaluationGrid grid_;
    std::vector<std::vector<Real>> density_by_spin_;
    std::vector<Vector3D> atomic_positions_;

  public:
    /// Sum of every density derivative pushed, per spin channel.
    std::vector<std::vector<Real>> density_derivative_by_spin;
    /// What integrate_pointwise() returns.
    Real pointwise_energy{0.0};
    int number_of_pointwise_integrations{0};
    int number_of_gradient_derivatives{0};
};

} // namespace q3
