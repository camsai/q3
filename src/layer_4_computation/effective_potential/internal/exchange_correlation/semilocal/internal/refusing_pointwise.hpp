#pragma once

/**
 * RefusingPointwiseExchangeCorrelation — a pointwise functional that
 * stops the run when it is used, saying why.
 *
 * A variant of PointwiseExchangeCorrelation for a consumer that must be handed
 * one where the run's functional has none it can evaluate. The PAW one-center
 * conventions are: one that rebuilds a dataset's atomic reference state is
 * handed this when the run's functional reads the kinetic energy density, and
 * gets one clear message instead of a wrong reference built from another
 * functional, while the absolute convention evaluates nothing and never
 * touches it.
 */

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"

namespace q3 {

/// Every evaluation and every query that picks one refuses, with one reason.
class RefusingPointwiseExchangeCorrelation : public PointwiseExchangeCorrelation {
  public:
    /// `reason` is the whole message every use throws.
    explicit RefusingPointwiseExchangeCorrelation(std::string reason)
        : reason_(std::move(reason)) {}

    /// Refused.
    void compute(const std::vector<Real>& /*density*/,
                 std::vector<Real>& /*exchange_correlation_potential*/,
                 std::vector<Real>& /*exchange_correlation_energy_density*/) const override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    void compute_spin(const std::vector<Real>& /*density_up*/,
                      const std::vector<Real>& /*density_down*/,
                      std::vector<Real>& /*exchange_correlation_potential_up*/,
                      std::vector<Real>& /*exchange_correlation_potential_down*/,
                      std::vector<Real>& /*exchange_correlation_energy_density*/) const override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    void compute_gradient_corrected(
        const std::vector<Real>& /*density*/,
        const std::vector<Real>& /*gradient_density_squared*/,
        std::vector<Real>& /*exchange_correlation_potential*/,
        std::vector<Real>& /*gradient_correction_density*/,
        std::vector<Real>& /*exchange_correlation_energy_density*/) const override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    void compute_gradient_corrected_spin(
        const std::vector<Real>& /*density_up*/,
        const std::vector<Real>& /*density_down*/,
        const std::vector<Real>& /*gradient_squared_up_up*/,
        const std::vector<Real>& /*gradient_up_dot_gradient_down*/,
        const std::vector<Real>& /*gradient_squared_down_down*/,
        std::vector<Real>& /*exchange_correlation_potential_up*/,
        std::vector<Real>& /*exchange_correlation_potential_down*/,
        std::vector<Real>& /*gradient_correction_up_up*/,
        std::vector<Real>& /*gradient_correction_up_down*/,
        std::vector<Real>& /*gradient_correction_down_down*/,
        std::vector<Real>& /*exchange_correlation_energy_density*/) const override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    void compute_exchange_correlation_kernel(
        const std::vector<Real>& /*density*/,
        std::vector<Real>& /*exchange_correlation_kernel*/) const override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    void compute_exchange_correlation_kernel_spin(
        const std::vector<Real>& /*density_up*/,
        const std::vector<Real>& /*density_down*/,
        std::vector<Real>& /*kernel_up_up*/,
        std::vector<Real>& /*kernel_up_down*/,
        std::vector<Real>& /*kernel_down_down*/) const override {
        throw std::runtime_error(reason_);
    }

    /// Refused: which routine a caller picks by it does not matter here.
    [[nodiscard]] bool requires_density_gradient() const override {
        throw std::runtime_error(reason_);
    }

    /// Refused: which routine a caller picks by it does not matter here.
    [[nodiscard]] int number_of_spin_components() const override {
        throw std::runtime_error(reason_);
    }

  private:
    std::string reason_;
};

} // namespace q3
