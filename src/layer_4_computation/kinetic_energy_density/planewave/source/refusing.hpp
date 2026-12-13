#pragma once

/**
 * RefusingPlanewaveKineticEnergyDensitySource — the τ source of a run
 * that cannot serve a functional that reads τ, saying why.
 *
 * What a functional that reads τ is offered where τ cannot be had, for the
 * first reason a dataset of the run gives
 * (Pseudopotential::kinetic_energy_density_refusal()) or the checkpoint does:
 * an ultrasoft dataset, whose τ would lack the augmentation part (alone, or
 * beside PAW datasets, whose τ has it); a PAW dataset whose core τ cannot be
 * built; a norm-conserving dataset with a core charge beside PAW or ultrasoft
 * ones, since that charge comes with no τ of its own; and a non-self-consistent
 * pass whose checkpoint carries no v_τ. A functional that
 * does not read τ never sees it (it gets the null source instead), so it costs
 * such a run nothing. One that does is stopped by its first use -- the first
 * evaluation of the functional, or giving v_τ to the first solve --
 * with the reason.
 */

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/init.hpp"

namespace q3 {

/// Refuses every use, with the reason it was built with.
class RefusingPlanewaveKineticEnergyDensitySource : public PlanewaveKineticEnergyDensitySource {
  public:
    /// Refuse with `reason`.
    explicit RefusingPlanewaveKineticEnergyDensitySource(std::string reason)
        : reason_(std::move(reason)) {}

    /// Refused.
    [[nodiscard]] const std::vector<Real>& values(int /*spin_index*/) const override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    void add_derivative(int /*spin_index*/, const std::vector<Real>& /*derivative*/) override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    void
    orbitals_changed(const std::vector<std::vector<Real>>& /*orbital_density_by_spin*/) override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    [[nodiscard]] Real residual() const override {
        throw std::runtime_error(reason_);
    }

    /// Refused: the functional cannot be evaluated.
    void begin_evaluation() override {
        throw std::runtime_error(reason_);
    }

    /// Refused: there is no v_τ to solve with.
    void hand_kinetic_potential_to(PlanewaveDiagonalizer& /*diagonalizer*/,
                                   int /*spin_index*/) const override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    [[nodiscard]] Real potential_energy() const override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    void last_evaluation(std::vector<std::vector<Real>>& /*kinetic_energy_density_by_spin*/,
                         std::vector<std::vector<Real>>& /*derivative_by_spin*/) const override {
        throw std::runtime_error(reason_);
    }

    /// Refused.
    [[nodiscard]] std::unique_ptr<ExchangeCorrelationEvaluationKineticEnergyDensity>
    detached() const override {
        throw std::runtime_error(reason_);
    }

  private:
    std::string reason_;
};

} // namespace q3
