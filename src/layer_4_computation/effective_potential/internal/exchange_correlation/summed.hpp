#pragma once

/**
 * SummedExchangeCorrelationFunctional — E_xc as a sum of functionals.
 *
 * How a learned correction is combined with the functional it corrects
 * (E = E_base + ΔE_model): each term is evaluated into the same
 * ExchangeCorrelationEvaluation, which adds their potentials, and the energies
 * are added here. The terms need not be of one kind -- a point-by-point base and
 * a whole-cell correction is the expected case.
 *
 * It has no point-by-point form even when every term has one: the terms would
 * have to be summed inside each consumer, and no registered functional is such
 * a sum today. So a sum reports the stress tensor, which needs that form, as
 * missing (missing_stress_term()).
 */

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "utils/join_strings.hpp"

namespace q3 {

/// The sum of several exchange-correlation functionals.
class SummedExchangeCorrelationFunctional : public XCFunctional {
  public:
    /// The sum of `terms`, of which there must be at least one.
    explicit SummedExchangeCorrelationFunctional(std::vector<std::unique_ptr<XCFunctional>> terms)
        : terms_(std::move(terms)) {
        if (terms_.empty()) {
            throw std::invalid_argument(
                "A summed exchange-correlation functional needs at least one term");
        }
    }

    /// Evaluate every term into `evaluation`, in order, and return the summed energy.
    [[nodiscard]] Real evaluate(ExchangeCorrelationEvaluation& evaluation) const override {
        Real energy = 0.0;
        for (const auto& term : terms_) {
            energy += term->evaluate(evaluation);
        }
        return energy;
    }

    /// True when any term reads the kinetic energy density.
    [[nodiscard]] bool reads_kinetic_energy_density() const override {
        for (const auto& term : terms_) {
            if (term->reads_kinetic_energy_density()) {
                return true;
            }
        }
        return false;
    }

    /// The terms' missing force terms, joined; none when no term leaves one out.
    [[nodiscard]] std::optional<std::string> missing_force_term() const override {
        std::optional<std::string> reasons;
        for (const auto& term : terms_) {
            reasons = join_strings(reasons, term->missing_force_term());
        }
        return reasons;
    }

    /**
     * Why a sum has no stress: it has no point-by-point form of its own (the
     * stress would ask for one, and pointwise() refuses), joined with each term's
     * own reason, if it has one.
     */
    [[nodiscard]] std::optional<std::string> missing_stress_term() const override {
        std::optional<std::string> reasons = XCFunctional::missing_stress_term();
        for (const auto& term : terms_) {
            reasons = join_strings(reasons, term->missing_stress_term());
        }
        return reasons;
    }

    /// The terms' names joined by " + ", in the order they are evaluated.
    [[nodiscard]] std::string name() const override {
        std::string joined;
        for (const auto& term : terms_) {
            if (!joined.empty()) {
                joined += " + ";
            }
            joined += term->name();
        }
        return joined;
    }

  private:
    std::vector<std::unique_ptr<XCFunctional>> terms_;
};

} // namespace q3
