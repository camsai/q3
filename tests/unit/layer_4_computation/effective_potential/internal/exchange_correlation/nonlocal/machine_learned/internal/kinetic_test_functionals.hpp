#pragma once

/**
 * Test functionals of the kinetic energy density, shared by the tests that run
 * a whole SCF with one: a feature builder that hands a model τ and ρ, a model
 * whose energy and derivatives are known in closed form, and the registration
 * of Perdew-Zunger plus that model under a name an input can use.
 *
 *     E = strength · ∫ τ (1 + coupling · ρ) d³r,      in Hartree
 *
 * With coupling = 0 it is `strength` times the orbitals' kinetic energy and
 * v_τ is the same everywhere. With a coupling, v_τ = strength (1 + coupling ρ)
 * follows the density, so the Hamiltonian term is a genuine −½∇·(v_τ∇ψ) with a
 * position-dependent v_τ, and the functional also has an ordinary potential,
 * strength · coupling · τ.
 */

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/registry.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/summed.hpp"

namespace q3::test_support {

/// τ and ρ on the grid, summed over spin, with the point volume: all the test model reads.
class KineticAndDensityFeatureBuilder : public ExchangeCorrelationFeatureBuilder {
  public:
    [[nodiscard]] NamedTensorSet build(ExchangeCorrelationEvaluation& evaluation) const override {
        const ExchangeCorrelationEvaluationGrid& grid = evaluation.whole_cell_grid();
        NamedTensorSet features;
        features.add({"kin", {grid.number_of_points()}, evaluation.kinetic_energy_density(0)});
        features.add({"density", {grid.number_of_points()}, evaluation.density(0)});
        features.add({"point_volume", {1}, {grid.point_volume()}});
        return features;
    }

    void pull_back(const NamedTensorSet& feature_gradients,
                   ExchangeCorrelationEvaluation& evaluation) const override {
        const Real point_volume = evaluation.whole_cell_grid().point_volume();
        std::vector<Real> kinetic_derivative = feature_gradients.at("kin").values;
        std::vector<Real> density_derivative = feature_gradients.at("density").values;
        for (std::size_t point = 0; point < kinetic_derivative.size(); ++point) {
            kinetic_derivative[point] /= point_volume;
            density_derivative[point] /= point_volume;
        }
        evaluation.add_kinetic_energy_density_derivative(0, kinetic_derivative);
        evaluation.add_density_derivative(0, density_derivative);
    }

    [[nodiscard]] bool reads_kinetic_energy_density() const override {
        return true;
    }
};

/// E = strength · ∫ τ (1 + coupling · ρ) d³r in Hartree, with its gradients.
class KineticEnergyModel : public MachineLearnedEnergyModel {
  public:
    KineticEnergyModel(double strength, double coupling)
        : strength_(strength), coupling_(coupling) {}

    [[nodiscard]] MachineLearnedEnergyModelOutput
    evaluate(const NamedTensorSet& features) const override {
        const NamedTensor& kinetic = features.at("kin");
        const NamedTensor& density = features.at("density");
        const double weight = strength_ * features.at("point_volume").values.front();
        MachineLearnedEnergyModelOutput output;
        NamedTensor kinetic_gradient{
            "kin", kinetic.shape, std::vector<double>(kinetic.values.size())};
        NamedTensor density_gradient{
            "density", density.shape, std::vector<double>(density.values.size())};
        for (std::size_t point = 0; point < kinetic.values.size(); ++point) {
            const double factor = 1.0 + coupling_ * density.values[point];
            output.energy += weight * kinetic.values[point] * factor;
            kinetic_gradient.values[point] = weight * factor;
            density_gradient.values[point] = weight * coupling_ * kinetic.values[point];
        }
        output.feature_gradients.add(std::move(kinetic_gradient));
        output.feature_gradients.add(std::move(density_gradient));
        return output;
    }

  private:
    double strength_;
    double coupling_;
};

/// Perdew-Zunger plus `model_term`, as one functional.
inline std::unique_ptr<XCFunctional>
perdew_zunger_plus(std::unique_ptr<XCFunctional> model_term,
                   const ExchangeCorrelationFunctionalRequest& request) {
    std::vector<std::unique_ptr<XCFunctional>> terms;
    terms.push_back(XCFunctionalFactory::create("pz", request.number_of_spin_components));
    terms.push_back(std::move(model_term));
    return std::make_unique<SummedExchangeCorrelationFunctional>(std::move(terms));
}

/**
 * Register "pz_plus_kinetic:<strength>" and "pz_plus_coupled_kinetic:<strength>":
 * Perdew-Zunger plus the kinetic model, without and with a density coupling of 20.
 */
inline void register_kinetic_functionals() {
    if (exchange_correlation_functional_registry().find("pz_plus_kinetic") != nullptr) {
        return;
    }
    for (const auto& name_and_coupling : std::vector<std::pair<std::string, double>>{
             {"pz_plus_kinetic", 0.0}, {"pz_plus_coupled_kinetic", 20.0}}) {
        const std::string& name = name_and_coupling.first;
        const double coupling = name_and_coupling.second;
        exchange_correlation_functional_registry().add(
            std::make_unique<RegisteredExchangeCorrelationFunctional>(
                std::vector<std::string>{name},
                [coupling](const ExchangeCorrelationFunctionalRequest& request) {
                    return perdew_zunger_plus(
                        std::make_unique<MachineLearnedExchangeCorrelationFunctional>(
                            "kinetic-" + request.arguments,
                            std::make_unique<KineticAndDensityFeatureBuilder>(),
                            std::make_unique<KineticEnergyModel>(std::stod(request.arguments),
                                                                 coupling)),
                        request);
                }));
    }
}

} // namespace q3::test_support
