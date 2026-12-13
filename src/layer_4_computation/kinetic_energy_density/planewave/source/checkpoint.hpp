#pragma once

/**
 * CheckpointPlanewaveKineticEnergyDensitySource — the τ and v_τ a converged
 * SCF saved, frozen, for a non-self-consistent pass.
 *
 * A non-self-consistent run diagonalizes once in the potential the SCF converged
 * to and never rebuilds it. For a functional that reads τ that potential has two
 * parts: V_eff, which the checkpoint has always carried, and v_τ, which enters
 * the Hamiltonian as −½∇·(v_τ∇ψ). Without v_τ the bands come from a different
 * Hamiltonian than the SCF's, and nothing says so. This object hands the saved
 * v_τ to every solve, exactly as the SCF's last evaluation did.
 *
 * It is frozen in the same sense the loaded V_eff is: new orbitals do not change
 * it, and a functional evaluated on the saved state (the valence V_xc a
 * mean-field export asks for) reads the saved τ through detached(), so the
 * Hamiltonian keeps the SCF's v_τ.
 *
 * It is built from a checkpoint that carries v_τ, and refuses one that does not
 * (one from a functional that does not read τ, or from a build before the
 * checkpoint carried τ). The non-self-consistent flavor builds the source with
 * create_checkpoint_planewave_kinetic_energy_density_source(), which
 * gives such a checkpoint a source refusing for the same reason, so that only
 * a functional that reads τ is refused, and before its first solve.
 */

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/kinetic_energy_density/detached.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/init.hpp"

namespace q3 {

/// τ and v_τ loaded from a checkpoint; the SCF hooks leave them untouched.
class CheckpointPlanewaveKineticEnergyDensitySource : public PlanewaveKineticEnergyDensitySource {
  public:
    /**
     * `kinetic_energy_density_by_spin` and `derivative_by_spin` are τ and v_τ,
     * [spin][grid point], as last_evaluation() of the SCF recorded them. The
     * cell and basis are borrowed for the integration weight, read when it is
     * needed: a run is handed its checkpoint before it builds its grid.
     */
    CheckpointPlanewaveKineticEnergyDensitySource(
        std::vector<std::vector<Real>> kinetic_energy_density_by_spin,
        std::vector<std::vector<Real>> derivative_by_spin,
        const Crystal& crystal_structure,
        const PlanewaveBasis& basis)
        : kinetic_energy_density_by_spin_(std::move(kinetic_energy_density_by_spin))
        , derivative_by_spin_(std::move(derivative_by_spin))
        , crystal_structure_(crystal_structure)
        , basis_(basis) {
        if (derivative_by_spin_.empty()) {
            throw std::runtime_error(missing_kinetic_potential_reason());
        }
        if (kinetic_energy_density_by_spin_.size() != derivative_by_spin_.size()) {
            throw std::invalid_argument(
                "A saved kinetic energy density and its potential must have the same spin "
                "channels.");
        }
        for (std::size_t spin = 0; spin < derivative_by_spin_.size(); ++spin) {
            if (kinetic_energy_density_by_spin_[spin].size() != derivative_by_spin_[spin].size()) {
                throw std::invalid_argument(
                    "A saved kinetic energy density and its potential must cover the same grid: "
                    "spin channel " +
                    std::to_string(spin) + " has " +
                    std::to_string(kinetic_energy_density_by_spin_[spin].size()) +
                    " values of tau and " + std::to_string(derivative_by_spin_[spin].size()) +
                    " of v_tau.");
            }
        }
    }

    /**
     * Refused: the checkpoint carries v_τ, so its potential converged in a
     * Hamiltonian with the −½∇·(v_τ∇ψ) term. A functional that does not read τ
     * would diagonalize without it, in the same V_eff, and return the bands of
     * neither functional.
     */
    void dropped_for_functional_of_the_density(const std::string& functional_name) const override {
        throw std::runtime_error(
            "The checkpoint carries a kinetic potential v_tau: it was written by an "
            "exchange-correlation functional that reads the kinetic energy density, and '" +
            functional_name +
            "' does not read it, so this run would solve without a term the checkpoint's "
            "potential converged with. Use the functional of the self_consistent_field "
            "calculation, or re-run that calculation with '" +
            functional_name + "'.");
    }

    /// Why a functional that reads τ cannot run from a checkpoint without v_τ.
    [[nodiscard]] static std::string missing_kinetic_potential_reason() {
        return "This exchange-correlation functional reads the kinetic energy density, and "
               "the checkpoint carries no kinetic potential v_tau for it: it was written by "
               "another functional, or by a build before checkpoint version 4. Re-run the "
               "self_consistent_field calculation with this functional.";
    }

    /// The saved τ of one channel.
    [[nodiscard]] const std::vector<Real>& values(int spin_index) const override {
        return kinetic_energy_density_by_spin_.at(static_cast<std::size_t>(spin_index));
    }

    /// Discarded: the Hamiltonian keeps the saved v_τ.
    void add_derivative(int /*spin_index*/, const std::vector<Real>& /*derivative*/) override {}

    /// Nothing to rebuild: τ is the saved one.
    void
    orbitals_changed(const std::vector<std::vector<Real>>& /*orbital_density_by_spin*/) override {}

    /// Zero: the stored τ is frozen.
    [[nodiscard]] Real residual() const override {
        return 0.0;
    }

    /// Nothing to discard: v_τ is the saved one.
    void begin_evaluation() override {}

    /// Give `diagonalizer` the saved v_τ of one channel.
    void hand_kinetic_potential_to(PlanewaveDiagonalizer& diagonalizer,
                                   int spin_index) const override {
        diagonalizer.set_kinetic_potential(
            derivative_by_spin_.at(static_cast<std::size_t>(spin_index)));
    }

    /// ∫ v_τ τ d³r of the saved fields, in Rydberg.
    [[nodiscard]] Real potential_energy() const override {
        Real energy = 0.0;
        for (std::size_t spin = 0; spin < derivative_by_spin_.size(); ++spin) {
            const std::vector<Real>& potential = derivative_by_spin_[spin];
            const std::vector<Real>& kinetic_energy_density = kinetic_energy_density_by_spin_[spin];
            for (std::size_t point = 0; point < potential.size(); ++point) {
                energy += potential[point] * kinetic_energy_density[point];
            }
        }
        return energy * crystal_structure_.cell_volume() /
               static_cast<Real>(basis_.fft_rho().total_grid_points());
    }

    /// The saved fields, unchanged.
    void last_evaluation(std::vector<std::vector<Real>>& kinetic_energy_density_by_spin,
                         std::vector<std::vector<Real>>& derivative_by_spin) const override {
        kinetic_energy_density_by_spin = kinetic_energy_density_by_spin_;
        derivative_by_spin = derivative_by_spin_;
    }

    /// A copy of the saved τ, collecting its own ∂e/∂τ.
    [[nodiscard]] std::unique_ptr<ExchangeCorrelationEvaluationKineticEnergyDensity>
    detached() const override {
        return std::make_unique<DetachedExchangeCorrelationEvaluationKineticEnergyDensity>(
            kinetic_energy_density_by_spin_);
    }

  private:
    std::vector<std::vector<Real>> kinetic_energy_density_by_spin_;
    std::vector<std::vector<Real>> derivative_by_spin_;
    const Crystal& crystal_structure_;
    const PlanewaveBasis& basis_;
};

} // namespace q3
