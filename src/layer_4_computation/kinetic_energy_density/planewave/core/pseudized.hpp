#pragma once

/**
 * PseudizedPlanewaveCoreKineticEnergyDensity — the τ of a core charge whose τ
 * the datasets tabulate: the pseudized core τ of every PAW atom, on the
 * plane-wave density grid.
 *
 * A functional that reads τ reads the core's with the core charge. On the
 * density grid the core charge is the pseudized one, ñ_c, and the τ that goes
 * with it is the pseudized τ̃_c(r) each dataset brings
 * (Pseudopotential::core_kinetic_energy_density_pseudized(), which a PAW
 * dataset answers with PawCoreKineticEnergyDensity): inside each atom's sphere
 * the pseudo one-center term takes the same pair away again, and beyond it
 * τ̃_c is the true core's τ, which no orbital of the run carries (Sun, Marsman,
 * Csonka, Ruzsinszky, Hao, Kim, Kresse & Perdew, Phys. Rev. B 84, 035117
 * (2011)).
 *
 * It is put on the grid the way the core charge is
 * (sum_of_atomic_radial_functions()): each species' radial function is
 * transformed once, τ̃_c(q) = 4π ∫ τ̃_c(r) j_0(qr) r² dr on the run's uniform q
 * grid, and the atoms' copies are summed in reciprocal space with their
 * structure factors. It depends on the geometry and not on the density, so it
 * is built once, when this object is: only for a run whose functional reads τ
 * (create_planewave_core_kinetic_energy_density()). A PAW dataset that cannot
 * give its core τ refuses here too, as a backstop: a run has stopped on it
 * already, in its one-center terms or through the dataset's own refusal
 * (Pseudopotential::kinetic_energy_density_refusal()), before this is built.
 *
 * Each spin channel is given its share of the field, split like the core
 * charge. The field does not depend on the valence density, so a derivative
 * with respect to τ implies nothing for the potential through it. It moves with
 * the atoms, so an energy that depends on it depends on where they are at a
 * fixed density: position_derivative() gives that dependence for a weight
 * w(r), ∂/∂R_a ∫ w τ̃_c, which with w = ∂e/∂τ is the term the force on a PAW
 * atom takes beside its core-charge term, and push_share_derivative() pushes
 * each channel's share of it as such, from every evaluation, since the forces
 * read the last one's. That costs a transform of w and one phase sum per
 * channel and evaluation, beside the evaluation's own transforms.
 */

#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_0_core/math/integration/simpson.hpp"
#include "layer_0_core/math/interpolation/uniform_q_grid.hpp"
#include "layer_0_core/math/interpolation/uniform_q_grid_table.hpp"
#include "layer_0_core/math/spherical/bessel.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_3_representation/basis/planewave/internal/sum_of_atomic_radial_functions.hpp"
#include "layer_3_representation/basis/planewave/structure_factor_calculator_serial.hpp"
#include "layer_3_representation/pseudopotential/init.hpp"
#include "layer_3_representation/pseudopotential/set.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/internal/valence_only_derivative.hpp"

namespace q3 {

/// Σ_atoms τ̃_c(|r − R_atom|) on the density grid points this process owns.
class PseudizedPlanewaveCoreKineticEnergyDensity : public PlanewaveCoreKineticEnergyDensity {
  public:
    /**
     * For the atoms of `crystal_structure` with the datasets of
     * `pseudopotential_set`, on the density grid of `planewave_basis`; the
     * basis and the crystal are borrowed for the lifetime of this object, while
     * the datasets and `reciprocal_grid`, the uniform q grid the run tabulates
     * its radial transforms on, are read during construction only. Builds the
     * field; a dataset that cannot give its core τ refuses here as well, a
     * backstop to the run's own refusal.
     */
    PseudizedPlanewaveCoreKineticEnergyDensity(const PlanewaveBasis& planewave_basis,
                                               const Crystal& crystal_structure,
                                               const PseudopotentialSet& pseudopotential_set,
                                               const UniformQGrid& reciprocal_grid)
        : planewave_basis_(planewave_basis)
        , crystal_structure_(crystal_structure)
        , number_of_species_(static_cast<int>(pseudopotential_set.size()))
        , structure_factors_(crystal_structure, planewave_basis) {
        transform_by_species_.reserve(static_cast<std::size_t>(number_of_species_));
        for (int species_index = 0; species_index < number_of_species_; species_index++) {
            transform_by_species_.push_back(
                transform_of(pseudopotential_set[species_index], reciprocal_grid));
        }
        const std::vector<Complex> reciprocal = sum_of_atomic_radial_functions(
            crystal_structure,
            planewave_basis,
            number_of_species_,
            [this](int species_index, Real q_value) {
                return transform_by_species_[static_cast<std::size_t>(species_index)].interpolate(
                    q_value);
            });
        planewave_basis.rho_g_to_r(reciprocal, values_);
    }

    /// Add this channel's share of the field, split between the channels like the core charge.
    void add_share(int /*spin_index*/,
                   PlanewaveExchangeCorrelationDensity& seen,
                   PlanewaveExchangeCorrelationDensity& /*valence*/,
                   std::vector<Real>& kinetic_energy_density) const override {
        if (values_.size() != kinetic_energy_density.size()) {
            throw std::logic_error("The core kinetic energy density covers " +
                                   std::to_string(values_.size()) +
                                   " grid points and the valence one " +
                                   std::to_string(kinetic_energy_density.size()));
        }
        const Real share = 1.0 / static_cast<Real>(seen.number_of_spin_components());
        for (std::size_t point = 0; point < kinetic_energy_density.size(); ++point) {
            kinetic_energy_density[point] += share * values_[point];
        }
    }

    /**
     * Nothing for the potential: the field does not depend on the density. For
     * the forces, this channel's share of ∂/∂R_a ∫ ∂e/∂τ τ̃_c, since the field
     * moves with its atoms. Nothing is returned for the valence density
     * alone: the core charge feels V_xc as the valence density does.
     */
    [[nodiscard]] PlanewaveValenceOnlyDensityDerivative
    push_share_derivative(int /*spin_index*/,
                          PlanewaveExchangeCorrelationDensity& seen,
                          PlanewaveExchangeCorrelationDensity& /*valence*/,
                          const std::vector<Real>& derivative,
                          ExchangeCorrelationEvaluation& evaluation) const override {
        std::vector<Vector3D> derivative_by_atom = position_derivative(derivative);
        const Real share = 1.0 / static_cast<Real>(seen.number_of_spin_components());
        for (Vector3D& atom : derivative_by_atom) {
            for (int direction = 0; direction < 3; direction++) {
                atom[direction] *= share;
            }
        }
        evaluation.add_position_derivative(derivative_by_atom);
        return {};
    }

    /// The field, in the Hartree convention of τ.
    [[nodiscard]] const std::vector<Real>& values() const {
        return values_;
    }

    /**
     * ∂/∂R_a ∫ w(r) Σ_b τ̃_c(|r − R_b|) d³r for every atom a, one entry per
     * atom in the units of `weight` per bohr; `weight` is w on the owned grid
     * points.
     *
     * In reciprocal space the integral is Σ_G τ̃_c(|G|) e^{−iG·R_a} w(G)*, so
     * its derivative is −Σ_G G τ̃_c(|G|) Im[w(G) e^{iG·R_a}] over the full
     * sphere: the sum the core-charge force takes with V_xc in place of w,
     * and formed the same way (StructureFactorCalculator::gradient_phase_sums()).
     */
    [[nodiscard]] std::vector<Vector3D> position_derivative(const std::vector<Real>& weight) const {
        std::vector<Complex> weight_g;
        planewave_basis_.rho_r_to_g(weight, weight_g);

        const std::vector<int> g_vector_indices = owned_nonzero_g_vector_indices();
        const std::vector<std::vector<Complex>> phase_weights =
            phase_weights_by_species(weight_g, g_vector_indices);
        const Real two_pi_over_lattice_parameter =
            crystal_structure_.two_pi_over_lattice_parameter();
        const int number_of_atoms = crystal_structure_.number_of_atoms();
        std::vector<int> set_of_atom(static_cast<std::size_t>(number_of_atoms));
        for (int atom_index = 0; atom_index < number_of_atoms; atom_index++) {
            set_of_atom[static_cast<std::size_t>(atom_index)] =
                crystal_structure_.species_type_index(atom_index);
        }
        std::vector<Vector3D> derivative =
            structure_factors_.gradient_phase_sums(g_vector_indices, phase_weights, set_of_atom);
        for (Vector3D& atom : derivative) {
            for (int direction = 0; direction < 3; direction++) {
                atom[direction] *= two_pi_over_lattice_parameter;
            }
        }
        planewave_basis_.complete_density_g_sums(derivative);
        return derivative;
    }

  private:
    /// The density G-vectors this process owns, G = 0 left out: it has no gradient.
    [[nodiscard]] std::vector<int> owned_nonzero_g_vector_indices() const {
        const int first_nonzero_g_index = planewave_basis_.first_nonzero_g_index();
        const LocalDensityGLayout& layout = planewave_basis_.local_density_g_layout();
        std::vector<int> g_vector_indices;
        g_vector_indices.reserve(static_cast<std::size_t>(layout.size()));
        for (int entry = 0; entry < layout.size(); entry++) {
            const int g_vector_index = layout.global_g_indices()[entry];
            if (g_vector_index >= first_nonzero_g_index) {
                g_vector_indices.push_back(g_vector_index);
            }
        }
        return g_vector_indices;
    }

    /**
     * One set of phase weights per species, −scale τ̃_c(|G|) w(G) at each of
     * `g_vector_indices`, for the weight's transform `weight_g`; each atom
     * reads its own species' set.
     */
    [[nodiscard]] std::vector<std::vector<Complex>>
    phase_weights_by_species(const std::vector<Complex>& weight_g,
                             const std::vector<int>& g_vector_indices) const {
        /**
         * Gamma-only stores the positive half sphere, and the summand is even
         * under G -> −G, so the omitted half contributes as much again.
         */
        const Real half_sphere_scale = planewave_basis_.is_gamma_only() ? 2.0 : 1.0;
        const std::vector<Real>& g_vector_magnitudes = planewave_basis_.g_vector_magnitudes();
        std::vector<std::vector<Complex>> phase_weights(
            static_cast<std::size_t>(number_of_species_),
            std::vector<Complex>(g_vector_indices.size()));
        for (int species_index = 0; species_index < number_of_species_; species_index++) {
            const UniformQGridTable& transform =
                transform_by_species_[static_cast<std::size_t>(species_index)];
            std::vector<Complex>& weights = phase_weights[static_cast<std::size_t>(species_index)];
            for (std::size_t entry = 0; entry < g_vector_indices.size(); entry++) {
                const int g_vector_index = g_vector_indices[entry];
                weights[entry] = -half_sphere_scale *
                                 transform.interpolate(g_vector_magnitudes[g_vector_index]) *
                                 weight_g[g_vector_index];
            }
        }
        return phase_weights;
    }

    /**
     * τ̃_c(q) of one dataset on `reciprocal_grid`, from the τ̃_c(r) it brings,
     * which is zeros for a dataset without a pseudized core. A PAW dataset
     * refuses here if its core τ cannot be built.
     */
    [[nodiscard]] static UniformQGridTable transform_of(const Pseudopotential& pseudopotential,
                                                        const UniformQGrid& reciprocal_grid) {
        UniformQGridTable table;
        table.resize(reciprocal_grid);
        const std::vector<Real> pseudized = pseudopotential.core_kinetic_energy_density_pseudized();
        const int mesh_size = pseudopotential.mesh_size;
        std::vector<Real> integrand(static_cast<std::size_t>(mesh_size));
        for (int q_index = 0; q_index < reciprocal_grid.number_of_q_points; q_index++) {
            const Real q_value = reciprocal_grid.q_at_index(q_index);
            for (int point = 0; point < mesh_size; point++) {
                const Real radius = pseudopotential.radial_grid[point];
                integrand[point] =
                    pseudized[point] * radius * radius * spherical_bessel(0, q_value * radius);
            }
            table[q_index] =
                constants::four_pi *
                simpson_rule(integrand, pseudopotential.radial_grid_derivative, mesh_size);
        }
        return table;
    }

    const PlanewaveBasis& planewave_basis_;
    const Crystal& crystal_structure_;
    int number_of_species_;
    /// Forms the phase sums of position_derivative(), on the host.
    SerialStructureFactorCalculator structure_factors_;
    /// τ̃_c(q) of every species, kept for position_derivative().
    std::vector<UniformQGridTable> transform_by_species_;
    std::vector<Real> values_;
};

} // namespace q3
