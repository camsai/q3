#pragma once

/**
 * Pseudopotential base class.
 *
 * Base for all pseudopotential types: norm-conserving here, ultrasoft in
 * UltrasoftPseudopotential (ultrasoft/init.hpp) and PAW in PawPseudopotential
 * (paw/init.hpp), which hold the fields of their own kind. Contains the fields
 * every kind shares.
 */

#include <cassert>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/errors.hpp"
#include "layer_3_representation/pseudopotential/internal/charge_atomic.hpp"
#include "layer_3_representation/pseudopotential/internal/charge_core.hpp"
#include "layer_3_representation/pseudopotential/internal/potential_local.hpp"
#include "layer_3_representation/pseudopotential/internal/projector.hpp"
#include "layer_3_representation/pseudopotential/internal/wavefunction_atomic.hpp"

namespace q3 {

/// Pseudopotential type classification.
enum class PseudopotentialType {
    norm_conserving,
    ultrasoft,
    projector_augmented_wave,
};

/// Base class for all pseudopotential types.
class Pseudopotential {
  public:
    virtual ~Pseudopotential() = default;

    /// Clone this pseudopotential (deep copy preserving derived type).
    [[nodiscard]] virtual std::unique_ptr<Pseudopotential> clone() const {
        return std::make_unique<Pseudopotential>(*this);
    }

    /**
     * Return the type classification of this pseudopotential: norm-conserving
     * here, overridden by UltrasoftPseudopotential and PawPseudopotential.
     */
    [[nodiscard]] virtual PseudopotentialType pseudopotential_type_enum() const {
        return PseudopotentialType::norm_conserving;
    }

    /**
     * Whether this PP has augmentation charges.
     * Overridden by UltrasoftPseudopotential.
     */
    [[nodiscard]] virtual bool has_augmentation_charges() const {
        return false;
    }

    /**
     * Why this dataset cannot give its part of the kinetic energy density τ to
     * a run that takes every part of τ beyond the orbitals' from the datasets
     * themselves (a run with PAW or ultrasoft datasets: the augmentation part
     * and the core's), as a whole sentence naming the element; none when it
     * can. It is the one place a run asks, before its functional first reads
     * τ, so that it refuses then rather than run with a part missing.
     *
     * A norm-conserving dataset has no augmentation part, and can unless it
     * brings a core charge: such a charge comes with no τ of its own. A run of
     * norm-conserving datasets does not ask, since it gives that charge the
     * least τ a density can have; a run that takes each core's τ from its
     * dataset can then use only datasets that have one. Whether a dataset has
     * a core charge is the data it was read with, so this is where it is
     * checked; nothing downstream asks again.
     */
    [[nodiscard]] virtual std::optional<std::string> kinetic_energy_density_refusal() const {
        if (has_nonlinear_core_correction) {
            return "The dataset for " + element +
                   " brings a core charge, which comes with no kinetic energy density of its "
                   "own, and a run with PAW or ultrasoft datasets takes the kinetic energy "
                   "density of every core from its dataset. Use PAW datasets for every element "
                   "with a core charge, or norm-conserving ones throughout.";
        }
        return std::nullopt;
    }

    /**
     * The kinetic energy density that goes with this dataset's core charge on
     * the plane-wave grid, τ̃_c(r) on the radial grid, in the Hartree
     * convention τ = ½ Σ |∇φ|². Zeros here: a dataset that is not PAW brings no
     * core τ of its own, and one whose core charge would need it is refused
     * before it is asked (kinetic_energy_density_refusal()).
     */
    [[nodiscard]] virtual std::vector<Real> core_kinetic_energy_density_pseudized() const {
        return std::vector<Real>(static_cast<std::size_t>(mesh_size), 0.0);
    }

    /**
     * `values`, a radial table of this dataset, cut or zero-padded to its
     * mesh: the length every radial loop over the dataset reads, whatever
     * length the file gave the table.
     */
    [[nodiscard]] std::vector<Real> on_radial_mesh(std::vector<Real> values) const {
        values.resize(static_cast<std::size_t>(mesh_size), 0.0);
        return values;
    }

    // ---- Common fields ----

    std::string element;
    std::string pseudopotential_type; // "NC", "US" or "PAW", as the file states it
    std::string xc_functional;
    Real valence_charge{};          // valence charge
    int maximum_angular_momentum{}; // max angular momentum
    int mesh_size{};
    int number_of_projectors{};    // number of beta projectors
    int number_of_wavefunctions{}; // number of atomic wavefunctions
    bool has_nonlinear_core_correction{false};

    std::vector<Real> radial_grid;
    std::vector<Real> radial_grid_derivative;
    PotentialLocal potential_local; // local potential V_loc(r) (Ry)

    std::vector<Projector> projectors;
    std::vector<std::vector<Real>> d_ion_matrix;          // D matrix (Ry)
    std::vector<WavefunctionAtomic> wavefunctions_atomic; // atomic wavefunctions
    ChargeAtomic charge_atomic;                           // atomic charge density ρ_at(r)
    ChargeCore charge_core;                               // core charge density (NLCC)
};

} // namespace q3
