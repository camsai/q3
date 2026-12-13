#pragma once

/**
 * ExchangeCorrelationEvaluation — one evaluation of E_xc, as a functional sees it.
 *
 * The seam between a functional and the representation it runs on. A functional
 * never sees a plane-wave basis or an FFT; it sees this:
 *
 *  - fields to *pull*: density(), density_gradient(), kinetic_energy_density(),
 *    whole_cell_grid(), atomic_positions(). Each is produced when asked for, so a functional pays
 *    only for what it reads, and a field the engine cannot supply refuses with
 *    its own message. There are no "requires" flags to keep in step with the
 *    code that reads them, and a field added later touches no existing
 *    functional.
 *
 *  - derivatives to *push*: add_density_derivative() and
 *    add_density_gradient_derivative(). The representation folds each into the
 *    potential the way it must (the gradient term is a divergence, which a
 *    plane-wave implementation takes in reciprocal space). Whatever the
 *    energy depends on beyond the density, through where the atoms are,
 *    pushes add_position_derivative(), which the forces take beside their
 *    usual terms: a functional organised around atoms, and the core's τ that
 *    a density with a pseudized core hands a functional reading τ, which
 *    moves with its atoms.
 *
 *  - integrate_pointwise(): the service a point-by-point functional uses instead
 *    of the two above. The representation knows how to walk its own points and
 *    how to differentiate on them; the functional only supplies the kernel.
 *
 * Fields cover the grid points this process owns. A functional whose value at
 * one point depends on others calls whole_cell_grid() first: it describes the
 * grid when this process owns all of it and refuses when it does not, which is
 * what keeps a point-by-point functional parallel and a whole-cell one correct.
 *
 * With E = ∫ e(ρ, ∇ρ) d³r, the density derivative is ∂e/∂ρ_σ and the gradient
 * derivative is the vector ∂e/∂(∇ρ_σ); the potential is their combination
 * ∂e/∂ρ_σ − ∇·∂e/∂(∇ρ_σ). For a functional that is not an integral of a local
 * energy density, the density derivative is the functional derivative δE/δρ_σ(r).
 */

#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/vector_field.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"

namespace q3 {

/// The fields a functional reads and the derivatives it returns, for one evaluation.
class ExchangeCorrelationEvaluation {
  public:
    virtual ~ExchangeCorrelationEvaluation() = default;

    /// 1 for an unpolarized density, 2 for a collinear spin-polarized one.
    [[nodiscard]] virtual int number_of_spin_components() const = 0;

    /**
     * The density of one spin channel on the owned grid points, in electrons per
     * bohr³. It is the density exchange-correlation acts on, so it includes the
     * core charge of a nonlinear core correction, split equally between channels.
     */
    [[nodiscard]] virtual const std::vector<Real>& density(int spin_index) const = 0;

    /// The Cartesian gradient of density(spin_index), in electrons per bohr⁴.
    [[nodiscard]] virtual const ExchangeCorrelationEvaluationVectorField&
    density_gradient(int spin_index) = 0;

    /// The kinetic energy density of one spin channel (the meta-GGA ingredient).
    [[nodiscard]] virtual const std::vector<Real>& kinetic_energy_density(int spin_index) = 0;

    /**
     * Add ∂e/∂τ_σ on the owned grid points. Unlike the two derivatives above it
     * is not a local potential: it stands for the Hamiltonian term −½∇·(v_τ∇ψ),
     * and a context that cannot apply that term refuses it.
     */
    virtual void add_kinetic_energy_density_derivative(int spin_index,
                                                       const std::vector<Real>& derivative) = 0;

    /**
     * The atoms' Cartesian positions in bohr, in the cell the grid tiles. For a
     * functional whose non-local part is organised around atoms.
     */
    [[nodiscard]] virtual const std::vector<Vector3D>& atomic_positions() const = 0;

    /// The grid, when the owned points are the whole cell; refuses otherwise.
    [[nodiscard]] virtual const ExchangeCorrelationEvaluationGrid& whole_cell_grid() const = 0;

    /**
     * Evaluate a point-by-point kernel over the owned grid points: adds its
     * potential and returns its energy, in Rydberg.
     */
    [[nodiscard]] virtual Real integrate_pointwise(const PointwiseExchangeCorrelation& kernel) = 0;

    /// Add ∂e/∂ρ_σ (Rydberg) on the owned grid points to the potential of one channel.
    virtual void add_density_derivative(int spin_index, const std::vector<Real>& derivative) = 0;

    /**
     * Add ∂e/∂(∇ρ_σ) (Rydberg·bohr) on the owned grid points: the potential of
     * that channel receives minus its divergence.
     */
    virtual void
    add_density_gradient_derivative(int spin_index,
                                    const ExchangeCorrelationEvaluationVectorField& derivative) = 0;

    /**
     * Add ∂E/∂R_a (Rydberg per bohr), one entry per atom of atomic_positions():
     * how the energy depends on the atoms' positions at a fixed density. A
     * functional of the density alone has no such term and never calls this;
     * one whose features are laid out around the atoms does, and so does the
     * core's τ a density with a pseudized core carries, for a functional that
     * reads τ. The force on an atom takes minus the total.
     */
    virtual void add_position_derivative(const std::vector<Vector3D>& derivative) = 0;
};

} // namespace q3
