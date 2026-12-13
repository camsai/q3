#pragma once

/**
 * PawPlanewavePseudopotentialKohnShamSCFIterator — SCF with PAW datasets.
 *
 * PAW is a layered extension of ultrasoft here, so this extends the ultrasoft
 * iterator rather than standing beside it. Everything the ultrasoft pathway
 * does is what PAW needs too — the compensation charge on the grid, the
 * S-operator from the dataset's q_ij, the projector overlap coefficients — and
 * five things are added on top:
 *
 *   1. **D gets a one-center term.** After the ultrasoft D is built from
 *      ∫v_eff·Q, (D¹ − D̃¹)_Hxc is added per atom, rebuilt each step from the
 *      mixed occupancies.
 *   2. **The total energy gets Σ_a (E¹_a − Ẽ¹_a),** and the double-counting
 *      correction gets −Σ_a Σ_ij ρ_ij D^oc_ij.
 *   3. **ρ_ij is symmetrized over the point group** before either of those
 *      reads it. Ultrasoft needs no such step: its only consumer of ρ_ij is
 *      the augmentation charge, which reaches the grid and is repaired there
 *      by the density symmetrizer. The one-centre terms never touch a grid.
 *   4. **ρ_ij is mixed with the density.** It is a second self-consistent
 *      quantity, so it goes through the density mixer as part of the mixed
 *      state rather than straight back into D; see `mix_density`.
 *   5. **A functional that reads the kinetic energy density runs.** The
 *      ultrasoft iterator refuses one, because an ultrasoft dataset has
 *      nothing to build the augmentation of τ from. A PAW dataset has: the
 *      partial waves give τ¹ − τ̃¹ on each atom's radial grid, where the
 *      one-center terms evaluate the functional with it, and the core
 *      orbitals give the core's τ. So this iterator offers such a functional
 *      τ of the pseudo orbitals, as a norm-conserving run does, and gives the
 *      pseudized core charge on the grid its pseudized τ (Sun et al., Phys.
 *      Rev. B 84, 035117 (2011)). The τ term of the Hamiltonian acts on the
 *      pseudo orbitals as it does there; its one-center part is in D.
 *
 * That second subtraction is not optional bookkeeping. The one-center
 * potential entered the band energy through D, so without removing it the
 * on-site terms are counted twice — the same correction the grid potential
 * needs, applied to the on-site part of the same sum. Quantum ESPRESSO
 * subtracts the identical Σ_ij ρ_ij D^oc_ij inside its own double-counting
 * function, alongside its −∫v·n. Getting this wrong
 * produces a converged SCF with a wrong total, which is the failure mode the
 * A2.6 gate is designed to catch and the reason the two pieces live in
 * separate energy fields.
 *
 * **A non-self-consistent run takes ρ_ij from the checkpoint.** It diagonalizes
 * once, before it constructs any density, so the one-centre term it would
 * otherwise use is the empty one the engine starts with: D without it put
 * copper's 3s at −196.3 eV where the SCF had −92.8. The converged occupations
 * are restored as soon as the engine is built, and the term stays built from
 * them for the rest of the run.
 *
 * **The projector overlap coefficients are ρ_ij** (Quantum ESPRESSO's
 * `becsum`). No conversion happens between the array the ultrasoft
 * iterator accumulates and the occupancy matrix the one-center engine
 * consumes; they are the same object in the same channel order. That
 * agreement is a property of the dataset, and `PawOneCenterTerms::build`
 * refuses datasets where it does not hold rather than computing something
 * plausible and wrong.
 */

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_4_computation/iterator/kohn_sham/planewave/pseudopotential/ultrasoft/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/pseudized.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/computed_core_corrected.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/factory.hpp"
#include "layer_4_computation/paw/one_center/occupation_symmetrization.hpp"
#include "layer_4_computation/paw/one_center/scf_terms.hpp"

namespace q3 {

class PawPlanewavePseudopotentialKohnShamSCFIterator
    : public UltrasoftPlanewavePseudopotentialKohnShamSCFIterator {
  public:
    explicit PawPlanewavePseudopotentialKohnShamSCFIterator(KohnShamSCFIteratorConfig config)
        : UltrasoftPlanewavePseudopotentialKohnShamSCFIterator(std::move(config)) {}
    ~PawPlanewavePseudopotentialKohnShamSCFIterator() override = default;

    /**
     * The occupancies D's one-centre term is built from, which is what a
     * checkpoint has to carry beside the potential: a reader rebuilds the term
     * from them and diagonalizes with both.
     *
     * After a converged run these are the occupancies the bands produced. A run
     * that stopped unconverged holds a potential from the mixed density, and
     * the mixed occupancies are the ones that go with it; the output ones would
     * pair one state's D with another's potential. Before a run has any input
     * occupancies, the accumulated array is all there is.
     */
    [[nodiscard]] std::vector<Matrix<Real>> one_center_occupations() const override {
        if (input_projector_overlaps_by_spin_.empty())
            return projector_overlap_coefficients_by_spin_;
        return input_projector_overlaps_by_spin_;
    }

    [[nodiscard]] bool requires_one_center_occupations() const override {
        return true;
    }

    void
    load_one_center_occupations(const std::vector<Matrix<Real>>& occupations_by_spin) override {
        preloaded_one_center_occupations_ = occupations_by_spin;
    }

  protected:
    paw_one_center::PawOneCenterTerms one_center_terms_;

    /**
     * τ of the pseudo orbitals, as for norm-conserving datasets: the
     * augmentation part lives on the atoms' radial grids, in the one-center
     * terms, not on this grid. It is kept consistent with the density
     * exchange-correlation sees, pseudized core charge included, since the
     * valence density alone, with its compensation charge, is not a density
     * of orbitals (CoreCorrectedComputedPlanewaveKineticEnergyDensitySource).
     * Asked only once every dataset can give its part of τ: a cell that mixes
     * PAW with ultrasoft datasets is refused first, with the ultrasoft
     * dataset's own words (kinetic_energy_density_refusal()), since its atoms
     * would have no augmentation of τ at all.
     */
    [[nodiscard]] std::unique_ptr<PlanewaveKineticEnergyDensitySource>
    create_orbital_kinetic_energy_density() override {
        return std::make_unique<CoreCorrectedComputedPlanewaveKineticEnergyDensitySource>(
            planewave_basis_,
            crystal_structure(),
            kpoint_grid(),
            quantum_system(),
            charge_density_real_,
            brillouin_zone_sum_symmetrizer(),
            quantum_system_snapshot_->pseudopotential_basis().core_charge_density_real());
    }

    /**
     * The datasets' pseudized core τ, which the pseudized core charge on the
     * grid carries for a functional that reads τ. Built only for such a
     * functional; for any other the calculator gives the potential the
     * norm-conserving datasets' one would.
     */
    [[nodiscard]] std::unique_ptr<PlanewaveCoreKineticEnergyDensity>
    create_core_kinetic_energy_density() override {
        const auto& pseudopotential_basis = quantum_system_snapshot_->pseudopotential_basis();
        return std::make_unique<PseudizedPlanewaveCoreKineticEnergyDensity>(
            planewave_basis_,
            crystal_structure(),
            pseudopotential_basis.pseudopotential_set(),
            pseudopotential_basis.core_charge_density_table().q_grid());
    }

    /**
     * The point-group average of ρ_ij, built once from this cell's operations.
     *
     * Inactive — and `symmetrize()` a no-op — whenever the density symmetrizer
     * is, which is the point: `control.disable_symmetry`, a Γ-only basis and a
     * cell with no operation beyond the identity all stand this down as well,
     * so the on-site channel and the grid never disagree about whether the run
     * is imposing symmetry.
     */
    paw_one_center::OnSiteOccupationSymmetrizer occupation_symmetrizer_;

    /**
     * ρ_ij handed over from a checkpoint, held until the one-centre engine is
     * built and then kept as what D's one-centre term is built from. Empty for
     * a self-consistent run, which builds the term from its own occupations.
     */
    std::vector<Matrix<Real>> preloaded_one_center_occupations_;

    /**
     * ρ_ij^in per spin: the occupancies D's one-centre term is built from.
     *
     * ρ_ij's counterpart of the input density — the mixer's output from the
     * previous iteration — while `projector_overlap_coefficients_by_spin_`
     * holds ρ_ij^out, what this iteration's ψ project onto. Only per spin: the
     * one-centre terms read nothing else, and the total is their sum.
     *
     * Empty until a run's first occupancies exist. Its first iteration
     * diagonalizes before any, with whatever one-centre term the engine holds
     * -- none, on a fresh engine -- so there is no input that iteration's
     * output could be paired with.
     */
    std::vector<Matrix<Real>> input_projector_overlaps_by_spin_;

    /**
     * ‖ρ_ij^out − ρ_ij^in‖² — how far the occupancies just accumulated from ψ
     * are from the ones that built D for this iteration. Same squared-magnitude
     * convention `density_residual_` uses, and the same role
     * `hubbard_occupation_residual_` plays for DFT+U: it is what tells the SCF
     * that the on-site channel is still moving. The largest of the per-spin
     * values and the total's, so a moment moving under a fixed total counts.
     *
     * Large sentinel while there is no input to compare against, so it can
     * never make a run look converged before ρ_ij has been compared against
     * anything.
     */
    Real occupancy_residual_{std::numeric_limits<Real>::max()};

    /**
     * Weight of ‖ρ_ij^out − ρ_ij^in‖² in the residual norm the density mixer
     * minimizes, beside the density's Hartree-metric dr2.
     *
     * The density's metric sees ρ_ij only through the compensation charge, so
     * it weights a channel by roughly the square of that channel's
     * augmentation charge, and a combination carrying no multipole moment not
     * at all. With no weight of its own the mixer has nothing to remove a slow
     * on-site mode with once the density has converged. With a weight of one
     * the on-site residual swamps dr2 while the density is still far off, and
     * the early steps overshoot. The value is chosen from iteration counts
     * over families of cells, not single runs, because a single run's count
     * depends on its trajectory: see KNOWN-ISSUES.md, "PAW on-site occupancies
     * are mixed with the density".
     */
    static constexpr Real occupancy_metric_weight_ = 0.01;

    void on_charge_density_initialized() override {
        UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::on_charge_density_initialized();
        if (!one_center_terms_.is_active()) {
            /**
             * Every process holds the whole of ρ_ij, so the atoms are dealt
             * out over all of them rather than every process repeating all of
             * them. Each atom's term then comes from one process's copy, which
             * also makes D the same on every process to the last bit, where
             * copies that came out of each pool's own mixing step may not be.
             */
            one_center_terms_.distribute_atoms_over(execution_policy());
            /**
             * How an atom's terms are evaluated follows from the pointwise
             * form the functional hands over, with or without the kinetic
             * energy density; a functional with neither refuses here, by name.
             */
            one_center_terms_.build(
                crystal_structure(),
                quantum_system_snapshot_->pseudopotential_basis().pseudopotential_set(),
                paw_one_center::create_one_center_atom_terms(exchange_correlation()));
            log::info("     PAW: one-center engine active for {} atoms",
                      crystal_structure().number_of_atoms());
            build_occupation_symmetrizer();
        }
        /**
         * A run starts with no input occupancies. Any left by an earlier run on
         * this iterator were another geometry's, and the mixer that would pair
         * them with this run's has been rebuilt without them.
         */
        input_projector_overlaps_by_spin_.clear();
        occupancy_residual_ = std::numeric_limits<Real>::max();
        if (occupations_are_preloaded())
            restore_one_center_occupations();
    }

    /**
     * Symmetrize the occupancies just accumulated and measure how far they are
     * from the ones that built D.
     *
     * They are used as they come: the augmentation charge on the grid is built
     * from them straight after this, so the output density is the density of
     * this iteration's ψ, compensation charge included. What moves ρ_ij towards
     * self-consistency is the mixing step in `mix_density`, not this one.
     */
    void accumulate_projector_overlaps() override {
        UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::accumulate_projector_overlaps();
        symmetrize_projector_overlaps();
        occupancy_residual_ = residual_against_input_occupations();
    }

    /**
     * Mix ρ_ij with the density, in the same step and with the same
     * coefficients.
     *
     * ρ_ij is recomputed from fresh ψ every step and feeds back through D, a
     * loop the density mixer cannot reach on its own: lowering the mixing beta
     * does nothing to it, which is how the problem identifies itself. Whether
     * the loop matters is a property of the dataset. The PseudoDojo Cu PAW
     * dataset has a second p channel carrying an augmentation charge of 25.2
     * electrons and D_ion of −71.8 Ry, giving a one-center D of ~217 Ry, and
     * fed straight back that loop oscillates between two states ±212 Ry apart.
     *
     * It used to be damped instead, ρ_ij moving 0.4 of the way to the fresh
     * array each step. That held copper, but it set the pace of every PAW
     * run: a 64-atom silicon cell whose energy and density had settled by
     * iteration 21 ran to iteration 32 waiting for the damped occupancies. As
     * part of the mixed state, ρ_ij is extrapolated from the same history as
     * the density, so a slow mode that history spans is removed rather than
     * waited out. The fixed point is unchanged: at self-consistency
     * ρ_ij^out = ρ_ij^in, mixed or not.
     *
     * The per-spin arrays are what is mixed, so ρ↑ + ρ↓ cannot drift from the
     * total: every spin channel is moved by the same linear combination, and
     * the total is their sum.
     *
     * A run's first iteration has no input occupancies -- see
     * `input_projector_overlaps_by_spin_` -- and passes only the density; its
     * output occupancies become the first input. The mixer starts its history
     * afresh when the occupancies first join it, since entries without them
     * cannot be extrapolated with entries that have them.
     */
    void mix_density(const std::vector<std::vector<Real>>& input_density_for_mixing) override {
        if (occupations_are_preloaded() || input_projector_overlaps_by_spin_.empty()) {
            UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::mix_density(
                input_density_for_mixing);
            if (!occupations_are_preloaded())
                input_projector_overlaps_by_spin_ = projector_overlap_coefficients_by_spin_;
            return;
        }
        AuxiliaryMixingVector occupations;
        occupations.input = flatten_by_spin(input_projector_overlaps_by_spin_);
        occupations.output = flatten_by_spin(projector_overlap_coefficients_by_spin_);
        occupations.metric_weight = occupancy_metric_weight_;
        mixer_->mix(input_density_for_mixing,
                    charge_density_real_,
                    number_of_spin_components(),
                    occupations);
        unflatten_by_spin(occupations.output, input_projector_overlaps_by_spin_);
    }

    /**
     * Both halves of the potential from the input state: the grid's V_Hxc from
     * the input density, and D's one-centre term with E¹ − Ẽ¹ from ρ_ij^in.
     *
     * E¹ − Ẽ¹ is set here for the reason E_Hartree and E_xc are set in the
     * base: it is a by-product of building the potential, evaluated at the
     * state the potential is built from. After a mixing step that is the mixed
     * one, which `compute_delta_escf_correction` carries back to the output; at
     * convergence `restore_density_at_convergence` has made it the output.
     *
     * A run reading ρ_ij from a checkpoint built the term once, when the
     * occupations were restored, and it stands for the whole run.
     */
    void update_effective_potential() override {
        UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::update_effective_potential();
        if (occupations_are_preloaded() || input_projector_overlaps_by_spin_.empty())
            return;
        auto timer_one_center_start = std::chrono::high_resolution_clock::now();
        refresh_one_center_terms();
        auto timer_one_center_end = std::chrono::high_resolution_clock::now();
        log::info(
            "    PAW one-center refresh: {:.1f} ms",
            std::chrono::duration<double, std::milli>(timer_one_center_end - timer_one_center_start)
                .count());
        energies_.one_center_energy = one_center_terms_.energy();
    }

    /**
     * At convergence the run reports the output state, as for the density: the
     * occupancies ψ produced become the ones D's one-centre term and E¹ − Ẽ¹
     * are built from, which `finalize()` does next through
     * `update_effective_potential()`.
     */
    void restore_density_at_convergence() override {
        UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::restore_density_at_convergence();
        if (!occupations_are_preloaded())
            input_projector_overlaps_by_spin_ = projector_overlap_coefficients_by_spin_;
    }

    /**
     * The density residual alone cannot see the on-site channel.
     *
     * ρ_ij reaches the grid only through the compensation charge, which is
     * confined to the augmentation sphere and so sits at the high-|G| end the
     * Hartree metric's 1/|G|² weight suppresses -- and only the combinations of
     * ρ_ij that carry a multipole moment reach the grid at all -- while the
     * one-center energy integrates every one of them. Measured on Cu PAW at
     * 80 Ry, when ρ_ij was damped rather than mixed, the density residual ran
     * two to four orders of magnitude below ‖δρ_ij‖² near convergence (at
     * dr2 = 1.5e-13 the occupancy residual was still 6.7e-10), and exiting on
     * dr2 alone left ~0.6 mRy of scatter in the total energy. Mixing ρ_ij with
     * the density lets one solver drive both, but it does not make dr2 report
     * what the grid cannot see, so the exit still asks both.
     *
     * Same reasoning, same shape as the DFT+U occupation-matrix gate in
     * `PlanewavePseudopotentialKohnShamSCFIterator::is_iteration_converged()`:
     * the density can be self-consistent while a potential built from a
     * still-relaxing occupancy is not.
     *
     * `occupancy_residual_` is refreshed in `accumulate_projector_overlaps()`,
     * which `perform_iteration()` always runs before this is checked, so it is
     * never stale by an iteration, and every rank holds the same value -- see
     * `residual_against_input_occupations` for why that takes a reduction.
     */
    bool is_iteration_converged() const override {
        return UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::is_iteration_converged() &&
               occupancy_residual_ < convergence_threshold_;
    }

    /**
     * The occupancy residual beside dr2 on the iteration line, so that the
     * second half of the exit condition is as visible as the first. Left off
     * while there is nothing to report: the first iteration, and a run whose
     * occupations came from a checkpoint.
     */
    [[nodiscard]] std::string additional_residual_report() const override {
        if (occupations_are_preloaded() || occupancy_residual_ == std::numeric_limits<Real>::max())
            return "";
        return fmt::format("   occupancy residual = {:.2e}", occupancy_residual_);
    }

    void prepare_hamiltonian() override {
        UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::prepare_hamiltonian();
        /**
         * The base wired its own D into the quantum system; the one-center
         * term is added to that same matrix in place, so nothing downstream
         * needs to know a PAW branch exists.
         */
        add_one_center_to_d_matrix();
    }

    /**
     * −Σ_σ Σ_a Σ_ij ρ^out_ij D^oc_ij(ρ^in), on top of the base's −∫ρ·V_Hxc.
     *
     * The base's term corrects for the grid potential inside the band energy;
     * this corrects for the on-site potential that entered it through D. They
     * are the same correction applied to two different parts of the same sum,
     * which is why this adds rather than replaces.
     *
     * It has to remove exactly what the band energy holds: ψ_out's projections
     * against the D this iteration was diagonalized with. Both are what it sees
     * when it runs. `projector_overlap_coefficients_by_spin_` is ρ^out, and the
     * one-centre term is still the one built from ρ^in, rebuilt only with the
     * potential (`update_effective_potential`). The grid half matches the same
     * way, because the compensation charge in the output density was built from
     * ρ^out as well, so ∫ρ_out·V_in removes exactly the Σ ρ^out_ij ∫V_in·Q_ij
     * the band energy holds.
     */
    Real compute_double_counting_correction() const override {
        Real correction = UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::
            compute_double_counting_correction();
        return correction -
               contract_with_one_center_potential(projector_overlap_coefficients_by_spin_);
    }

    /**
     * The base's −∫(ρ_mix − ρ_out)·V_Hxc(ρ_mix), and its one-centre counterpart
     * −Σ (ρ_ij^mix − ρ_ij^out)·D^oc(ρ^mix).
     *
     * E¹ − Ẽ¹ is evaluated at the mixed occupancies for the reason E_Hxc is
     * evaluated at the mixed density: that is the state the next potential is
     * built from. The first-order term carries it back to the output,
     *
     *   E¹(ρ^out) ≈ E¹(ρ^mix) − Σ (ρ^mix − ρ^out) · D^oc(ρ^mix),
     *
     * so the energy reported each iteration is second order in the residual
     * of either channel. Without it the energy carried an error first order in
     * the on-site residual: on silicon PAW at Γ that kept it drifting by
     * ~3e-9 Ry per iteration after the density residual had reached 1e-14.
     *
     * Not on a run reading ρ_ij from a checkpoint: its occupancies are held
     * rather than mixed, and E¹ − Ẽ¹ stays the checkpoint's.
     */
    Real compute_delta_escf_correction() const override {
        Real correction =
            UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::compute_delta_escf_correction();
        if (occupations_are_preloaded())
            return correction;
        return correction -
               (contract_with_one_center_potential(input_projector_overlaps_by_spin_) -
                contract_with_one_center_potential(projector_overlap_coefficients_by_spin_));
    }

    void compute_energy_components() override {
        UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::compute_energy_components();
        energies_.one_center_energy = one_center_terms_.energy();
    }

    void report_convergence_details() override {
        UltrasoftPlanewavePseudopotentialKohnShamSCFIterator::report_convergence_details();
        /**
         * Second rung of the failure ladder. Printed in QE's labels and order
         * for readability, but see `BranchTotals`: QE's four values are on a
         * different footing and are not directly differenceable against these.
         */
        const auto& branches = one_center_terms_.branch_totals();
        log::info("      -> PAW hartree energy AE = {:14.9f}", branches.all_electron_hartree);
        log::info("      -> PAW hartree energy PS = {:14.9f}", branches.pseudo_hartree);
        log::info("      -> PAW xc energy AE      = {:14.9f}", branches.all_electron_xc);
        log::info("      -> PAW xc energy PS      = {:14.9f}", branches.pseudo_xc);
    }

  private:
    /**
     * Put the checkpoint's ρ_ij where the one-centre engine reads it, and build
     * the term from it now, before the first Hamiltonian is prepared.
     *
     * Refused when the arrays do not have this run's shape -- another cell, a
     * different spin treatment or other datasets -- since reading them anyway
     * would build D from some other calculation's atoms.
     */
    void restore_one_center_occupations() {
        const auto& preloaded = preloaded_one_center_occupations_;
        if (preloaded.size() != projector_overlap_coefficients_by_spin_.size())
            throw std::runtime_error(
                "PAW: the checkpoint's on-site occupations have " +
                std::to_string(preloaded.size()) + " spin channel(s), but this run has " +
                std::to_string(projector_overlap_coefficients_by_spin_.size()) +
                ". A non-self-consistent run must use the spin treatment of the SCF that wrote "
                "the checkpoint.");
        for (size_t spin = 0; spin < preloaded.size(); spin++) {
            const auto& expected = projector_overlap_coefficients_by_spin_[spin];
            if (preloaded[spin].rows() != expected.rows() ||
                preloaded[spin].cols() != expected.cols())
                throw std::runtime_error(
                    "PAW: the checkpoint's on-site occupations are " +
                    std::to_string(preloaded[spin].rows()) + " by " +
                    std::to_string(preloaded[spin].cols()) + ", but this run's are " +
                    std::to_string(expected.rows()) + " by " + std::to_string(expected.cols()) +
                    ". A non-self-consistent run must use the structure and datasets of the "
                    "SCF that wrote the checkpoint.");
        }
        projector_overlap_coefficients_by_spin_ = preloaded;
        auto& total = projector_overlap_coefficients_.raw();
        std::fill(total.begin(), total.end(), 0.0);
        for (const auto& per_spin : preloaded) {
            const auto& values = per_spin.raw();
            for (size_t index = 0; index < total.size(); index++)
                total[index] += values[index];
        }
        input_projector_overlaps_by_spin_ = preloaded;
        refresh_one_center_terms();
        log::info("     PAW: one-center terms built from the checkpoint's on-site occupations");
    }

    /**
     * Whether ρ_ij was handed over from a checkpoint, and so is held for the
     * whole run rather than made self-consistent by it.
     */
    [[nodiscard]] bool occupations_are_preloaded() const {
        return !preloaded_one_center_occupations_.empty();
    }

    /**
     * Build the ρ_ij symmetrizer from this cell's operations and datasets.
     *
     * Skipped, leaving the symmetrizer inactive, exactly when the density
     * symmetrizer stood down: `control.disable_symmetry`, or a cell whose only
     * operation is the identity. The first is a correctness condition rather
     * than an optimization — `disable_symmetry` is the escape hatch for a cell
     * whose spglib operations are not the ones the user means — and the second
     * is a no-op either way. A Γ-only run is not among them: its half-sphere
     * basis keeps the point group, and its density is symmetrized. Asking the density
     * symmetrizer rather than re-deriving the conditions keeps the two from
     * drifting apart, which is what matters: ρ_ij and the grid density are two
     * halves of one charge density, and symmetrizing one without the other
     * would make the energy a functional of neither.
     *
     * The channel layout comes from the projector mapping table's own
     * per-channel radial index and l, so the expansion rule lives in one place.
     */
    void build_occupation_symmetrizer() {
        if (!density_symmetrizer_.is_initialized())
            return;
        const auto& basis = quantum_system_snapshot_->pseudopotential_basis();
        std::vector<paw_one_center::ChannelAngularLayout> layout_by_species;
        layout_by_species.reserve(static_cast<size_t>(crystal_structure().number_of_species()));
        for (int species_index = 0; species_index < crystal_structure().number_of_species();
             species_index++) {
            int channels = basis.number_of_projector_channels(species_index);
            std::vector<int> beta_index(static_cast<size_t>(channels));
            std::vector<int> angular_momentum(static_cast<size_t>(channels));
            for (int channel = 0; channel < channels; channel++) {
                beta_index[static_cast<size_t>(channel)] =
                    basis.projector_to_beta_index(species_index, channel);
                angular_momentum[static_cast<size_t>(channel)] =
                    basis.projector_angular_momentum(species_index, channel);
            }
            layout_by_species.push_back(
                paw_one_center::build_channel_angular_layout(beta_index, angular_momentum));
        }
        occupation_symmetrizer_.build(
            crystal_structure(), cached_symmetry_operations(), std::move(layout_by_species));
        if (occupation_symmetrizer_.is_active())
            log::info("     PAW: on-site occupations symmetrized over {} symmetry operations",
                      occupation_symmetrizer_.number_of_symmetry_operations());
    }

    /**
     * Restore to ρ_ij the symmetry the irreducible-wedge sum does not carry.
     *
     * Before the residual is measured and before the augmentation charge is
     * built, so both see the quantity the one-centre term will be built from.
     * The mixer keeps it symmetric: its step is a linear combination of
     * symmetric arrays.
     *
     * Every array, per-spin and total together: they are the same numbers
     * summed differently, and symmetrization is linear, so averaging them
     * apart cannot make them disagree.
     *
     * Needs no reduction of its own: the base has already pool- and
     * band-reduced these arrays, so every rank runs the same arithmetic on the
     * same values and lands on the same answer.
     *
     * Not on a run reading ρ_ij from a checkpoint. There the occupations that
     * matter came from an SCF that already symmetrized them, and this pass's
     * own k-points are a band path — an arbitrary set, not a mesh closed under
     * the point group — so averaging what it accumulates over the group would
     * assert a symmetry the sampling does not have.
     */
    void symmetrize_projector_overlaps() {
        if (!occupation_symmetrizer_.is_active() || occupations_are_preloaded())
            return;
        occupation_symmetrizer_.symmetrize(crystal_structure(), projector_overlap_coefficients_);
        for (auto& per_spin : projector_overlap_coefficients_by_spin_)
            occupation_symmetrizer_.symmetrize(crystal_structure(), per_spin);
    }

    /**
     * ‖ρ_ij^out − ρ_ij^in‖²: the largest of the per-spin values and the
     * total's, or the unconverged sentinel while there is no input.
     *
     * Reduced to its maximum over k-point pools. ρ^out is the same on every
     * rank, but ρ^in came out of the mixer, whose coefficients are built from
     * each rank's own transforms of the density; FFTW plans are timed per
     * rank, so pools can carry ρ^in differing in the last bits, and with it
     * this residual. It gates the SCF exit, a branch every rank must take
     * alike.
     */
    [[nodiscard]] Real residual_against_input_occupations() const {
        const auto& output = projector_overlap_coefficients_by_spin_;
        const auto& input = input_projector_overlaps_by_spin_;
        if (input.empty() || input.size() != output.size())
            return std::numeric_limits<Real>::max();
        Real largest = 0.0;
        std::vector<Real> total_difference;
        for (size_t spin = 0; spin < output.size(); spin++) {
            const auto& output_values = output[spin].raw();
            const auto& input_values = input[spin].raw();
            if (input_values.size() != output_values.size())
                return std::numeric_limits<Real>::max();
            total_difference.resize(output_values.size(), 0.0);
            Real spin_residual = 0.0;
            for (size_t index = 0; index < output_values.size(); index++) {
                Real difference = output_values[index] - input_values[index];
                spin_residual += difference * difference;
                total_difference[index] += difference;
            }
            largest = std::max(largest, spin_residual);
        }
        Real total_residual = 0.0;
        for (Real difference : total_difference)
            total_residual += difference * difference;
        largest = std::max(largest, total_residual);
        execution_policy().reduce_scalar_max(largest);
        return largest;
    }

    /// The per-spin occupancy arrays laid end to end, the shape the mixer takes.
    [[nodiscard]] static std::vector<Real>
    flatten_by_spin(const std::vector<Matrix<Real>>& occupations_by_spin) {
        std::vector<Real> flattened;
        for (const auto& per_spin : occupations_by_spin)
            flattened.insert(flattened.end(), per_spin.raw().begin(), per_spin.raw().end());
        return flattened;
    }

    /// The inverse of `flatten_by_spin`, into arrays already of the right shape.
    static void unflatten_by_spin(const std::vector<Real>& flattened,
                                  std::vector<Matrix<Real>>& occupations_by_spin) {
        auto source = flattened.begin();
        for (auto& per_spin : occupations_by_spin) {
            auto& values = per_spin.raw();
            std::copy(source, source + static_cast<std::ptrdiff_t>(values.size()), values.begin());
            source += static_cast<std::ptrdiff_t>(values.size());
        }
    }

    /**
     * Rebuild the one-center energy and D from ρ_ij^in. Nothing to rebuild
     * from before a run's first occupancies exist; the term the engine already
     * holds stands until then.
     */
    void refresh_one_center_terms() {
        if (!one_center_terms_.is_active() || input_projector_overlaps_by_spin_.empty())
            return;
        std::vector<const Matrix<Real>*> coefficient_pointers_by_spin;
        coefficient_pointers_by_spin.reserve(input_projector_overlaps_by_spin_.size());
        for (const auto& per_spin : input_projector_overlaps_by_spin_)
            coefficient_pointers_by_spin.push_back(&per_spin);
        one_center_terms_.update_by_spin(
            crystal_structure(), coefficient_pointers_by_spin, projector_overlap_row_capacity());
    }

    void add_one_center_to_d_matrix() {
        if (!one_center_terms_.is_active())
            return;
        int number_of_atoms = crystal_structure().number_of_atoms();
        /**
         * Added to every spin channel's D, not the spin-free matrix: the base
         * built one D per channel, and `element()` reads those, so a correction
         * written only to the shared matrix would be dropped.
         */
        for (int spin = 0; spin < number_of_spin_components(); spin++) {
            std::vector<std::vector<Real>> corrections(number_of_atoms);
            for (int atom_index = 0; atom_index < number_of_atoms; atom_index++)
                corrections[atom_index] = one_center_terms_.d_correction(atom_index, spin);
            nonlocal_effective_potential_.add_per_atom_d_terms_for_spin(spin, corrections);
        }
    }

    /**
     * Σ_σ Σ_a Σ_ij ρ_ij D^oc_ij for the given occupancies, against the
     * one-centre term as it currently stands, over the same channel indexing
     * ρ_ij uses.
     */
    [[nodiscard]] Real contract_with_one_center_potential(
        const std::vector<Matrix<Real>>& coefficients_by_spin) const {
        if (!one_center_terms_.is_active())
            return 0.0;
        Real accumulated = 0.0;
        /**
         * Σ_σ Σ_a Σ_ij ρ^σ_ij D^oc,σ_ij — each channel's occupancies against its
         * own D. Pairing the spin-summed ρ_ij with one channel's D would
         * double count one channel and drop the other.
         *
         * Indexed by the atom's own channel count, which is the stride ρ_ij
         * is written with; see the note in `PawOneCenterTerms::update_by_spin`.
         */
        for (size_t spin = 0; spin < coefficients_by_spin.size(); spin++) {
            const auto& coefficients_for_spin = coefficients_by_spin[spin];
            for (int atom_index = 0; atom_index < crystal_structure().number_of_atoms();
                 atom_index++) {
                const auto& correction =
                    one_center_terms_.d_correction(atom_index, static_cast<int>(spin));
                if (correction.empty())
                    continue;
                int species_index = crystal_structure().species_type_index(atom_index);
                int number_of_channels = one_center_terms_.number_of_channels(species_index);
                for (int first = 0; first < number_of_channels; first++) {
                    for (int second = 0; second < number_of_channels; second++) {
                        accumulated +=
                            coefficients_for_spin[atom_index][first * number_of_channels + second] *
                            correction[first * number_of_channels + second];
                    }
                }
            }
        }
        return accumulated;
    }

    /**
     * Allocated row length of the projector overlap array.
     *
     * The ultrasoft iterator sizes ρ_ij rows by the *maximum* channel count
     * over species so a mixed cell's array is rectangular. It is **not** the
     * indexing stride: the accumulation writes at `i * nh_atom + j`. Passed
     * down only so the reader can bound-check itself.
     */
    [[nodiscard]] int projector_overlap_row_capacity() const {
        int maximum_channels = 0;
        const auto& basis = quantum_system_snapshot_->pseudopotential_basis();
        for (int species_index = 0; species_index < crystal_structure().number_of_species();
             species_index++)
            maximum_channels =
                std::max(maximum_channels, basis.number_of_projector_channels(species_index));
        return maximum_channels;
    }
};

} // namespace q3
