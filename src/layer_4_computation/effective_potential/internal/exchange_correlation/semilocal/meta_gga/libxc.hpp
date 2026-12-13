#pragma once

/**
 * LibXCMetaGGAExchangeCorrelationFunctional — a LibXC meta-GGA, which reads the
 * kinetic energy density τ beside the density and its gradient.
 *
 * The meta-GGA variant LibXC evaluates (MetaGGAExchangeCorrelationFunctional says
 * what every meta-GGA shares). evaluate() pulls ρ_σ, ∇ρ_σ and τ_σ from the evaluation, hands
 * them to LibXC, and pushes back the three partial derivatives of the energy
 * density e(ρ, σ, τ), with σ_σσ' = ∇ρ_σ·∇ρ_σ':
 *
 *     ∂e/∂ρ_σ
 *     ∂e/∂(∇ρ_σ) = Σ_pairs ∂e/∂σ_ab (δ_aσ ∇ρ_b + δ_bσ ∇ρ_a)
 *     ∂e/∂τ_σ
 *
 * over the pairs (a, b), a ≤ b, in LibXC's order: (↑↑), (↑↓), (↓↓) for a
 * spin-polarized density, the single (00) for an unpolarized one. One loop over
 * those pairs serves both, so nothing here asks which kind of density it has. The
 * τ derivative is pushed from every evaluation, zero where LibXC writes none, as
 * XCFunctional::reads_kinetic_energy_density() requires of a functional that reads τ.
 *
 * Units. LibXC works in Hartree with τ = ½ Σ f |∇ψ|², the convention Q3's τ is in.
 * Q3's energies are in Rydberg, so the energy and every derivative are doubled;
 * v_τ then comes out in Rydberg per Hartree-convention τ, which is what the
 * evaluation takes.
 *
 * The energy is e summed over the owned grid points times the volume of one
 * point, which whole_cell_grid() supplies. It refuses a density grid distributed
 * over MPI ranks, as the τ accumulator does, so such a run stops at its first
 * potential, before any solve.
 *
 * Both halves must be meta-GGAs: LibXC evaluates each family through its own
 * routine, and this class drives the meta-GGA one. A hybrid (which needs the
 * exact-exchange operator) and a functional of the density Laplacian (which no
 * evaluation supplies) are refused when constructed, by name and reason.
 *
 * Every LibXC functional Q3 builds screens the same points: the density threshold
 * is the one XC_LibXC sets, 1e-10 electrons per bohr³. A negative density, which a
 * plane-wave density can have where it is near zero, is taken as zero, so such a
 * point adds nothing to the energy or to any derivative.
 *
 * Like every meta-GGA it is its own pointwise form
 * (PointwiseMetaGGAExchangeCorrelation): compute() runs the same LibXC calls on
 * whatever points it is handed, with τ among the inputs, for a receiver whose
 * points carry weights of their own (the PAW one-center terms on their radial
 * grids). It reads only the LibXC handles, which LibXC does not write while it
 * evaluates, so concurrent calls are safe, as the form requires.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <xc.h>

#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/vector_field.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/internal/pointwise.hpp"

namespace q3 {

/// A LibXC meta-GGA exchange plus meta-GGA correlation, evaluated with τ.
class LibXCMetaGGAExchangeCorrelationFunctional : public MetaGGAExchangeCorrelationFunctional {
  public:
    /**
     * The meta-GGA with LibXC ids `exchange_id` and `correlation_id`, for
     * `number_of_spin_components` (1 or 2) spin channels; `functional_identifier`
     * is what the input called it, for messages.
     */
    LibXCMetaGGAExchangeCorrelationFunctional(int exchange_id,
                                              int correlation_id,
                                              int number_of_spin_components,
                                              const std::string& functional_identifier)
        : number_of_spin_components_(number_of_spin_components) {
        if (number_of_spin_components != 1 && number_of_spin_components != 2) {
            throw std::invalid_argument("A LibXC meta-GGA takes 1 or 2 spin components, got " +
                                        std::to_string(number_of_spin_components));
        }
        const int libxc_spin_polarization =
            number_of_spin_components == 2 ? XC_POLARIZED : XC_UNPOLARIZED;
        if (xc_func_init(&exchange_, exchange_id, libxc_spin_polarization) != 0) {
            throw std::runtime_error("LibXC: failed to initialize exchange functional id=" +
                                     std::to_string(exchange_id) + " for '" +
                                     functional_identifier + "'");
        }
        if (xc_func_init(&correlation_, correlation_id, libxc_spin_polarization) != 0) {
            xc_func_end(&exchange_);
            throw std::runtime_error("LibXC: failed to initialize correlation functional id=" +
                                     std::to_string(correlation_id) + " for '" +
                                     functional_identifier + "'");
        }
        try {
            ensure_evaluable(functional_identifier, "exchange", exchange_id, exchange_);
            ensure_evaluable(functional_identifier, "correlation", correlation_id, correlation_);
        } catch (...) {
            xc_func_end(&correlation_);
            xc_func_end(&exchange_);
            throw;
        }
        xc_func_set_dens_threshold(&exchange_, density_threshold);
        xc_func_set_dens_threshold(&correlation_, density_threshold);
        name_ = std::string(exchange_.info->name) + "+" + std::string(correlation_.info->name);
    }

    ~LibXCMetaGGAExchangeCorrelationFunctional() override {
        xc_func_end(&exchange_);
        xc_func_end(&correlation_);
    }

    LibXCMetaGGAExchangeCorrelationFunctional(const LibXCMetaGGAExchangeCorrelationFunctional&) =
        delete;
    LibXCMetaGGAExchangeCorrelationFunctional&
    operator=(const LibXCMetaGGAExchangeCorrelationFunctional&) = delete;

    /**
     * Evaluate LibXC on the owned grid points: returns the energy in Rydberg and
     * pushes ∂e/∂ρ_σ, ∂e/∂(∇ρ_σ) and ∂e/∂τ_σ for every channel.
     */
    [[nodiscard]] Real evaluate(ExchangeCorrelationEvaluation& evaluation) const override {
        const int spin_components = evaluation.number_of_spin_components();
        if (spin_components != number_of_spin_components_) {
            /**
             * A LibXC handle is initialized for one spin mode and misreads the
             * arrays of the other, returning finite and wrong numbers.
             */
            throw std::logic_error("The meta-GGA '" + name_ + "' was built for " +
                                   std::to_string(number_of_spin_components_) +
                                   " spin component(s) but is evaluated on a density with " +
                                   std::to_string(spin_components));
        }
        const Real point_volume = evaluation.whole_cell_grid().point_volume();

        const std::size_t channels = static_cast<std::size_t>(spin_components);
        std::vector<const std::vector<Real>*> density(channels);
        std::vector<const ExchangeCorrelationEvaluationVectorField*> gradient(channels);
        std::vector<const std::vector<Real>*> kinetic_energy_density(channels);
        for (std::size_t spin = 0; spin < channels; ++spin) {
            density[spin] = &evaluation.density(static_cast<int>(spin));
            gradient[spin] = &evaluation.density_gradient(static_cast<int>(spin));
            kinetic_energy_density[spin] =
                &evaluation.kinetic_energy_density(static_cast<int>(spin));
        }
        const std::size_t points = density[0]->size();
        const std::vector<std::pair<std::size_t, std::size_t>> pairs = gradient_pairs(channels);

        // LibXC's input layout: the channels (or pairs) of one point are adjacent.
        std::vector<double> rho(points * channels);
        std::vector<double> sigma(points * pairs.size());
        std::vector<double> tau(points * channels);
        for (std::size_t point = 0; point < points; ++point) {
            for (std::size_t spin = 0; spin < channels; ++spin) {
                rho[point * channels + spin] = std::max((*density[spin])[point], 0.0);
                tau[point * channels + spin] = (*kinetic_energy_density[spin])[point];
            }
            for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
                const ExchangeCorrelationEvaluationVectorField& first =
                    *gradient[pairs[pair].first];
                const ExchangeCorrelationEvaluationVectorField& second =
                    *gradient[pairs[pair].second];
                sigma[point * pairs.size() + pair] = first.x[point] * second.x[point] +
                                                     first.y[point] * second.y[point] +
                                                     first.z[point] * second.z[point];
            }
        }

        // Exchange and correlation, each evaluated by LibXC, summed.
        std::vector<double> energy_per_particle;
        std::vector<double> density_derivative;
        std::vector<double> sigma_derivative;
        std::vector<double> kinetic_energy_density_derivative;
        evaluate_components(points,
                            channels,
                            pairs.size(),
                            rho,
                            sigma,
                            tau,
                            energy_per_particle,
                            density_derivative,
                            sigma_derivative,
                            kinetic_energy_density_derivative);

        Real energy = 0.0;
        for (std::size_t point = 0; point < points; ++point) {
            Real total_density = 0.0;
            for (std::size_t spin = 0; spin < channels; ++spin) {
                total_density += rho[point * channels + spin];
            }
            energy += total_density * energy_per_particle[point];
            ensure_finite(point,
                          channels,
                          pairs.size(),
                          rho,
                          sigma,
                          tau,
                          energy_per_particle,
                          density_derivative,
                          sigma_derivative,
                          kinetic_energy_density_derivative);
        }

        // Hartree to Rydberg, then one push of each derivative per channel.
        const Real to_rydberg = constants::electron_charge_squared_rydberg;
        std::vector<ExchangeCorrelationEvaluationVectorField> gradient_derivative(channels);
        for (ExchangeCorrelationEvaluationVectorField& field : gradient_derivative) {
            field.x.assign(points, 0.0);
            field.y.assign(points, 0.0);
            field.z.assign(points, 0.0);
        }
        for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
            const std::size_t first = pairs[pair].first;
            const std::size_t second = pairs[pair].second;
            for (std::size_t point = 0; point < points; ++point) {
                const Real weight = to_rydberg * sigma_derivative[point * pairs.size() + pair];
                // ∂σ_ab/∂(∇ρ_a) = ∇ρ_b and ∂σ_ab/∂(∇ρ_b) = ∇ρ_a; twice ∇ρ_a when a = b.
                gradient_derivative[first].x[point] += weight * gradient[second]->x[point];
                gradient_derivative[first].y[point] += weight * gradient[second]->y[point];
                gradient_derivative[first].z[point] += weight * gradient[second]->z[point];
                gradient_derivative[second].x[point] += weight * gradient[first]->x[point];
                gradient_derivative[second].y[point] += weight * gradient[first]->y[point];
                gradient_derivative[second].z[point] += weight * gradient[first]->z[point];
            }
        }
        for (std::size_t spin = 0; spin < channels; ++spin) {
            std::vector<Real> channel_density_derivative(points);
            std::vector<Real> channel_kinetic_energy_density_derivative(points);
            for (std::size_t point = 0; point < points; ++point) {
                channel_density_derivative[point] =
                    to_rydberg * density_derivative[point * channels + spin];
                channel_kinetic_energy_density_derivative[point] =
                    to_rydberg * kinetic_energy_density_derivative[point * channels + spin];
            }
            evaluation.add_density_derivative(static_cast<int>(spin), channel_density_derivative);
            evaluation.add_density_gradient_derivative(static_cast<int>(spin),
                                                       gradient_derivative[spin]);
            evaluation.add_kinetic_energy_density_derivative(
                static_cast<int>(spin), channel_kinetic_energy_density_derivative);
        }
        return to_rydberg * energy * point_volume;
    }

    /// The names LibXC gives the exchange and the correlation, joined by '+'.
    [[nodiscard]] std::string name() const override {
        return name_;
    }

    /// The spin mode the LibXC handles were initialized for.
    [[nodiscard]] int number_of_spin_components() const override {
        return number_of_spin_components_;
    }

    /**
     * The functional at the points of the inputs, in the layout and units
     * PointwiseMetaGGAExchangeCorrelation states: e per unit volume and its
     * three partial derivatives, in Rydberg.
     */
    void compute(const std::vector<Real>& density,
                 const std::vector<Real>& gradient_products,
                 const std::vector<Real>& kinetic_energy_density,
                 std::vector<Real>& energy_density,
                 std::vector<Real>& density_derivative,
                 std::vector<Real>& gradient_product_derivative,
                 std::vector<Real>& kinetic_energy_density_derivative) const override {
        const std::size_t channels = static_cast<std::size_t>(number_of_spin_components_);
        const std::size_t number_of_pairs = number_of_gradient_products(number_of_spin_components_);
        const std::size_t points = density.size() / channels;
        if (density.size() != points * channels ||
            gradient_products.size() != points * number_of_pairs ||
            kinetic_energy_density.size() != points * channels) {
            throw std::invalid_argument(
                "The meta-GGA '" + name_ + "' was handed point arrays that do not agree: " +
                std::to_string(density.size()) + " densities, " +
                std::to_string(gradient_products.size()) + " gradient products and " +
                std::to_string(kinetic_energy_density.size()) + " kinetic energy densities for " +
                std::to_string(number_of_spin_components_) + " spin component(s)");
        }
        std::vector<double> rho(density.size());
        for (std::size_t index = 0; index < density.size(); ++index) {
            rho[index] = std::max(density[index], 0.0);
        }
        std::vector<double> energy_per_particle;
        evaluate_components(points,
                            channels,
                            number_of_pairs,
                            rho,
                            gradient_products,
                            kinetic_energy_density,
                            energy_per_particle,
                            density_derivative,
                            gradient_product_derivative,
                            kinetic_energy_density_derivative);

        const Real to_rydberg = constants::electron_charge_squared_rydberg;
        energy_density.resize(points);
        for (std::size_t point = 0; point < points; ++point) {
            ensure_finite(point,
                          channels,
                          number_of_pairs,
                          rho,
                          gradient_products,
                          kinetic_energy_density,
                          energy_per_particle,
                          density_derivative,
                          gradient_product_derivative,
                          kinetic_energy_density_derivative);
            Real total_density = 0.0;
            for (std::size_t spin = 0; spin < channels; ++spin) {
                total_density += rho[point * channels + spin];
            }
            energy_density[point] = to_rydberg * total_density * energy_per_particle[point];
        }
        for (Real& value : density_derivative) {
            value *= to_rydberg;
        }
        for (Real& value : gradient_product_derivative) {
            value *= to_rydberg;
        }
        for (Real& value : kinetic_energy_density_derivative) {
            value *= to_rydberg;
        }
    }

  private:
    /// The density below which LibXC returns nothing, as XC_LibXC sets it.
    static constexpr double density_threshold = 1e-10;

    /// The index pairs (a, b), a ≤ b, of the gradient products, in LibXC's order.
    [[nodiscard]] static std::vector<std::pair<std::size_t, std::size_t>>
    gradient_pairs(std::size_t channels) {
        std::vector<std::pair<std::size_t, std::size_t>> pairs;
        for (std::size_t first = 0; first < channels; ++first) {
            for (std::size_t second = first; second < channels; ++second) {
                pairs.emplace_back(first, second);
            }
        }
        return pairs;
    }

    static void add_into(std::vector<double>& total, const std::vector<double>& addition) {
        for (std::size_t index = 0; index < total.size(); ++index) {
            total[index] += addition[index];
        }
    }

    /**
     * LibXC's exchange plus its correlation at `points` points, in LibXC's own
     * layout and units (Hartree, energy per particle): the sum of the two
     * components' outputs, which are resized and overwritten. The Laplacian is
     * handed over as zeros: no functional this class accepts reads it.
     */
    void evaluate_components(std::size_t points,
                             std::size_t channels,
                             std::size_t number_of_pairs,
                             const std::vector<double>& rho,
                             const std::vector<double>& sigma,
                             const std::vector<double>& tau,
                             std::vector<double>& energy_per_particle,
                             std::vector<double>& density_derivative,
                             std::vector<double>& sigma_derivative,
                             std::vector<double>& kinetic_energy_density_derivative) const {
        const std::vector<double> laplacian(points * channels, 0.0);
        energy_per_particle.assign(points, 0.0);
        density_derivative.assign(points * channels, 0.0);
        sigma_derivative.assign(points * number_of_pairs, 0.0);
        kinetic_energy_density_derivative.assign(points * channels, 0.0);
        std::vector<double> component_energy(points);
        std::vector<double> component_density_derivative(points * channels);
        std::vector<double> component_sigma_derivative(points * number_of_pairs);
        std::vector<double> component_laplacian_derivative(points * channels);
        std::vector<double> component_kinetic_energy_density_derivative(points * channels);
        for (const xc_func_type* component : {&exchange_, &correlation_}) {
            /**
             * LibXC writes ∂e/∂τ only for a functional that reads τ, and the
             * Laplacian derivative only for one that reads the Laplacian; what it
             * does not write stays zero.
             */
            std::fill(component_energy.begin(), component_energy.end(), 0.0);
            std::fill(
                component_density_derivative.begin(), component_density_derivative.end(), 0.0);
            std::fill(component_sigma_derivative.begin(), component_sigma_derivative.end(), 0.0);
            std::fill(
                component_laplacian_derivative.begin(), component_laplacian_derivative.end(), 0.0);
            std::fill(component_kinetic_energy_density_derivative.begin(),
                      component_kinetic_energy_density_derivative.end(),
                      0.0);
            xc_mgga_exc_vxc(const_cast<xc_func_type*>(component),
                            points,
                            rho.data(),
                            sigma.data(),
                            laplacian.data(),
                            tau.data(),
                            component_energy.data(),
                            component_density_derivative.data(),
                            component_sigma_derivative.data(),
                            component_laplacian_derivative.data(),
                            component_kinetic_energy_density_derivative.data());
            add_into(energy_per_particle, component_energy);
            add_into(density_derivative, component_density_derivative);
            add_into(sigma_derivative, component_sigma_derivative);
            add_into(kinetic_energy_density_derivative,
                     component_kinetic_energy_density_derivative);
        }
    }

    /**
     * Refuse a point where LibXC returned a value that is not finite, naming the
     * point and its inputs. Without this a NaN reaches the potential and surfaces
     * a step later as a failed eigensolve.
     */
    void ensure_finite(std::size_t point,
                       std::size_t channels,
                       std::size_t number_of_pairs,
                       const std::vector<double>& rho,
                       const std::vector<double>& sigma,
                       const std::vector<double>& tau,
                       const std::vector<double>& energy_per_particle,
                       const std::vector<double>& density_derivative,
                       const std::vector<double>& sigma_derivative,
                       const std::vector<double>& kinetic_energy_density_derivative) const {
        bool finite = std::isfinite(energy_per_particle[point]);
        for (std::size_t spin = 0; spin < channels; ++spin) {
            finite = finite && std::isfinite(density_derivative[point * channels + spin]) &&
                     std::isfinite(kinetic_energy_density_derivative[point * channels + spin]);
        }
        for (std::size_t pair = 0; pair < number_of_pairs; ++pair) {
            finite = finite && std::isfinite(sigma_derivative[point * number_of_pairs + pair]);
        }
        if (finite) {
            return;
        }
        std::string inputs;
        auto describe = [&inputs](const char* label, double value) {
            std::array<char, 64> buffer{};
            std::snprintf(buffer.data(),
                          buffer.size(),
                          "%s%s=%.17g",
                          inputs.empty() ? "" : ", ",
                          label,
                          value);
            inputs += buffer.data();
        };
        for (std::size_t spin = 0; spin < channels; ++spin) {
            describe("rho", rho[point * channels + spin]);
            describe("tau", tau[point * channels + spin]);
        }
        for (std::size_t pair = 0; pair < number_of_pairs; ++pair) {
            describe("sigma", sigma[point * number_of_pairs + pair]);
        }
        throw std::runtime_error(std::string("LibXC ") + xc_version_string() +
                                 " returned a non-finite value for the meta-GGA '" + name_ +
                                 "' at grid point " + std::to_string(point) + " (" + inputs + ")");
    }

    /**
     * Refuse a component this class cannot evaluate completely: one outside the
     * meta-GGA family (including a hybrid, which LibXC files under a family of its
     * own), or one that reads the density Laplacian.
     */
    static void ensure_evaluable(const std::string& functional_identifier,
                                 const std::string& component_name,
                                 int component_id,
                                 const xc_func_type& component) {
        const std::string described = "'" + functional_identifier + "': " + component_name +
                                      " component id=" + std::to_string(component_id) + " ('" +
                                      std::string(component.info->name) + "')";
        if (component.info->family != XC_FAMILY_MGGA) {
            throw std::runtime_error(
                "Unsupported LibXC meta-GGA " + described +
                " is not a meta-GGA. Q3 evaluates a meta-GGA only when exchange and correlation "
                "are both meta-GGAs; a hybrid needs the exact-exchange operator, which Q3 does "
                "not implement.");
        }
        if ((component.info->flags & XC_FLAGS_NEEDS_LAPLACIAN) != 0) {
            throw std::runtime_error("Unsupported LibXC meta-GGA " + described +
                                     " reads the Laplacian of the density, which Q3 does not "
                                     "supply to a functional.");
        }
    }

    xc_func_type exchange_{};
    xc_func_type correlation_{};
    int number_of_spin_components_;
    std::string name_;
};

} // namespace q3
