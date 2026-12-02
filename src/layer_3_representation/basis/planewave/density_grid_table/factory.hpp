#pragma once

/**
 * create_planewave_density_grid_table() — the density-grid table a basis needs.
 *
 * A basis that stores the whole plane-wave sphere gets
 * FullSpherePlanewaveDensityGridTable;
 * the half sphere of a Γ-point basis gets GammaPointPlanewaveDensityGridTable,
 * which also places the −G half. The choice is made here, once, when the term
 * or accumulator that uses the table is built.
 */

#include <memory>

#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/full_sphere.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/gamma_point.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/init.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"

namespace q3 {

/// The table for the plane waves of `planewave_basis`; all three arguments are borrowed.
inline std::unique_ptr<PlanewaveDensityGridTable>
create_planewave_density_grid_table(const Crystal& crystal_structure,
                                    const PlanewaveBasis& planewave_basis,
                                    const KPointsGrid& kpoint_grid) {
    if (planewave_basis.is_gamma_only()) {
        return std::make_unique<GammaPointPlanewaveDensityGridTable>(
            crystal_structure, planewave_basis, kpoint_grid);
    }
    return std::make_unique<FullSpherePlanewaveDensityGridTable>(
        crystal_structure, planewave_basis, kpoint_grid);
}

} // namespace q3
