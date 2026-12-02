#pragma once

/**
 * ExchangeCorrelationEvaluationGrid — the uniform real-space grid a whole cell is sampled on.
 *
 * What a functional that couples distant points needs to know about where its
 * points are: how many there are along each lattice vector, and the cell they
 * tile. Point (i1, i2, i3) sits at (i1/d1)·a1 + (i2/d2)·a2 + (i3/d3)·a3 and is
 * stored at the flat index i1·d2·d3 + i2·d3 + i3, so a field on this grid is a
 * row-major (d1, d2, d3) array. Every point carries the same integration weight,
 * point_volume().
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"

namespace q3 {

/// Dimensions and cell of a uniform real-space grid covering the whole cell.
class ExchangeCorrelationEvaluationGrid {
  public:
    /**
     * `dimensions` points along the lattice vectors of `crystal_structure`, in bohr.
     * The volume is the crystal's own, the number every other energy term
     * integrates with, so this grid's integrals agree with theirs to the bit.
     */
    ExchangeCorrelationEvaluationGrid(const std::array<int, 3>& dimensions,
                                      const Crystal& crystal_structure)
        : dimensions_(dimensions)
        , lattice_vectors_(crystal_structure.lattice_vectors_bohr())
        , cell_volume_(crystal_structure.cell_volume()) {}

    /**
     * `dimensions` points along `lattice_vectors` (bohr, one per row), for a cell
     * that is not a crystal's (a model's test cell): the volume is the lattice's
     * determinant.
     */
    ExchangeCorrelationEvaluationGrid(const std::array<int, 3>& dimensions,
                                      const Matrix3x3& lattice_vectors)
        : dimensions_(dimensions)
        , lattice_vectors_(lattice_vectors)
        , cell_volume_(std::abs(lattice_vectors.determinant())) {}

    /// Number of points along each lattice vector.
    [[nodiscard]] const std::array<int, 3>& dimensions() const {
        return dimensions_;
    }

    /// Lattice vectors in bohr, one per row.
    [[nodiscard]] const Matrix3x3& lattice_vectors() const {
        return lattice_vectors_;
    }

    /// Cell volume in bohr³.
    [[nodiscard]] Real cell_volume() const {
        return cell_volume_;
    }

    /// Total number of grid points.
    [[nodiscard]] std::size_t number_of_points() const {
        return static_cast<std::size_t>(dimensions_[0]) * static_cast<std::size_t>(dimensions_[1]) *
               static_cast<std::size_t>(dimensions_[2]);
    }

    /// Integration weight of one point, in bohr³.
    [[nodiscard]] Real point_volume() const {
        return cell_volume_ / static_cast<Real>(number_of_points());
    }

    /// The Cartesian position of every point, in bohr, in storage order.
    [[nodiscard]] std::vector<Vector3D> point_positions() const {
        std::vector<Vector3D> positions;
        positions.reserve(number_of_points());
        for (int index_1 = 0; index_1 < dimensions_[0]; ++index_1) {
            for (int index_2 = 0; index_2 < dimensions_[1]; ++index_2) {
                for (int index_3 = 0; index_3 < dimensions_[2]; ++index_3) {
                    positions.push_back(
                        lattice_vectors_[0] * (static_cast<Real>(index_1) / dimensions_[0]) +
                        lattice_vectors_[1] * (static_cast<Real>(index_2) / dimensions_[1]) +
                        lattice_vectors_[2] * (static_cast<Real>(index_3) / dimensions_[2]));
                }
            }
        }
        return positions;
    }

    /**
     * The distance, in bohr, between the two faces of the cell that lattice
     * vector `direction` (0, 1 or 2) crosses: the cell volume over the area of
     * the face the other two vectors span. A sphere of radius r reaches
     * ceil(r / height) cells along that vector.
     */
    [[nodiscard]] Real height_along(int direction) const {
        const Vector3D face_normal =
            lattice_vectors_[(direction + 1) % 3].cross(lattice_vectors_[(direction + 2) % 3]);
        return cell_volume_ / face_normal.norm();
    }

  private:
    std::array<int, 3> dimensions_{0, 0, 0};
    Matrix3x3 lattice_vectors_;
    Real cell_volume_{0.0};
};

} // namespace q3
