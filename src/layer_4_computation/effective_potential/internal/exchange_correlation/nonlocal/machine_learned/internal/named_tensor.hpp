#pragma once

/**
 * NamedTensor — a named, shaped array of double-precision values.
 *
 * The unit of exchange between Q3 and a machine-learned model: a feature going
 * in, or the gradient of the energy with respect to that feature coming out.
 * Values are row-major (the last index runs fastest), which is the layout of a
 * contiguous PyTorch or NumPy array of the same shape, so a model runtime can
 * wrap the buffer without reordering it.
 *
 * Values are stored as doubles whatever they mean. A tensor of counts or
 * indices sets holds_integers, and a runtime then hands the model a 64-bit
 * integer tensor; such a tensor is never differentiated. A dimension may have
 * extent zero, which makes a tensor with a shape and no values -- some models
 * read a size from a shape alone.
 *
 * It is a plain type on purpose. Nothing that builds features or folds
 * gradients back includes a machine-learning library; only a model runtime
 * converts between this and the library's own tensors.
 */

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace q3 {

/// A named row-major array of doubles.
struct NamedTensor {
    std::string name;
    /// Extent of each dimension; the product is values.size().
    std::vector<std::size_t> shape;
    std::vector<double> values;
    /// True when the values are whole numbers the model reads as 64-bit integers.
    bool holds_integers{false};

    /**
     * Refuse this tensor when it does not hold `expected` values: a model's
     * gradient must have exactly as many values as the feature it belongs to.
     */
    void require_number_of_values(std::size_t expected) const {
        if (values.size() != expected) {
            throw std::invalid_argument("The tensor '" + name + "' has " +
                                        std::to_string(values.size()) + " values where " +
                                        std::to_string(expected) + " were expected");
        }
    }

    /// The number of elements `shape` describes.
    [[nodiscard]] std::size_t number_of_elements() const {
        std::size_t elements = 1;
        for (std::size_t extent : shape) {
            elements *= extent;
        }
        return elements;
    }
};

} // namespace q3
