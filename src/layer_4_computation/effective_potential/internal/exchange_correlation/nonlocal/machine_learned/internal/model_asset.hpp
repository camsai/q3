#pragma once

/**
 * MachineLearnedModelAsset — the file a model is loaded from, and which file it
 * must be.
 *
 * A model file is the functional: two files under one name are two functionals,
 * and a result cannot be reproduced without knowing which one ran. So the asset
 * carries an optional SHA-256 pin, and verified_contents() reads the file once and
 * refuses it when its digest differs from the pin. content_sha256() only reports
 * the digest.
 *
 * The pin also matters for safety where the format can carry code (a
 * TorchScript archive executes on load): an add-on that distributes a public
 * model pins the published digests, and a runtime loads only the bytes
 * verified_contents() checked (MachineLearnedModelContents), so a substituted
 * file is refused before any runtime parses it.
 */

#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_contents.hpp"
#include "utils/sha256.hpp"

namespace q3 {

/// A model file with an optional pinned SHA-256 digest.
class MachineLearnedModelAsset {
  public:
    /**
     * The file at `file_path`; a non-empty `pinned_sha256` (lower-case hex) must
     * match it, and `entry_point` names the function to call when not the default.
     */
    explicit MachineLearnedModelAsset(std::string file_path,
                                      std::string pinned_sha256 = "",
                                      std::string entry_point = "")
        : file_path_(std::move(file_path))
        , pinned_sha256_(std::move(pinned_sha256))
        , entry_point_(std::move(entry_point)) {}

    /**
     * The function of the model file that returns the energy, for a format that
     * can hold several (a TorchScript module's method). Empty means the format's
     * own default.
     */
    [[nodiscard]] const std::string& entry_point() const {
        return entry_point_;
    }

    /// Where the model file is.
    [[nodiscard]] const std::string& file_path() const {
        return file_path_;
    }

    /// The SHA-256 of the file's contents, as lower-case hex; throws when the file cannot be read.
    [[nodiscard]] std::string content_sha256() const {
        return SHA256::hexadecimal_digest_of_file(file_path_);
    }

    /**
     * The file's bytes, read once and checked against the pin: the only form a
     * runtime loads a model from. Throws when the file cannot be read, or when a
     * pin is set and the digest of the bytes read differs from it.
     */
    [[nodiscard]] MachineLearnedModelContents verified_contents() const {
        std::ifstream file(file_path_, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Cannot read the model file '" + file_path_ + "'");
        }
        std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (!pinned_sha256_.empty()) {
            const std::string digest = SHA256::hexadecimal_digest(bytes);
            if (digest != pinned_sha256_) {
                throw std::runtime_error("The model file '" + file_path_ + "' has SHA-256 " +
                                         digest + " but " + pinned_sha256_ +
                                         " was required: this is not the model the run asked for");
            }
        }
        return MachineLearnedModelContents(std::move(bytes), file_path_, entry_point_);
    }

  private:
    std::string file_path_;
    std::string pinned_sha256_;
    std::string entry_point_;
};

} // namespace q3
