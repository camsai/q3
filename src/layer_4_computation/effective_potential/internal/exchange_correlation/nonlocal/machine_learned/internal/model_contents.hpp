#pragma once

/**
 * MachineLearnedModelContents — the bytes of a model file whose pin was checked.
 *
 * Only MachineLearnedModelAsset::verified_contents() makes one: it reads the file
 * once and compares the SHA-256 of what it read with the pin. A runtime loads from
 * these bytes and never opens the path again, so the model it parses is the one
 * that was checked; a file swapped on disk between the check and the load changes
 * nothing. That is the case the pin exists for, since a TorchScript archive runs
 * code when it is loaded.
 */

#include <string>
#include <utility>

namespace q3 {

class MachineLearnedModelAsset;

/// A model file's contents, read and checked, with the path and entry point they came with.
class MachineLearnedModelContents {
  public:
    /// The file's bytes, exactly as read and checked.
    [[nodiscard]] const std::string& bytes() const {
        return bytes_;
    }

    /// Where the bytes were read from, for messages; never to be opened again.
    [[nodiscard]] const std::string& file_path() const {
        return file_path_;
    }

    /// The function of the model that returns the energy; empty means the format's default.
    [[nodiscard]] const std::string& entry_point() const {
        return entry_point_;
    }

  private:
    friend class MachineLearnedModelAsset;

    MachineLearnedModelContents(std::string bytes, std::string file_path, std::string entry_point)
        : bytes_(std::move(bytes))
        , file_path_(std::move(file_path))
        , entry_point_(std::move(entry_point)) {}

    std::string bytes_;
    std::string file_path_;
    std::string entry_point_;
};

} // namespace q3
