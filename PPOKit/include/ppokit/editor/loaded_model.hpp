/**
 * @file PPOKit/include/ppokit/editor/loaded_model.hpp
 * @brief Which model the running evaluation or inference loaded, read from what
 *        ppokit-run prints.
 * @details Before it evaluates or plays, ppokit-run resolves the selected policy (a role of
 * models.json, BEST, LATEST, the project default or a custom file), checks its SHA-256
 * and prints two lines:
 *
 * @verbatim
 *   Model BEST  /projects/t6/checkpoints/best/validation/policy.ppokit
 *   SHA-256 00d1...ade7  update 870  contract t6texan2@8
 * @endverbatim
 *
 * The tracker reads the lines of a run as they arrive and keeps that identity, so that
 * the studio shows, next to the project name, the model that is really loaded: its role,
 * its file, its checkpoint update and its digest. Nothing is guessed: without those two
 * lines there is no model to show. No GUI: the studio draws the result.
 */
#pragma once

#include <optional>
#include <string>

namespace ppokit::editor {

/** @brief Identity of a loaded model, as the program reported it. */
struct LoadedModel final
{
    /** @brief Role it was selected by: a models.json role, "BEST", "LATEST", "PROJECT" or "CUSTOM". */
    std::string role;
    /** @brief Absolute path of the policy file. */
    std::string file;
    /** @brief SHA-256 of the file, as verified by the program. */
    std::string sha256;
    /** @brief Checkpoint update of the policy, or "unknown". */
    std::string update;
};

/** @brief Follows the output of one run and keeps the model it reports loading. */
class LoadedModelTracker final
{
public:
    /** @brief Forgets the model of the previous run: a new program starts. */
    void StartRun() noexcept;

    /** @brief Reads one line of the program's output, in order. */
    void Read(std::string const& line);

    /** @brief The model reported by the current run, when both of its lines were read. */
    std::optional<LoadedModel> const& Model() const noexcept { return model_; }

private:
    /** @brief Role and file of a "Model" line waiting for its "SHA-256" line. */
    std::optional<LoadedModel> pending_;
    std::optional<LoadedModel> model_;
};

/**
 * @brief One line for a status bar: "BEST, update 870, SHA-256 00d13803d680... policy.ppokit".
 * @details The file is shown by its name and the digest by its first 12 characters; the
 * full path and digest belong in a tooltip (LoadedModel has them).
 */
std::string DescribeLoadedModel(LoadedModel const& model);

} // namespace ppokit::editor
