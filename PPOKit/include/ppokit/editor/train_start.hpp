/**
 * @file PPOKit/include/ppokit/editor/train_start.hpp
 * @brief Where the next Train starts from, in one sentence: the latest checkpoint and what
 *        the launch command does with it.
 * @details ppokit-run continues from checkpoints/latest.ppokit when it exists, `--resume`
 * requires it and `--fresh` archives the run and starts over. The studio says which of these
 * the next Train is, next to its buttons, from the command it is about to launch and the
 * checkpoint on disk. No GUI.
 *
 * @code
 * auto const checkpoint = ReadTrainCheckpoint(project.LatestCheckpoint());
 * std::string const line = DescribeTrainStart(checkpoint, TrainStartOf(arguments));
 * // "Latest checkpoint: update 870. Train resumes from it."
 * @endcode
 */
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief What the launch command asks of the training checkpoint. */
enum class TrainStart
{
    /** @brief No option: ppokit-run continues from the checkpoint when there is one. */
    Default,
    /** @brief `--resume`: the checkpoint is required. */
    Resume,
    /** @brief `--fresh`: the previous run is archived and training starts over. */
    Fresh,
};

/** @brief The training checkpoint found on disk. */
struct TrainCheckpoint final
{
    /** @brief Its update, or nothing when the file is not a readable PPOKit artifact. */
    std::optional<std::uint64_t> update;
};

/** @brief The start the arguments of a train command ask for (`--fresh` wins over `--resume`, as in ppokit-run). */
TrainStart TrainStartOf(std::vector<std::string> const& arguments);

/**
 * @brief Reads the training checkpoint of a project.
 * @param file checkpoints/latest.ppokit of the project.
 * @return Nothing when the file does not exist.
 */
std::optional<TrainCheckpoint> ReadTrainCheckpoint(std::filesystem::path const& file);

/** @brief One sentence or two: the checkpoint, then what Train does with it. */
std::string DescribeTrainStart(std::optional<TrainCheckpoint> const& checkpoint, TrainStart start);

} // namespace ppokit::editor
