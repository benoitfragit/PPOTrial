/**
 * @file PPOKit/include/ppokit/editor/task_rewards.hpp
 * @brief The reward weights of task.json, as the studio changes them (no GUI).
 * @details task.json is the only source of the reward weights: ppokit-run gives them to the
 * environment for every training, evaluation and play, for a run that starts and for one that
 * resumes alike, and nothing changes them while a process runs. The studio therefore edits
 * them in task.json itself, between two runs. The result is checked by the parser of
 * ppokit-run (schema::ParseTaskSchema), so the studio never saves a task that training
 * would refuse.
 *
 * The weights are not part of the task contract: the saved models stay loadable and no
 * library has to be rebuilt. The weights a checkpoint was trained with stay recorded with it;
 * a run that resumes it says which ones task.json has changed since.
 */
#pragma once

#include "ppokit/schema/project.hpp"

#include <string>
#include <vector>

namespace ppokit::editor {

/**
 * @brief The text of task.json with the weights of its reward channels changed.
 * @param taskText Current text of task.json.
 * @param source File name quoted in error messages.
 * @param weights One weight per reward channel, in the order of task.json.
 * @details Only the "weight" of a channel whose weight differs is written; names, labels and
 * every other section are kept. The text is returned unchanged when no weight differs.
 * @throws std::runtime_error for a wrong number of weights or a weight that is not finite, or
 *         naming what the task parser refuses.
 */
std::string WithRewardWeights(std::string const& taskText, std::string const& source,
    std::vector<double> const& weights);

/**
 * @brief Changes the reward weights in the task.json of `project` (atomically).
 * @throws std::runtime_error as WithRewardWeights, or when the file cannot be read or written;
 *         the file is then unchanged.
 */
void SaveRewardWeights(schema::Project const& project, std::vector<double> const& weights);

} // namespace ppokit::editor
