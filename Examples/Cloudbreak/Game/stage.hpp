/**
 * @file Examples/Cloudbreak/Game/stage.hpp
 * @brief What a curriculum stage sets in the game: the payload of curriculum.json.
 * @details ppokit-run owns the stages and their promotion; the game only reads the payload
 * of the stage it is given, for example
 *
 *     { "blue": 1, "mission": "patrol", "arena_km": 15, "max_seconds": 300 }
 *
 * A faulty payload is refused with an error naming the stage and the field.
 */
#pragma once

#include "state.hpp"

#include <cstddef>
#include <string>

namespace ppo::examples::cloudbreak {

/** @brief Validated payload of a stage. */
struct StageSettings final
{
    std::string name;
    std::size_t blue = 1;
    Mission mission = Mission::Fly;
    /** @brief Side of the square arena, in metres. */
    double arenaSide = 0.0;
    /** @brief Time limit of an episode, in seconds. */
    double maximumSeconds = 0.0;
};

/**
 * @brief Parses the payload of a stage.
 * @param name Name of the stage, for the errors.
 * @param payload JSON object of the stage.
 * @throws ConfigError naming the stage and the faulty field.
 */
StageSettings ParseStage(std::string const& name, std::string const& payload);

/** @brief The payload a stage was parsed from, as canonical JSON text (ParseStage reads it back). */
std::string StagePayload(StageSettings const& stage);

} // namespace ppo::examples::cloudbreak
