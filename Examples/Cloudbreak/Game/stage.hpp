/**
 * @file Examples/Cloudbreak/Game/stage.hpp
 * @brief What a curriculum stage sets in the game: the payload of curriculum.json.
 * @details ppokit-run owns the stages and their promotion; the game only reads the payload
 * of the stage it is given, for example
 *
 *     { "blue": 1, "mission": "patrol", "arena_km": 15, "max_seconds": 300 }
 *     { "blue": 2, "red": 2, "mission": "combat", "opponent": "scripted",
 *       "red_types": { "fighter": 1 }, "arena_km": 15, "max_seconds": 300 }
 *
 * "red_types" gives each red type its weight in the draw of every Red of an episode.
 * "opponent": "frozen" is self-play: a frozen policy of the learned team flies the Reds.
 *
 * A faulty payload is refused with an error naming the stage and the field.
 */
#pragma once

#include "state.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace ppo::examples::cloudbreak {

/** @brief A red type of a stage and its weight in the draw of each Red. */
struct RedTypeShare final
{
    std::string type;
    double weight = 0.0;
};

/** @brief Validated payload of a stage. */
struct StageSettings final
{
    std::string name;
    std::size_t blue = 1;
    std::size_t red = 0;
    Mission mission = Mission::Fly;
    /**
     * @brief Self-play: the Reds are played by a frozen policy of the learned team, each camp
     *        has what the Blues have (loadout, objective, mirrored zones). The red types then
     *        serve the matches against scripted Reds of the same stage.
     */
    bool frozenOpponent = false;
    /** @brief Red types the Reds are drawn from, in name order; empty without Reds. */
    std::vector<RedTypeShare> redTypes;
    /** @brief The Blues have a ground objective to defend. */
    bool objective = false;
    /** @brief Hostile zones switched on: the first places of arena.json. */
    std::size_t hostileZones = 0;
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
