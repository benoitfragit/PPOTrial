// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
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
 * "gun_assist": true gives the learned team an assisted gun (automatic fire, unlimited rounds).
 * "aim_assist_deg" adds an aim assist: the gun leads an enemy in reach found within that
 * half-angle of the nose. With the assisted gun, the gun then also fires by itself; without
 * it, the pilot pulls the trigger and the gun leads the shot.
 * "start": "around" places each Red near a Blue in one of the engagement cases (StartAround)
 * instead of the two camps facing each other from their halves ("merge", the default).
 * "red_start": {"merge": 1, "around": 1} draws the start of each Red by these weights instead
 * (RedStartMix), with the around starts of StartAroundFamilies. "rotate_layout": true turns the
 * whole layout of an episode by a drawn quarter turn. "red_arrival": {"delayed_share": 0.5,
 * "window_s": [10, 60]} delays the arrival of the Reds in a share of the episodes (RedArrival).
 * "camp_start": {"north_fraction": [-0.85, -0.4], "east_fraction": [-0.85, 0.85],
 * "altitude_m": [900, 3100], "heading_spread_deg": 180, "enemy_clearance_m": 6000} replaces, for
 * this stage, the start box of arena.json in which each camp starts in its own half (CampStart).
 * "walls": false is free flight: the arena keeps its floor and its ceiling, not its side walls,
 * for a lone flight without Reds ("mission": "fly"), the course of the pilot.
 * Without these keys the episodes and their draws are those of a payload that never had them.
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

/**
 * @brief Delayed arrival of the scripted Reds: in a drawn share of the episodes, each Red
 *        arrives at its own drawn instant of a window; in the others, every Red is there
 *        from the start. A Red waiting for its arrival is pending (Unit::pending).
 */
struct RedArrival final
{
    /** @brief Share of the episodes whose Reds arrive late, in [0, 1]; 0: none (the option is off). */
    double delayedShare = 0.0;
    /** @brief Window of the arrival instants of a delayed episode, in seconds after its start. */
    double earliestSeconds = 0.0;
    double latestSeconds = 0.0;
};

/**
 * @brief Weights of the two starts drawn for each scripted Red (StageSettings::redStart):
 *        "merge" in the Reds' half, facing the Blues; "around" near a Blue drawn among the
 *        living ones, in a horizontal engagement case and one of three vertical families
 *        (above, level, below), drawn again until it fits the arena.
 */
struct RedStartMix final
{
    double merge = 0.0;
    double around = 0.0;
};

/**
 * @brief Start box of the stage, in place of arena.json's "start": where each camp starts in its
 *        own half (blue layout; the Reds by the half turn), with every aircraft at least
 *        enemyClearance away from every enemy already placed. Self-play uses it to vary the
 *        sides, heights and headings from which the enemies are first seen, out of weapon range.
 */
struct CampStart final
{
    /** @brief The stage sets its own start box; otherwise arena.json's applies. */
    bool set = false;
    /** @brief Start box, as fractions of the arena's half extents (blue layout). */
    double northMinimum = 0.0;
    double northMaximum = 0.0;
    double eastMinimum = 0.0;
    double eastMaximum = 0.0;
    /** @brief Start heights, in metres. */
    double altitudeMinimum = 0.0;
    double altitudeMaximum = 0.0;
    /** @brief Half width of the heading draw around the camp's facing, in radians (pi: any heading). */
    double headingSpread = 0.0;
    /** @brief Smallest distance, in metres, between an aircraft's start and any enemy's. */
    double enemyClearance = 0.0;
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
    /**
     * @brief Assisted gun, for the first combat stages: the guns of the learned team's loadout
     *        fire by themselves whenever they hold a firing solution (HasFiringSolution), and
     *        never run out of rounds. The pilot's own fire request is not read.
     */
    bool gunAssist = false;
    /**
     * @brief Assisted launcher, for the first combat stages: the missiles of the learned team's
     *        loadout leave by themselves when an enemy is locked within the scripted pilots'
     *        launch distance and cone (ReadyToLaunch). The copilot's own launch request is
     *        not read.
     */
    bool missileAssist = false;
    /**
     * @brief Aim assist of the learned team's guns: half-angle around the nose, in radians,
     *        within which the gun leads an enemy in reach by itself (AssistedFiringLine). With
     *        the assisted gun it also fires; without, it leads the shots the pilot asks for.
     *        0 for none: the gun fires along the nose only.
     */
    double aimAssist = 0.0;
    /**
     * @brief Each Red starts near a Blue (the Blue of its slot, modulo the Blues), in one of
     *        13 cases drawn at every episode: head-on, ahead on the same heading, crossing from
     *        either side, behind the Blue, abeam, oncoming or closing at three quarters, ahead
     *        1 km above or below; 1.5 to 4 km away, 500 m higher or lower at random besides.
     *        Otherwise the camps start in their halves, facing each other.
     */
    bool startAround = false;
    /** @brief Starts of the Reds drawn one by one (RedStartMix); startAround is then false. */
    bool redStartMixed = false;
    RedStartMix redStart{};
    /**
     * @brief The layout of each episode (starts, racetracks, objectives, hostile zones) is
     *        turned about the arena's centre by a quarter turn drawn among four: the Reds come
     *        from the north, the east, the south or the west. The arena is square.
     */
    bool rotateLayout = false;
    RedArrival redArrival{};
    CampStart campStart{};
    /** @brief Side of the square arena, in metres. */
    double arenaSide = 0.0;
    /** @brief Whether the side walls bound the arena (false: free flight, the pilot's course). */
    bool walls = true;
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
