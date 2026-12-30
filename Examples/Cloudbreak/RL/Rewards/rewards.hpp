// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/Rewards/rewards.hpp
 * @brief The reward channels of task.json: each one a function of the state before a step,
 *        the state after it and the settings.
 * @details Conventions (those of FlightControl3D and BlueDefense):
 *
 * - a raw value is of the order of 1 (an enemy lost on top of the objective is worth up to 2);
 *   the caller multiplies it by the channel's weight (task.json) and bounds the step's total;
 * - event: +1 or -1 at the step where it happens, or a share of it;
 * - running reward or cost: a value in [-1, 1] times the decision step, so a weight is worth so
 *   much per second whatever the rhythm of the game;
 * - difference: what a measure of the state gained over the step;
 * - potential: the channel is F = gamma Phi(s') - Phi(s) (Ng et al.). A terminal state
 *   carries no potential (Phi = 0, for a unit that is lost too): a defeat, a success and the
 *   time limit alike.
 *
 * A unit receives rewards for a step when it acted in it, that is when it was alive before
 * the step (decision 20: the last one to fall still gets its loss and the defeat). Team channels
 * go to every such unit. The functions are the same for both camps: they read the camp they are
 * asked about and never its name.
 *
 * The 18 channels, in task.json order, and why each is there:
 *
 * - OwnLoss (event, unit): lost in a collision, to a missile or in a hostile zone.
 * - OutOfArena (event, unit): lost at a limit of the arena. Never together with OwnLoss: a loss
 *   counts once, in the curve of its cause.
 * - SpeedAltitudeBand (potential, unit): stay at useful speeds and heights. As a potential it
 *   shows the way back into the band without making an excursion a way to earn or to lose.
 * - PatrolTracking (running, leader): fly along the racetrack. Paid per second and not as a
 *   potential: a potential is absorbed by the critic, and the laps learned at first were lost
 *   again (decision 82). Paid within the corridor that validates the lap: without that gate,
 *   leaders earned it beside or above the lap and validated none (decision 157).
 * - LapCompleted (event, leader): one share per gate crossed in order, taken back when the lap is
 *   broken. Under exploration noise a whole lap was almost never flown, so a reward at its end
 *   was almost never seen (decisions 82, 84); taking back stops turning on one gate (124).
 * - FormationKeeping (running, wingman): fly to the place in the wedge and hold it (decision
 *   137); in a fight a part of it remains, less as the fight comes closer (decision 179).
 * - Separation (running, unit): a cost before a collision with a teammate, while there is still
 *   time to turn; OwnLoss comes too late to say what to change.
 * - Engagement (difference + potential, team part + unit part): close in on the enemies, then
 *   point at one from the launch distance. The first part is dense from anywhere in the arena:
 *   it leads to a fight that the other channels only pay once won (decisions 89 to 92, 116).
 * - EnergyAdvantage (potential, unit): be higher or faster than the nearest enemy (decision 93).
 * - HitDealt (event, unit): the shooter's own share of a kill.
 * - RedNeutralization (event, team): an enemy out of the game, whatever put it out (decision 45),
 *   worth more when it threatened the objective: who guides, covers or draws a missile is paid
 *   as the shooter is.
 * - HitTaken (event, unit): a hit received. Its weight was lowered when the rewards were found to
 *   favour avoiding the fight: being shot down cost about twice what a kill earned, and a draw
 *   almost nothing (decision 108).
 * - ObjectiveStrike (event, unit): a hit on the enemy's ground objective.
 * - ThreatContainment (difference, team): push the enemies away from the objective, long before
 *   ObjectiveSurvival has anything to say.
 * - ObjectiveSurvival (event, team): the objective was destroyed.
 * - RedZoneDepth (running, unit): a cost that grows with the depth in a hostile zone, so that
 *   every metre towards the edge already lowers it.
 * - MissionOutcome (event, team): victory or defeat, what all the others serve.
 * - Timeout (event, team): the mission was not accomplished in time. A draw must cost nearly as
 *   much as a defeat, or waiting becomes the best policy (decision 108).
 *
 * How they add up over the steps of a copilot decision: mission_control.hpp. The weights are
 * checked for contradictions by tests/rewards_tests.cpp (CombatCoherence) and measured on
 * scripted flights by Tools/cloudbreak_reward_audit.cpp.
 */
#pragma once

#include "cloudbreak_layout.hpp"
#include "game.hpp"
#include "state.hpp"

#include <array>
#include <cstddef>
#include <filesystem>

namespace ppo::examples::cloudbreak {

/** @brief The reward channels, in task.json order. */
using Channel = task::TaskLayout::Reward::Channel;
/** @brief Number of reward channels. */
inline constexpr std::size_t ChannelCount = task::TaskLayout::Reward::Count;
/** @brief Raw (unweighted) value of every channel for one unit and one step. */
using ChannelValues = std::array<double, ChannelCount>;

/** @brief config/rewards.json: what the channels need beyond the game's settings. */
struct RewardSettings final
{
    /**
     * @brief Discount of one step of the game, gs: that of the potentials and of the sum over a
     *        copilot decision. The learner's (training.json "gamma") must be gs^pilot_steps.
     */
    double gamma{};
    /** @brief Largest magnitude of a step's weighted total. */
    double stepClamp{};
    /** @brief Band of airspeed the aircraft is asked to stay in, in m/s. */
    shared::obsnorm::Domain airspeedBand{};
    /** @brief Band of altitude above sea level the aircraft is asked to stay in, in metres. */
    shared::obsnorm::Domain altitudeBand{};
    /** @brief Airspeed outside the band that counts for a full deviation, in m/s. */
    double airspeedScale{};
    /** @brief Altitude outside the band that counts for a full deviation, in metres. */
    double altitudeScale{};
    /** @brief Distance to the wedge place at which a wingman's nearness is one half, in metres. */
    double formationScale{};
    /**
     * @brief Metres closed on the enemies that count for 1 of pursuit progress; also the distance
     *        beyond the launch distance at which the launch-position potential's proximity is one half.
     */
    double engagementScale{};
    /** @brief Difference of heights of energy with the nearest enemy that counts for a full advantage, in metres. */
    double energyScale{};
    /** @brief Look-ahead of the separation risk, in seconds. */
    double separationHorizon{};
    /** @brief Distance to keep from a teammate, in metres. */
    double separationMinimum{};
};

/**
 * @brief Reads config/rewards.json of a project.
 * @throws ConfigError naming the file and the field.
 */
RewardSettings LoadRewardSettings(std::filesystem::path const& project);

/**
 * @brief What a channel reads to value one unit's step.
 * @details Two complete states and nothing remembered in between: a reward can be computed
 *          again from the states alone, by a test or an audit.
 */
struct RewardContext final
{
    /** @brief The game before the step. */
    GameState const& before;
    /** @brief The game after the step, with the step's events. */
    GameState const& after;
    /** @brief Camp of the unit. */
    Side side;
    /** @brief Place of the unit in its team. */
    std::size_t slot;
    /** @brief The rules of the game. */
    GameSettings const& game;
    /** @brief The settings of the channels. */
    RewardSettings const& rewards;
};

/** @brief Raw value of one channel for the context's unit; 0 for a unit that did not act. */
double ChannelValue(Channel channel, RewardContext const& context) noexcept;

/** @brief Raw values of every channel for the context's unit. */
ChannelValues AllChannels(RewardContext const& context) noexcept;

/**
 * @brief Potential of a potential-based channel in one state, for one unit; 0 for the other
 *        channels, for a lost unit and in a terminal state.
 * @details Potential channels: SpeedAltitudeBand, Engagement (its launch-position part) and
 *          EnergyAdvantage. The value is what the unit will give back if it leaves the state.
 */
double ChannelPotential(Channel channel, GameState const& state, Side side, std::size_t slot,
    GameSettings const& game, RewardSettings const& rewards) noexcept;

/** @brief A step's reward: the weighted sum of the channels, bounded by the settings' clamp. */
double WeightedReward(ChannelValues const& raw, std::array<double, ChannelCount> const& weights,
    RewardSettings const& rewards) noexcept;

} // namespace ppo::examples::cloudbreak
