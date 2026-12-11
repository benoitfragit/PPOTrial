/**
 * @file Examples/Cloudbreak/Rewards/rewards.hpp
 * @brief The reward channels of task.json: each one a function of the state before a step,
 *        the state after it and the settings.
 * @details Conventions (those of FlightControl3D and BlueDefense):
 *
 * - a raw value is about 1 in magnitude; the environment multiplies it by the channel's
 *   weight and bounds the step's total;
 * - event: +1 or -1 at the step where it happens;
 * - running cost: a value in [-1, 0] times the decision step, so a weight is a cost per second;
 * - potential: the channel is F = gamma Phi(s') - Phi(s) (Ng et al.). A terminal state
 *   carries no potential (Phi = 0, for a unit that is lost too): a defeat, a success and the
 *   time limit alike.
 *
 * A unit receives rewards for a step when it acted in it, that is when it was alive before
 * the step. Team channels go to every such unit. The functions are the same for both camps:
 * they read the camp they are asked about and never its name.
 *
 * Channels whose rule belongs to the combat stages (weapons, objectives, hostile zones) are
 * in the table with no signal yet.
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
inline constexpr std::size_t ChannelCount = task::TaskLayout::Reward::Count;
/** @brief Raw (unweighted) value of every channel for one unit and one step. */
using ChannelValues = std::array<double, ChannelCount>;

/** @brief config/rewards.json: what the channels need beyond the game's settings. */
struct RewardSettings final
{
    /** @brief Discount of the potentials; it must be the learner's (training.json "gamma"). */
    double gamma{};
    /** @brief Largest magnitude of a step's weighted total. */
    double stepClamp{};
    /** @brief Band of airspeed and height the aircraft is asked to stay in. */
    shared::obsnorm::Domain airspeedBand{};
    shared::obsnorm::Domain altitudeBand{};
    /** @brief Distance outside the band that counts for a full deviation. */
    double airspeedScale{};
    double altitudeScale{};
    /**
     * @brief Distance ahead of its place of the point a patrol aircraft aims at, in metres: along
     *        the racetrack for a leader, along the leader's heading from the wedge place for a wingman.
     */
    double patrolLookahead{};
    /** @brief Difference to the reference speed that counts for a full speed error, as a share of that speed. */
    double patrolSpeedTolerance{};
    /** @brief Angle between the velocity and the reference direction that counts for a full direction error, in radians. */
    double patrolDirectionTolerance{};
    /** @brief Share of a step's convergence given to the qualified advance less the bounded tracking cost. */
    double patrolAdvanceScale{};
    /** @brief Distance to the wedge place that counts for a full position error of a wingman, in metres. */
    double formationScale{};
    /**
     * @brief Metres closed on the enemies that count for 1 of pursuit progress; also the distance
     *        beyond the launch distance at which the launch-position potential's proximity is one half.
     */
    double engagementScale{};
    /** @brief Difference of heights of energy with the nearest enemy that counts for a full advantage, in metres. */
    double energyScale{};
    /** @brief Look-ahead of the separation risk, in seconds, and distance kept, in metres. */
    double separationHorizon{};
    double separationMinimum{};
};

/**
 * @brief Reads config/rewards.json of a project.
 * @throws ConfigError naming the file and the field.
 */
RewardSettings LoadRewardSettings(std::filesystem::path const& project);

/** @brief What a channel reads to value one unit's step. */
struct RewardContext final
{
    GameState const& before;
    GameState const& after;
    Side side;
    std::size_t slot;
    GameSettings const& game;
    RewardSettings const& rewards;
};

/** @brief Raw value of one channel for the context's unit; 0 for a unit that did not act. */
double ChannelValue(Channel channel, RewardContext const& context) noexcept;

/** @brief Raw values of every channel for the context's unit. */
ChannelValues AllChannels(RewardContext const& context) noexcept;

/**
 * @brief Potential of a potential-based channel in one state, for one unit; 0 for the other
 *        channels, for a lost unit and in a terminal state.
 */
double ChannelPotential(Channel channel, GameState const& state, Side side, std::size_t slot,
    GameSettings const& game, RewardSettings const& rewards) noexcept;

/** @brief A step's reward: the weighted sum of the channels, bounded by the settings' clamp. */
double WeightedReward(ChannelValues const& raw, std::array<double, ChannelCount> const& weights,
    RewardSettings const& rewards) noexcept;

} // namespace ppo::examples::cloudbreak
