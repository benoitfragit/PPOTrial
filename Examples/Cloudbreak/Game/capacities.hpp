/**
 * @file Examples/Cloudbreak/Game/capacities.hpp
 * @brief Fixed capacities of a Cloudbreak game: every per-step buffer is sized by them.
 * @details AGENTS.md keeps 1..9 Blues and 0..10 Reds. Blues are the learned team; in
 * self-play the Reds are played by a frozen blue policy and are at most as many as the Blues.
 */
#pragma once

#include <cstddef>

namespace ppo::examples::cloudbreak {

/** @brief Largest learned (blue) team: the agent rows of task.json. */
inline constexpr std::size_t MaximumBlues = 9;
/** @brief Largest scripted red team. */
inline constexpr std::size_t MaximumReds = 10;
/** @brief Slots of a team's storage, whatever its camp. */
inline constexpr std::size_t TeamCapacity = MaximumReds;
/** @brief Aircraft of a patrol: one leader and up to two wingmen. */
inline constexpr std::size_t PatrolSize = 3;
/** @brief Patrols of the largest team: ceil(TeamCapacity / PatrolSize). */
inline constexpr std::size_t MaximumPatrols = (TeamCapacity + PatrolSize - 1) / PatrolSize;
/** @brief Bullets one aircraft can have in flight: a weapon's lifetime holds at most that many shots. */
inline constexpr std::size_t BulletsPerAircraft = 16;
/** @brief Bullets in flight in a game, both camps together. */
inline constexpr std::size_t MaximumBullets = (MaximumBlues + MaximumReds) * BulletsPerAircraft;

} // namespace ppo::examples::cloudbreak
