// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/task_layout_tests.cpp
 * @brief The PPOKit layout generated from BluePatrol/task.json matches the v10 observation,
 *        the centralized critic input, the actions and the 15 reward channels of the code.
 *
 * Until the MAPPO runtime reads its layout from the generated header, both descriptions
 * coexist: this test fails as soon as one of them changes without the other.
 */
#include "blue_patrol_task_layout.hpp"
#include "check.hpp"
#include "generalized_cooperative_reward.hpp"
#include "generalized_observation.hpp"

#include <cstddef>
#include <string>

namespace blue = ppo::examples::bluedefense::defenders;
using Layout = blue::task::TaskLayout;
using Observation = blue::GeneralizedObservationLayout;

// Actor observation v10, group by group.
static_assert(Layout::Observation::Size == Observation::Size);
static_assert(Layout::Observation::Own::Offset == Observation::OwnOffset);
static_assert(Layout::Observation::Lidar::Offset == Observation::LidarOffset);
static_assert(Layout::Observation::Role::Offset == Observation::RoleOffset);
static_assert(Layout::Observation::RedTracks::Offset == Observation::RedOffset);
static_assert(Layout::Observation::RedTracks::Capacity == Observation::RedTracks);
static_assert(Layout::Observation::RedTracks::Features == Observation::RedFeatures);
static_assert(Layout::Observation::BlueTracks::Offset == Observation::BlueOffset);
static_assert(Layout::Observation::BlueTracks::Capacity == Observation::BlueTracks);
static_assert(Layout::Observation::BlueTracks::Features == Observation::FriendlyFeatures);
static_assert(Layout::Observation::Objective::Offset == Observation::ObjectiveOffset);
static_assert(Layout::Observation::Objective::Capacity == Observation::ObjectiveTracks);
static_assert(Layout::Observation::Patrol::Offset == Observation::PatrolOffset);
static_assert(Layout::Observation::Global::Offset == Observation::GlobalOffset);
static_assert(Layout::Observation::TeamCounts::Offset == Observation::TeamCountsOffset);
// Every track carries its availability mask in its final feature.
static_assert(Layout::Observation::RedTracks::MaskFeature == Observation::RedFeatures - 1);
static_assert(Layout::Observation::BlueTracks::MaskFeature == Observation::FriendlyFeatures - 1);

// Team capacity and actions.
static_assert(Layout::MinimumAgents == 1 && Layout::MaximumAgents == blue::TeamCapacity::MaximumBlueMobiles);
static_assert(Layout::Action::Size == Observation::ActionSize);

// Reward channels, in GeneralizedRewardChannel order.
static_assert(Layout::Reward::Count == blue::kGeneralizedRewardChannelCount);
static_assert(static_cast<std::size_t>(Layout::Reward::Channel::OwnLoss)
    == static_cast<std::size_t>(blue::GeneralizedRewardChannel::OwnLoss));

int main()
{
    return ppo::shared::testing::Run("BluePatrol task layout", [] {
        for (std::size_t channel = 0; channel < Layout::Reward::Count; ++channel)
        {
            std::string const task = Layout::Reward::Labels[channel];
            std::string const code = blue::kGeneralizedRewardChannelNames[channel];
            ppo::shared::testing::Check(task == code, "the reward channel " + std::to_string(channel) + " is '" + task
                + "' in task.json and '" + code + "' in the code");
        }
    });
}
