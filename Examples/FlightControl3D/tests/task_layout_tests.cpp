// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/FlightControl3D/tests/task_layout_tests.cpp
 * @brief The PPOKit layout generated from task.json matches the hand-written FlightControl3D contract.
 *
 * task.json describes the observation, action and reward shapes for PPOKit; the environment
 * code has its own constants. Both descriptions coexist: this test fails as soon as one of
 * them changes without the other.
 *
 * Why it matters: a mismatch would feed the network shifted values without any error.
 */
#include "check.hpp"
#include "flight_airspeed_range.hpp"
#include "flight_observation.hpp"
#include "flight_policy.hpp"
#include "flight_task_layout.hpp"

#include <string>

using namespace ppo::examples::flight;
using ppo::shared::testing::Check;
using Layout = fleet_task::TaskLayout;

static_assert(Layout::Observation::Size == ObservationSize + AirspeedRangeSize, "observation size");
static_assert(static_cast<std::size_t>(Layout::Observation::Slot::Rollout) == RolloutObservation, "rollout slot");
static_assert(Layout::Action::Size == PolicyOutputs, "one actor output per action component");
static_assert(Layout::Action::Controls::Size == ContinuousActions && Layout::Action::Controls::Gaussian,
    "Gaussian controls");
static_assert(Layout::Action::Gear::Offset == GearOutput && !Layout::Action::Gear::Gaussian, "Bernoulli gear logit");
static_assert(static_cast<std::size_t>(Layout::Action::Component::Brake) == BrakeAction, "brake action");
static_assert(static_cast<std::size_t>(Layout::Action::Component::Throttle) == ThrottleAction, "throttle action");
static_assert(Layout::Reward::Count == RewardCount, "reward channel count");
static_assert(Layout::MaximumAgents == 1, "single aircraft");

namespace {

/** @brief A name of task.json is the one of the code. */
void CheckSameName(std::string const& generated, std::string const& handWritten, std::string const& where)
{
    Check(generated == handWritten, where + ": '" + generated + "' in task.json, '" + handWritten + "' in the code");
}

/** @brief Compares the first `count` names of two tables, reporting the first difference. */
template<typename Generated, typename HandWritten>
void CheckSameNames(Generated const& generated, HandWritten const& handWritten, std::size_t count,
    std::string const& table)
{
    for (std::size_t index = 0; index < count; ++index)
    {
        CheckSameName(generated[index], handWritten[index], table + " " + std::to_string(index));
    }
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("FlightControl3D task.json layout", [] {
        CheckSameNames(Layout::Observation::SlotNames, ObservationNames, ObservationSize, "observation slot");
        for (std::size_t index = 0; index < AirspeedRangeSize; ++index)
        {
            CheckSameName(Layout::Observation::SlotNames[ObservationSize + index], AirspeedRangeNames[index], "airspeed range");
        }
        CheckSameNames(Layout::Action::ComponentNames, ActionNames, ContinuousActions, "continuous action");
        CheckSameName(Layout::Action::ComponentNames[GearOutput], "gear", "gear action");
        CheckSameNames(Layout::Reward::Names, RewardNames, RewardCount, "reward channel");
    });
}
