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
#include "flight_observation.hpp"
#include "flight_policy.hpp"
#include "flight_task_layout.hpp"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace ppo::examples::flight;
using Layout = task::TaskLayout;

static_assert(Layout::Observation::Size == ObservationSize, "observation size");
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

/** @brief Compares the first `count` names of two tables, reporting the first difference. */
template<typename Generated, typename HandWritten>
void CheckSameNames(Generated const& generated, HandWritten const& handWritten, std::size_t count, char const* table)
{
    for (std::size_t index = 0; index < count; ++index)
    {
        if (std::strcmp(generated[index], handWritten[index]) != 0)
        {
            throw std::runtime_error(std::string(table) + " differs at index " + std::to_string(index) + ": '"
                + generated[index] + "' in task.json, '" + handWritten[index] + "' in the code");
        }
    }
}

} // namespace

int main()
{
    try
    {
        CheckSameNames(Layout::Observation::SlotNames, ObservationNames, ObservationSize, "observation slot names");
        CheckSameNames(Layout::Action::ComponentNames, ActionNames, ContinuousActions, "continuous action names");
        if (std::strcmp(Layout::Action::ComponentNames[GearOutput], "gear") != 0)
        {
            throw std::runtime_error("the gear component is not named 'gear' in task.json");
        }
        CheckSameNames(Layout::Reward::Names, RewardNames, RewardCount, "reward channel names");
        std::cout << "FlightControl3D task.json matches the code contract\n";
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
