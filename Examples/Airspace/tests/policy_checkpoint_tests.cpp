// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/tests/policy_checkpoint_tests.cpp
 * @brief The production policy of the red aircraft loads from the repository.
 * @details Read-only: the published model runs through the helper of the production agents
 * (MakeMissionPolicy). Nothing is trained or saved: the training networks of the project are
 * covered by PPOKitPublishedModels_*.
 */
#include "check.hpp"
#include "missionlayout.hpp"
#include "targetselector.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

namespace {

using ppo::shared::testing::Check;
using Layout = rl::MissionObservationLayout;

/** @brief Distinct values; the tracks get a binary presence, with present and absent slots. */
ppo::core::Observation MakeObservation()
{
    ppo::core::Observation observation(Layout::kStateDimension);
    for (std::size_t i = 0; i < observation.size(); ++i)
        observation[i] = 0.1F + static_cast<float>(i) * 0.001F;
    constexpr auto stride = Layout::kTrackFeatureCount;
    for (std::size_t track = 0; track < Layout::kMaxTracks; ++track)
        observation[track * stride + stride - 1] = track % 3 == 0 ? 1.F : 0.F;
    return observation;
}

/** @brief The hostile aircraft of RLMission and BluePatrol play this model: finite actions, twice the same. */
void TestMissionPolicy()
{
    std::unique_ptr<ppo::core::IPolicy> const policy = rl::MakeMissionPolicy();
    Check(policy != nullptr, "RLMission has no best model (policy.ppokit)");
    ppo::core::Observation const observation = MakeObservation();
    ppo::core::Action const action = policy->ChooseAction(observation);
    Check(action.size() == Layout::kActionCount, "the policy has another number of actions");
    Check(policy->ChooseAction(observation) == action, "the policy is not deterministic");
    Check(std::all_of(action.begin(), action.end(), [](float value) { return std::isfinite(value); }),
        "the policy gives an action that is not finite");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("mission policy", &TestMissionPolicy);
}
