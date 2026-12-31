// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/tests/mission_track_selection_tests.cpp
 * @brief The tracks of RLMission's observation: their fixed layout, and no restricted zone among them.
 */
#include "check.hpp"
#include "missionlayout.hpp"
#include "missiontrackfilter.hpp"

#include <vector>

namespace {

using ppo::model::eEntitySide;
using ppo::model::eEntityType;
using ppo::model::sEntityState;
using Layout = rl::MissionObservationLayout;

static_assert(Layout::kMaxTracks == 10U, "RLMission must keep exactly ten ranked tracks");
static_assert(Layout::kTrackFeatureCount == 9U, "The persisted RLMission track layout must not change");
static_assert(Layout::kPseudoLidarBinCount == 61U, "The persisted RLMission pseudo-LiDAR must not change");
static_assert(Layout::kStateDimension == 152U, "RLMission checkpoints require 152 observation values");

/** @brief The state of a living friend. */
sEntityState Friend(unsigned int id, eEntityType type) noexcept
{
    sEntityState state{};
    state.m_entityId = static_cast<entt::entity>(id);
    state.m_side = eEntitySide::Friend;
    state.m_type = type;
    return state;
}

/** @brief Mobiles and objectives are tracks, restricted zones are not: they would take the place of the others. */
void TestRestrictedZonesAreNoTracks()
{
    sEntityState own{};
    own.m_entityId = static_cast<entt::entity>(100U);
    own.m_side = eEntitySide::Hostile;
    own.m_type = eEntityType::Mobile;

    std::vector<sEntityState> candidates;
    for (unsigned int id = 1U; id <= 3U; ++id)
        candidates.push_back(Friend(id, eEntityType::RestrictedZone));
    std::vector<entt::entity> expected;
    for (unsigned int id = 10U; id <= 18U; ++id)
        candidates.push_back(Friend(id, eEntityType::Mobile));
    candidates.push_back(Friend(19U, eEntityType::Objective));
    for (unsigned int id = 10U; id <= 19U; ++id)
        expected.push_back(static_cast<entt::entity>(id));

    std::vector<entt::entity> tracks;
    for (sEntityState const& candidate : candidates)
        if (rl::detail::IsMissionTrackCandidate(own, candidate, own.m_entityId))
            tracks.push_back(candidate.m_entityId);
    ppo::shared::testing::Check(tracks == expected, "the tracks are not the nine mobiles and the objective");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("mission track selection", &TestRestrictedZonesAreNoTracks);
}
