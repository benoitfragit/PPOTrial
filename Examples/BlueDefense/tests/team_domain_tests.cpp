// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/team_domain_tests.cpp
 * @brief The sizes of the teams, the roles of the blues and the wedge of their formation.
 */
#include "blue_team_roles.hpp"
#include "check.hpp"
#include "team_capacity.hpp"

#include <array>
#include <cstddef>
#include <random>
#include <string>

namespace patrol = ppo::examples::bluedefense::defenders;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

namespace {

/** @brief Tolerance of the checks that do not name another one. */
constexpr float kTolerance = 1.0e-5F;

/** @brief One leader, and a slot of its own for every other blue. */
void TestAssignments()
{
    for (std::size_t blueCount = patrol::TeamCapacity::MinimumBlueMobiles;
         blueCount <= patrol::TeamCapacity::MaximumBlueMobiles; ++blueCount)
    {
        for (std::size_t leader = 0U; leader < blueCount; ++leader)
        {
            std::string const where =
                " (" + std::to_string(blueCount) + " blues, leader " + std::to_string(leader) + ")";
            auto const roles = patrol::BlueTeamRoles::Create(blueCount, leader);
            Check(roles && roles->IsValid() && roles->ActiveBlueCount() == blueCount
                    && roles->LeaderPhysicalIndex() == leader,
                "the roles keep the number of blues and the leader they are given" + where);

            std::array<bool,
                       patrol::TeamCapacity::MaximumBlueMobiles - 1U> slots{};
            std::size_t observedLeaders = 0U;
            for (std::size_t physical = 0U; physical < blueCount; ++physical)
            {
                auto const assignment = roles->Assignment(physical);
                Check(assignment.has_value(), "every blue has a role" + where);
                if (assignment->role == patrol::BlueRole::Leader)
                {
                    ++observedLeaders;
                    Check(assignment->formationSlot == patrol::BlueRoleAssignment::NoFormationSlot,
                        "the leader has no formation slot" + where);
                    continue;
                }

                Check(assignment->formationSlot < blueCount - 1U && !slots[assignment->formationSlot],
                    "each teammate has its own formation slot" + where);
                slots[assignment->formationSlot] = true;
            }
            Check(observedLeaders == 1U && !roles->Assignment(blueCount),
                "there is one leader, and no role beyond the team" + where);
        }
    }
}

/** @brief The slots of the wedge are all different and alternate around the leader. */
void TestFormationOffsets()
{
    constexpr float distance = 6000.F;
    constexpr float angle = 0.25F;
    for (std::size_t blueCount = 2U;
         blueCount <= patrol::TeamCapacity::MaximumBlueMobiles; ++blueCount)
    {
        std::array<patrol::FormationOffset,
                   patrol::TeamCapacity::MaximumBlueMobiles - 1U> offsets{};
        for (std::size_t slot = 0U; slot < blueCount - 1U; ++slot)
        {
            std::string const where =
                " (" + std::to_string(blueCount) + " blues, slot " + std::to_string(slot) + ")";
            offsets[slot] = patrol::EvaluateFormationOffset(
                slot, distance, angle);
            for (std::size_t previous = 0U; previous < slot; ++previous)
            {
                Check(!Near(offsets[slot].longitudinalMeters, offsets[previous].longitudinalMeters, kTolerance)
                        || !Near(offsets[slot].inwardMeters, offsets[previous].inwardMeters, kTolerance),
                    "two teammates never share a place" + where);
            }
        }
    }

    auto const inside = patrol::EvaluateFormationOffset(0U, distance, angle);
    auto const outside = patrol::EvaluateFormationOffset(1U, distance, angle);
    Check(inside.longitudinalMeters < 0.F && inside.inwardMeters > 0.F
            && Near(inside.longitudinalMeters, outside.longitudinalMeters, kTolerance)
            && Near(inside.inwardMeters, -outside.inwardMeters, kTolerance),
        "the first two slots are the two sides of the leader, behind it");
}

/** @brief From 1 to 9 blues and from 0 to 10 reds. */
void TestTeamCounts()
{
    using patrol::ActiveTeamCounts;
    Check(patrol::Valid(ActiveTeamCounts{1U, 0U}) && patrol::Valid(ActiveTeamCounts{9U, 10U}),
        "one blue alone and nine blues against ten reds are valid teams");
    Check(!patrol::Valid(ActiveTeamCounts{0U, 0U}), "a team without a blue is refused");
    Check(!patrol::Valid(ActiveTeamCounts{10U, 0U}), "ten blues are refused");
    Check(!patrol::Valid(ActiveTeamCounts{1U, 11U}), "eleven reds are refused");
}

/** @brief Who leads: any blue of the team, drawn the same way from the same seed. */
void TestLeader()
{
    Check(!patrol::BlueTeamRoles::Create(0U, 0U), "there is no role without a blue");
    Check(!patrol::BlueTeamRoles::Create(10U, 0U), "there is no role for ten blues");
    Check(!patrol::BlueTeamRoles::Create(2U, 2U), "the leader is a blue of the team");

    std::mt19937 first{12345U};
    std::mt19937 repeated{12345U};
    auto const firstRoles = patrol::BlueTeamRoles::Sample(9U, first);
    auto const repeatedRoles = patrol::BlueTeamRoles::Sample(9U, repeated);
    Check(firstRoles && repeatedRoles
            && firstRoles->LeaderPhysicalIndex() == repeatedRoles->LeaderPhysicalIndex(),
        "a seed draws the same leader again");

    auto const singleton = patrol::BlueTeamRoles::Create(1U, 0U);
    Check(singleton && singleton->IsValid() && singleton->Assignment(0U)->role == patrol::BlueRole::Leader,
        "a lone blue leads");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense team domain", [] {
        TestTeamCounts();
        TestLeader();
        TestAssignments();
        TestFormationOffsets();
    });
}
