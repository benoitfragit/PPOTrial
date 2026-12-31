// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/tests/airspace_world_rules_tests.cpp
 * @brief The rules of Airspace remember the entities destroyed before the step, and the view draws the work area
 *        that the agents play in.
 */
#include "airspaceworldrules.hpp"
#include "check.hpp"
#include "components.hpp"
#include "entity.hpp"
#include "restrictedzonelidar.hpp"
#include "tactical_world.hpp"

#include <array>
#include <memory>

namespace {

using ppo::shared::testing::Check;

/** @brief A destruction is remembered at the next step, and lasts. */
void TestDestructionHistory()
{
    using namespace ppo::model;

    entt::registry world;
    world.ctx().emplace<sEnvironmentState>();
    auto const entity = std::make_shared<Entity>(&world, eEntitySide::Friend, eEntityType::Objective);
    WorldEntities entities{ entity };
    ppo::examples::airspace::AirspaceWorldRules rules;
    auto [state] = entity->get<sEntityState>();

    rules.BeforeStep(entities);
    Check(!state.m_prevDestroyed, "unexpected initial destroyed-history flag");
    state.m_destroyed = true;
    rules.Resolve(entities);
    rules.AfterStep();

    // The next step remembers the destruction (no second destruction of the same entity).
    rules.BeforeStep(entities);
    Check(state.m_prevDestroyed, "destroyed-state history was not retained");
    rules.Resolve(entities);
    Check(state.m_destroyed, "a destroyed entity came back during the next step");
}

/** @brief The half extents sent to the view are the distances that the lidar reads from the centre. */
void TestDrawnWorkArea()
{
    using namespace ppo::model;
    namespace tactical = ppo::examples::airspace::tactical;

    entt::registry world;
    auto& area = world.ctx().emplace<sEnvironmentState>();
    area.m_maxNorth = 400.F;
    area.m_maxEast = 600.F;
    std::array<float, tactical::WorldSize> row{};
    tactical::WriteWorld(world, entt::null, row.data());
    float const* const scene = row.data() + tactical::EntityCapacity * tactical::EntityValues;
    Check(scene[0] == 200.F && scene[1] == 300.F, "the drawn work area is not the one of the world");

    sEntityState centre{};
    for (float const drawn : { scene[0], scene[1] })
    {
        std::array<float, kRestrictedZoneLidarBins> ranges{};
        std::array<float, kRestrictedZoneLidarBins> distances{};
        ranges.fill(1.F);
        BuildZoneBoundaryPseudoLidar(centre, area, ranges, distances);
        Check(ppo::shared::testing::Near(distances[kRestrictedZoneLidarBins / 2U], drawn, 1.0e-3),
            "the lidar stops at another boundary than the drawn one");
        centre.m_rotation = 1.5707963267948966F;
    }
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("airspace world", []
        {
            TestDestructionHistory();
            TestDrawnWorkArea();
        });
}
