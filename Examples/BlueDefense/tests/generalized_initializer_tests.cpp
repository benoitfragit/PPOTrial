// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/generalized_initializer_tests.cpp
 * @brief The start of an episode: the blues on their patrol, and an episode that cannot be placed.
 */
#include "check.hpp"
#include "initializer.hpp"

#include "components.hpp"
#include "entity.hpp"
#include "sharedworldcomponents.hpp"

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace bluedefense = ppo::examples::bluedefense;
namespace defenders = bluedefense::defenders;
using namespace ppo::model;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

/** @brief The world of the shared Environment.json with `blues` blues and no red. */
class BlueWorld final
{
public:
    static constexpr float HalfNorth = 22329.375F;
    static constexpr float HalfEast = 35727.F;

    explicit BlueWorld(std::size_t const blues)
    {
        auto& environment = registry.ctx().emplace<sEnvironmentState>();
        environment.m_maxNorth = 2.F * HalfNorth;
        environment.m_maxEast = 2.F * HalfEast;
        auto& context = registry.ctx().emplace<bluedefense::InitializerContext>();
        context.count = blues;
        context.spawnSettings.blueTeam.activeCount = blues;
        context.spawnSettings.redTeam.activeCount = 0U;
        for (std::size_t index = 0U; index < blues; ++index)
        {
            auto blue = std::make_shared<Entity>(&registry, eEntitySide::Friend, eEntityType::Mobile);
            blue->add<sEntityMetadata>(sEntityMetadata{"blue_" + std::to_string(index + 1U), "defender_car"});
            blue->add<sPseudoLidarState>();
            entities.push_back(std::move(blue));
        }
    }

    bluedefense::InitializerContext& Context() { return registry.ctx().get<bluedefense::InitializerContext>(); }

    sEntityState const& State(std::size_t const blue)
    {
        auto const [state] = entities[blue]->get<sEntityState>();
        return state;
    }

    /** @brief Checks that the last initialization placed the whole team. */
    void CheckStarted(std::string const& where)
    {
        auto const& context = Context();
        Check(context.initializationError.empty(),
            "the episode starts" + where + ": " + context.initializationError);
        Check(context.patrolGeometryReady && context.next == 0U, "every entity is initialized" + where);
    }

    entt::registry registry;
    std::vector<std::shared_ptr<Entity>> entities;
};

/** @brief Every blue starts inside the world, on the pose and at the speed of its role. */
void TestBlueTeamFitsWorld(std::size_t const blues)
{
    std::string const where = " (" + std::to_string(blues) + " blues)";
    BlueWorld world(blues);
    auto& context = world.Context();
    context.rng.seed(73U);

    // Insert one nearby friendly after blue_1 has been initialized but
    // before the final initializer refreshes every blue's first LiDAR.
    for (std::size_t index = 0U; index < blues; ++index)
    {
        bluedefense::InitializeEntity(*world.entities[index]);
        if (index == 0U)
        {
            sEntityState const& state = world.State(0U);
            float const north = state.m_x + 2500.F * std::cos(state.m_rotation);
            float const east = state.m_y + 2500.F * std::sin(state.m_rotation);
            auto& nearby = world.registry.emplace<sEntityState>(world.registry.create());
            nearby.m_type = eEntityType::Mobile;
            nearby.m_side = eEntitySide::Friend;
            nearby.m_x = north;
            nearby.m_y = east;
        }
    }
    world.CheckStarted(where);
    Check(context.blueTeamRoles && context.blueTeamRoles->IsValid(), "the roles are valid" + where);

    // For P=1 the last initializer refresh occurs before the test-only
    // nearby entity is inserted. Only assert this late-inserted contact when
    // a subsequent blue initializer triggers the final team-wide refresh.
    if (blues > 1U)
    {
        auto const [sensor] = world.entities[0]->get<sPseudoLidarState>();
        Check(Near(sensor.m_nearestCollisionDistances[30U], 500.F, 1.F)
                && Near(sensor.m_nearestCollisionRanges[30U], 0.2F, 0.001F),
            "the first LiDAR already sees a friend 2500 m ahead" + where);
    }

    float const margin = context.patrolGeometrySettings.boundaryMarginMeters;
    defenders::PatrolCurvePose const leader =
        defenders::EvaluatePatrolCurve(context.patrolGeometry, context.arclength);
    for (std::size_t index = 0U; index < blues; ++index)
    {
        std::string const blue = "blue_" + std::to_string(index + 1U);
        sEntityState const& state = world.State(index);
        Check(std::isfinite(state.m_x) && std::isfinite(state.m_y)
                && std::abs(state.m_x) + margin <= BlueWorld::HalfNorth
                && std::abs(state.m_y) + margin <= BlueWorld::HalfEast,
            blue + " starts inside the world" + where);

        auto const assignment = context.blueTeamRoles->Assignment(index);
        Check(assignment.has_value(), blue + " has a role" + where);
        defenders::PatrolCurvePose expected = leader;
        float expectedSpeed = context.patrolCruiseSpeed;
        if (assignment->role == defenders::BlueRole::Teammate)
        {
            auto const target = defenders::EvaluateFormationReference(
                context.patrolGeometry, leader, assignment->formationSlot,
                context.patrolCruiseSpeed);
            expected = target.pose;
            expectedSpeed = target.speed;
        }
        Check(std::hypot(state.m_x - expected.north, state.m_y - expected.east) <= 0.05F,
            blue + " starts at the place of its role" + where);
        Check(Near(state.m_speed, expectedSpeed, 0.01F), blue + " starts at the speed of its role" + where);
        Check(std::abs(std::remainder(state.m_rotation - expected.heading, defenders::kPatrolTwoPi)) <= 0.001F,
            blue + " starts with the heading of its role" + where);
    }
}

/**
 * @brief Ensures the first holdout case is reinitialized from its own seed,
 *        independently of the earlier scenario bootstrap.
 */
void TestInitialHoldoutResetIsDeterministic()
{
    struct Pose
    {
        float north{};
        float east{};
        float heading{};
        float arclength{};
    };
    Pose reference{};
    for (bool const bootstrapped : {true, false})
    {
        BlueWorld world(1U);
        auto& context = world.Context();
        // The first pass reproduces the loader's pre-agent bootstrap.
        if (bootstrapped)
        {
            context.rng.seed(42U);
            bluedefense::InitializeEntity(*world.entities[0]);
        }

        context.evaluationOverride = true;
        context.evaluationSide = -1;
        context.evaluationPhaseFraction = 0.25F;
        context.rng.seed(2004242U);
        context.next = 0U;
        bluedefense::InitializeEntity(*world.entities[0]);
        world.CheckStarted(" (evaluation case)");
        Check(context.side == -1, "the evaluation case chooses the side");

        sEntityState const& state = world.State(0U);
        Pose const actual{state.m_x, state.m_y, state.m_rotation, context.arclength};
        if (bootstrapped)
            reference = actual;
        Check(Near(actual.north, reference.north, 0.01F) && Near(actual.east, reference.east, 0.01F)
                && Near(actual.heading, reference.heading, 0.001F)
                && Near(actual.arclength, reference.arclength, 0.01F),
            "an evaluation case starts the same way after a training episode");
    }
}

/** @brief An episode that cannot be placed says why, and does not poison the next one. */
void TestInitializationErrorIsReported()
{
    BlueWorld world(3U);
    auto& context = world.Context();
    context.rng.seed(73U);
    auto const initialize = [&world] {
        for (auto const& blue : world.entities)
            bluedefense::InitializeEntity(*blue);
    };
    auto const checkError = [&context](std::string const& fragment) {
        Check(context.initializationError.find(fragment) != std::string::npos,
            "the error names \"" + fragment + "\", not: " + context.initializationError);
    };

    defenders::PatrolGeometrySettings const feasible = context.patrolGeometrySettings;
    context.patrolGeometrySettings.widthMeters = {500.F, 500.F};
    initialize();
    checkError("config/patrol.json: patrol.racetrack");
    Check(!context.patrolGeometryReady, "no circuit is ready after an error");

    context.patrolGeometrySettings = feasible;
    context.initializationError.clear();
    context.spawnSettings.redTeam.activeCount = 10U;
    context.spawnSettings.red.minimumSeparation = 1000000.F;
    initialize();
    checkError("config/scenario.json: blueDefense: redTeam: unable to place red_2");

    context.spawnSettings.redTeam.activeCount = 0U;
    context.initializationError.clear();
    context.next = 0U;
    initialize();
    world.CheckStarted(" (after two errors)");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense initializer", [] {
        for (std::size_t const blues : {1U, 2U, 3U, 4U, 9U})
            TestBlueTeamFitsWorld(blues);
        TestInitialHoldoutResetIsDeterministic();
        TestInitializationErrorIsReported();
    });
}
