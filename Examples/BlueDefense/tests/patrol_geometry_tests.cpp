// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/patrol_geometry_tests.cpp
 * @brief Tests et assertions déterministes pour patrol geometry tests.
 * @details Référence de l'unité, de ses types et de ses fonctions C++.
 * Les implémentations sont accessibles via le navigateur de sources Doxygen.
 */
#include "patrol_config.hpp"
#include "patrol_geometry.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>

namespace patrol = ppo::examples::bluedefense::defenders;

namespace {

/**
 * @brief Contrôle les invariants, masques, bornes ou autres conditions spécifiés par cette opération.
 */
nlohmann::json ValidDocument()
{
    return {
        {"patrol", {
            {"racetrack", {
                {"lengthMeters", {{"min", 50000.F}, {"max", 60000.F}}},
                {"widthMeters", {{"min", 16000.F}, {"max", 20000.F}}},
                {"headingDegrees", {{"min", 80.F}, {"max", 100.F}}},
                {"anchorNorthMeters", {{"min", -1500.F}, {"max", 1500.F}}},
                {"anchorEastMeters", {{"min", -2000.F}, {"max", 2000.F}}},
                {"clockwise", false},
                {"boundaryMarginMeters", 2000.F},
                {"maximumSamplingAttempts", 32U}
            }},
            {"formation", {
                {"separationDistanceMeters", {{"min", 6000.F}, {"max", 9000.F}}},
                {"separationAngleDegrees", {{"min", 10.F}, {"max", 25.F}}}
            }}
        }}
    };
}

/**
 * @brief Contrôle les invariants, masques, bornes ou autres conditions spécifiés par cette opération.
 */
bool TestGeneralizedRewardConfiguration()
{
    nlohmann::json document{
        {"training", {{"rolloutSteps", 1024U}, {"maxUpdates", 1U},
                      {"checkpointEvery", 1U}, {"seed", 42U}}},
        {"evaluation", {{"episodes", 8U}, {"maxSteps", 100U},
                        {"seed", 4242U}, {"minimumTrackingFraction", 0.8F}}},
        {"rewards", {{"clamp", 100.F}, {"weights", nlohmann::json::object()}}}};
    for (auto const* name : patrol::kRewardChannelNames)
        document["rewards"]["weights"][name] = 1.F;
    auto const defaults = patrol::ParsePatrolTrainingSettings(document);
    if (defaults.ownLossWeight != 24.F || defaults.lowSpeedRiskWeight != 5.F)
        return false;
    document["rewards"]["generalized"] = {
        {"ownLossWeight", 30.F}, {"lowSpeedRiskWeight", 2.F}};
    auto const custom = patrol::ParsePatrolTrainingSettings(document);
    if (custom.ownLossWeight != 30.F || custom.lowSpeedRiskWeight != 2.F)
        return false;
    for (float const invalid : {-1.F, std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()})
    {
        for (auto const* name : {"ownLossWeight", "lowSpeedRiskWeight"})
        {
            auto bad = document;
            bad["rewards"]["generalized"][name] = invalid;
            bool rejected = false;
            try { (void)patrol::ParsePatrolTrainingSettings(bad); }
            catch (std::invalid_argument const&) { rejected = true; }
            if (!rejected)
                return false;
        }
    }
    return true;
}

/** @brief Checks the actual Blue JSON and fallback, retaining outer thresholds. */
bool TestObjectiveRiskConfiguration()
{
    auto const parameters = patrol::LoadPatrolParameters(patrol::PatrolSettingsIn(
        PPO_SHARED_SETTINGS, std::filesystem::path{PPO_BLUEDEFENSE_PROJECT} / "blue_patrol_training.json"));
    for (auto const settings : {patrol::DefenseSettings{}, parameters.defense})
    {
        if (settings.protectedRadiusMeters != 10000.F
            || settings.activationDistanceMeters != 90000.F
            || settings.deactivationDistanceMeters != 110000.F
            || settings.timeToIntrusionSeconds != 300.F)
            return false;
        patrol::DefenseTrack const objective{0.F, 0.F, 0.F, 0.F, true};
        if (patrol::ObjectiveThreatRisk(settings,
                {10000.F, 0.F, 0.F, 0.F, true}, objective) != 1.F
            || patrol::ObjectiveThreatRisk(settings,
                {10001.F, 0.F, 0.F, 0.F, true}, objective) >= 1.F)
            return false;
    }
    return true;
}

/**
 * @brief Contrôle les invariants, masques, bornes ou autres conditions spécifiés par cette opération.
 */
bool Same(patrol::PatrolGeometry const& first,
          patrol::PatrolGeometry const& second) noexcept
{
    return first.anchorNorth == second.anchorNorth
        && first.anchorEast == second.anchorEast
        && first.heading == second.heading
        && first.length == second.length
        && first.width == second.width
        && first.separationDistance == second.separationDistance
        && first.separationAngle == second.separationAngle
        && first.direction == second.direction;
}

} // namespace

int main()
{
    if (!TestGeneralizedRewardConfiguration())
        return 12;
    if (!TestObjectiveRiskConfiguration())
        return 13;
    patrol::PatrolGeometrySettings const settings =
        patrol::ParsePatrolGeometrySettings(ValidDocument());
    patrol::PatrolSamplingConstraints const constraints{
        22329.375F, 35727.F, 420.F, 0.50F, 1000.F};

    std::mt19937 firstRng{17U};
    std::mt19937 repeatRng{17U};
    auto const first = patrol::SamplePatrolGeometry(
        settings, constraints, firstRng);
    auto const repeated = patrol::SamplePatrolGeometry(
        settings, constraints, repeatRng);
    if (!first || !repeated || !Same(*first, *repeated))
        return 1;

    std::mt19937 differentRng{18U};
    auto const different = patrol::SamplePatrolGeometry(
        settings, constraints, differentRng);
    if (!different || Same(*first, *different))
        return 2;

    auto fixed = settings;
    fixed.lengthMeters = {55000.F, 55000.F};
    fixed.widthMeters = {18000.F, 18000.F};
    fixed.headingRadians = {0.5F * patrol::kPatrolPi,
                            0.5F * patrol::kPatrolPi};
    fixed.anchorNorthMeters = {0.F, 0.F};
    fixed.anchorEastMeters = {0.F, 0.F};
    fixed.separationDistanceMeters = {7500.F, 7500.F};
    fixed.separationAngleRadians = {0.25F, 0.25F};
    std::mt19937 fixedRngA{1U};
    std::mt19937 fixedRngB{999U};
    auto const fixedA = patrol::SamplePatrolGeometry(
        fixed, constraints, fixedRngA);
    auto const fixedB = patrol::SamplePatrolGeometry(
        fixed, constraints, fixedRngB);
    if (!fixedA || !fixedB || !Same(*fixedA, *fixedB))
        return 3;

    if (patrol::GeneralizedFormationFitsBounds(
            *fixedA, fixed, constraints, 9U, 0.F))
    {
        return 8;
    }
    std::mt19937 formationRng{71U};
    auto const boundedFormation =
        patrol::SampleGeneralizedFormationArclength(
            *fixedA, fixed, constraints, 9U, formationRng);
    if (!boundedFormation
        || !patrol::GeneralizedFormationFitsBounds(
            *fixedA, fixed, constraints, 9U, *boundedFormation)
        || patrol::GeneralizedFormationFitsBounds(
            *fixedA, fixed, constraints, 0U, *boundedFormation)
        || patrol::GeneralizedFormationFitsBounds(
            *fixedA, fixed, constraints, 10U, *boundedFormation))
    {
        return 9;
    }

    auto const leader = patrol::EvaluatePatrolCurve(
        *fixedA, *boundedFormation);
    for (std::size_t slot = 0U; slot < 8U; ++slot)
    {
        auto const teammate = patrol::EvaluateFormationPose(
            *fixedA, leader, slot);
        if (std::abs(teammate.north) + fixed.boundaryMarginMeters
                > constraints.halfNorth
            || std::abs(teammate.east) + fixed.boundaryMarginMeters
                > constraints.halfEast)
        {
            return 10;
        }
    }

    // Zero-phase is invalid for this P=9 wedge but another phase fits.
    auto const evaluationA = patrol::FindGeneralizedEvaluationArclength(
        *fixedA, fixed, constraints, 9U, 0.F);
    auto const evaluationB = patrol::FindGeneralizedEvaluationArclength(
        *fixedB, fixed, constraints, 9U, 0.F);
    if (!evaluationA || !evaluationB || *evaluationA != *evaluationB
        || !patrol::GeneralizedFormationFitsBounds(
            *fixedA, fixed, constraints, 9U, *evaluationA)
        || patrol::FindGeneralizedEvaluationArclength(
            *fixedA, fixed, constraints, 9U, -0.1F)
        || patrol::FindGeneralizedEvaluationArclength(
            *fixedA, fixed, constraints, 9U, 1.F))
        return 11;

    float const circuit = patrol::CircuitLength(*first);
    for (std::size_t sample = 0U; sample < 128U; ++sample)
    {
        float const arclength = circuit
            * static_cast<float>(sample) / 128.F;
        auto const pose = patrol::EvaluatePatrolCurve(*first, arclength);
        auto const projection = patrol::ProjectOnPatrolCurve(
            *first, pose.north, pose.east);
        auto const wingman = patrol::EvaluateWedgePose(*first, pose);
        float const separation = std::hypot(
            pose.north - wingman.north, pose.east - wingman.east);
        if (!std::isfinite(pose.heading)
            || projection.distance > 0.05F
            || std::abs(projection.signedCrossTrackError) > 0.05F
            || std::abs(separation - first->separationDistance) > 0.05F)
            return 4;
    }

    auto impossible = settings;
    impossible.widthMeters = {500.F, 500.F};
    impossible.lengthMeters = {100000.F, 100000.F};
    impossible.maximumSamplingAttempts = 2U;
    std::mt19937 impossibleRng{0U};
    if (patrol::SamplePatrolGeometry(
            impossible, constraints, impossibleRng))
        return 5;

    auto reversed = ValidDocument();
    reversed["patrol"]["racetrack"]["lengthMeters"] = {
        {"min", 2.F}, {"max", 1.F}};
    try
    {
        (void)patrol::ParsePatrolGeometrySettings(reversed);
        return 6;
    }
    catch (std::invalid_argument const&)
    {
    }

    auto nonfinite = ValidDocument();
    nonfinite["patrol"]["racetrack"]["widthMeters"]["min"] =
        std::numeric_limits<float>::infinity();
    try
    {
        (void)patrol::ParsePatrolGeometrySettings(nonfinite);
        return 7;
    }
    catch (std::invalid_argument const&)
    {
    }

    // Two physical exclusion spheres must not overlap nominal wedge slots.
    patrol::PatrolGeometry closeWedge{};
    closeWedge.separationDistance = 6000.F;
    closeWedge.separationAngle = 0.17453293F; // 10 degrees: 2084 m apart.
    patrol::PatrolGeometrySettings wideSettings{};
    wideSettings.boundaryMarginMeters = 0.F;
    patrol::PatrolSamplingConstraints wideConstraints{
        200000.F, 200000.F, 300.F, 0.8F, 1000.F};
    if (patrol::GeneralizedFormationFitsBounds(
            closeWedge, wideSettings, wideConstraints, 3U, 0.F))
        return 15;
    closeWedge.separationAngle = 0.35F;
    if (!patrol::GeneralizedFormationFitsBounds(
            closeWedge, wideSettings, wideConstraints, 3U, 0.F))
        return 16;


    // A valid racetrack can have an impossible P=3 wedge at every phase.
    // The combined sampler must reject it, while P=1 and P=2 stay feasible.
    auto impossibleFormation = fixed;
    impossibleFormation.separationDistanceMeters = {6000.F, 6000.F};
    impossibleFormation.separationAngleRadians = {
        0.17453293F, 0.17453293F};
    impossibleFormation.maximumSamplingAttempts = 3U;
    std::mt19937 invalidFormationRng{73U};
    if (patrol::SampleGeneralizedPatrolStart(
            impossibleFormation, constraints, 3U, invalidFormationRng))
        return 17;
    std::mt19937 loneBlueRng{73U};
    auto const loneBlue = patrol::SampleGeneralizedPatrolStart(
        impossibleFormation, constraints, 1U, loneBlueRng);
    if (!loneBlue || !patrol::GeneralizedFormationFitsBounds(
            loneBlue->geometry, impossibleFormation, constraints, 1U,
            loneBlue->arclength))
        return 18;
    std::mt19937 twoBlueRng{73U};
    auto const twoBlue = patrol::SampleGeneralizedPatrolStart(
        impossibleFormation, constraints, 2U, twoBlueRng);
    if (!twoBlue || !patrol::GeneralizedFormationFitsBounds(
            twoBlue->geometry, impossibleFormation, constraints, 2U,
            twoBlue->arclength))
        return 19;

    // Regress run 17: if the first wedge is too narrow, a subsequent
    // geometry must be sampled rather than permanently failing the episode.
    auto recoverableFormation = impossibleFormation;
    recoverableFormation.separationAngleRadians = {0.17453293F, 0.35F};
    recoverableFormation.maximumSamplingAttempts = 32U;
    bool recoveredNarrowWedge = false;
    for (unsigned int seed = 0U; seed < 128U; ++seed)
    {
        std::mt19937 initialRng{seed};
        auto const initiallySampled = patrol::SamplePatrolGeometry(
            recoverableFormation, constraints, initialRng);
        if (!initiallySampled
            || 2.F * initiallySampled->separationDistance
                * std::sin(initiallySampled->separationAngle)
                >= 2.25F * constraints.collisionDistance)
            continue;

        std::mt19937 retryRng{seed};
        std::mt19937 repeatRng{seed};
        auto const recovered = patrol::SampleGeneralizedPatrolStart(
            recoverableFormation, constraints, 3U, retryRng);
        auto const repeated = patrol::SampleGeneralizedPatrolStart(
            recoverableFormation, constraints, 3U, repeatRng);
        if (recovered && repeated
            && Same(recovered->geometry, repeated->geometry)
            && recovered->arclength == repeated->arclength
            && patrol::GeneralizedFormationFitsBounds(
                recovered->geometry, recoverableFormation, constraints,
                3U, recovered->arclength))
        {
            recoveredNarrowWedge = true;
            break;
        }
    }
    if (!recoveredNarrowWedge)
        return 20;

    // Evaluation phase selection and maximum-size blue teams use the same
    // formation-aware geometry transaction with deterministic seeds.
    std::mt19937 evaluationRng{31U};
    std::mt19937 evaluationRepeatRng{31U};
    // The former large fixed wedge fitted selected spawn phases only. Reject
    // it for P=9 rather than promising an impossible complete circuit.
    if (patrol::SampleGeneralizedPatrolStart(fixed, constraints, 9U, evaluationRng))
        return 23;
    patrol::PatrolGeometrySettings feasibleSettings{};
    patrol::PatrolSamplingConstraints const feasibleConstraints{
        22329.375F, 35727.F, 300.F, 0.8F, 1000.F, 2500.F, 750.F};
    evaluationRng.seed(31U);
    auto const evaluationStart = patrol::SampleGeneralizedPatrolStart(
        feasibleSettings, feasibleConstraints, 9U, evaluationRng, 0.F);
    auto const evaluationRepeated = patrol::SampleGeneralizedPatrolStart(
        feasibleSettings, feasibleConstraints, 9U, evaluationRepeatRng, 0.F);
    if (!evaluationStart || !evaluationRepeated
        || !Same(evaluationStart->geometry, evaluationRepeated->geometry)
        || evaluationStart->arclength != evaluationRepeated->arclength
        || !patrol::GeneralizedFormationFitsBounds(
            evaluationStart->geometry, feasibleSettings, feasibleConstraints, 9U,
            evaluationStart->arclength))
        return 21;
    std::mt19937 invalidPhaseRng{31U};
    if (patrol::SampleGeneralizedPatrolStart(
            fixed, constraints, 9U, invalidPhaseRng, 1.F)
        || patrol::SampleGeneralizedPatrolStart(
            fixed, constraints, 0U, invalidPhaseRng))
        return 22;

    return 0;
}
