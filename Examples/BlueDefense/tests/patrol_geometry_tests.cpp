// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/patrol_geometry_tests.cpp
 * @brief The settings of config/patrol.json and the patrol circuits drawn from them.
 */
#include "check.hpp"
#include "end_to_end.hpp"
#include "patrol_config.hpp"
#include "patrol_geometry.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <string>

namespace patrol = ppo::examples::bluedefense::defenders;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::RejectsNaming;

namespace {

/** @brief The config/patrol.json of the BluePatrol project. */
std::filesystem::path PatrolFile()
{
    return std::filesystem::path{PPO_BLUEDEFENSE_PROJECT} / "config" / "patrol.json";
}

/** @brief The settings of the project, with a longer circuit and a wider wedge. */
nlohmann::json ValidDocument()
{
    nlohmann::json document = nlohmann::json::parse(std::ifstream{PatrolFile()});
    document["patrol"]["racetrack"] = {
        {"lengthMeters", {{"min", 50000.F}, {"max", 60000.F}}},
        {"widthMeters", {{"min", 16000.F}, {"max", 20000.F}}},
        {"headingDegrees", {{"min", 80.F}, {"max", 100.F}}},
        {"anchorNorthMeters", {{"min", -1500.F}, {"max", 1500.F}}},
        {"anchorEastMeters", {{"min", -2000.F}, {"max", 2000.F}}},
        {"clockwise", false},
        {"boundaryMarginMeters", 2000.F},
        {"maximumSamplingAttempts", 32U}};
    document["patrol"]["formation"] = {
        {"separationDistanceMeters", {{"min", 6000.F}, {"max", 9000.F}}},
        {"separationAngleDegrees", {{"min", 10.F}, {"max", 25.F}}}};
    return document;
}

/** @brief Reads the settings of a document as those of a project: from their file. */
patrol::PatrolSettings Read(nlohmann::json const& document)
{
    ppo::shared::testing::ScratchFolder const folder("blue_patrol_settings");
    std::filesystem::path const file = folder.Path() / "patrol.json";
    std::ofstream(file) << document;
    return patrol::ParsePatrolSettings(ppo::serialization::SettingsObject::Open(file));
}

/** @brief Checks that the settings with `value` at `pointer` are refused by an error that contains `error`. */
void Refuses(char const* const pointer, nlohmann::json const& value, std::string const& error)
{
    nlohmann::json document = ValidDocument();
    document[nlohmann::json::json_pointer(pointer)] = value;
    RejectsNaming([&document] { (void)Read(document); }, error,
        std::string{pointer} + " = " + value.dump() + " is refused by its name");
}

/** @brief Every key is mandatory and known; a refusal names the key, its value and its limit. */
void TestInvalidSettings()
{
    nlohmann::json const valid = ValidDocument();
    for (char const* const object : {"", "/patrol", "/patrol/racetrack", "/patrol/racetrack/lengthMeters",
             "/patrol/formation", "/patrol/formation/separationAngleDegrees", "/patrol/defense", "/training",
             "/evaluation", "/rewards", "/rewards/generalized", "/rewards/shaping", "/rewards/weights",
             "/rewards/noThreatPatrol"})
    {
        nlohmann::json::json_pointer const place{object};
        for (auto const& item : valid.at(place).items())
        {
            nlohmann::json document = valid;
            document.at(place).erase(item.key());
            RejectsNaming([&document] { (void)Read(document); }, item.key() + ": missing key",
                std::string{object} + " without " + item.key() + " is refused by its name");
        }
        nlohmann::json document = valid;
        document.at(place)["misspelt"] = 1;
        RejectsNaming([&document] { (void)Read(document); }, "misspelt: unknown key",
            std::string{object} + " with an unknown key is refused by its name");
    }

    Refuses("/formatVersion", 3U, "formatVersion: 3 is not supported");
    Refuses("/training/epochs", 4, "training.epochs: unknown key");
    Refuses("/training/seed", -1, "training.seed: -1 is not from 0 to 4294967295");
    Refuses("/evaluation/maxSteps", 0U, "evaluation.maxSteps: 0 is not from 1 to 1000000");
    Refuses("/patrol/racetrack/lengthMeters", {{"min", 2.F}, {"max", 1.F}},
        "patrol.racetrack.lengthMeters: {\"max\":1.0,\"min\":2.0} has its min above its max");
    Refuses("/patrol/racetrack/widthMeters/min", std::numeric_limits<float>::infinity(),
        "patrol.racetrack.widthMeters.min: null is not a finite number");
    Refuses("/patrol/racetrack/maximumSamplingAttempts", 0U,
        "patrol.racetrack.maximumSamplingAttempts: 0 is not from 1 to ");
    Refuses("/patrol/racetrack/clockwise", "no", "patrol.racetrack.clockwise: \"no\" is neither true nor false");
    Refuses("/patrol/formation/separationAngleDegrees/max", 90.F,
        "patrol.formation.separationAngleDegrees: {\"max\":90.0,\"min\":10.0} is out of range");
    Refuses("/patrol/defense/deactivationRisk", 0.5F, "patrol.defense.deactivationRisk: 0.5 is out of range");
    Refuses("/rewards/clamp", 0.F, "rewards.clamp: 0.0 is not above 0");
    Refuses("/rewards/weights/Interception", -1.F, "rewards.weights.Interception: -1.0 is below 0");
    Refuses("/rewards/shaping/controlEffortWeight", -1.F, "rewards.shaping.controlEffortWeight: -1.0 is below 0");
    Refuses("/rewards/noThreatPatrol/minimumQualifiedFraction", 0.5F,
        "rewards.noThreatPatrol.minimumQualifiedFraction: 0.5 is out of range");
    for (char const* const weight : {"ownLossWeight", "lowSpeedRiskWeight"})
    {
        std::string const pointer = std::string{"/rewards/generalized/"} + weight;
        Refuses(pointer.c_str(), -1.F, std::string{weight} + ": -1.0 is below 0");
        for (float const invalid : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
            Refuses(pointer.c_str(), invalid, std::string{weight} + ": null is not a finite number");
    }
}

/** @brief The settings that are read, and the error of a file that cannot be. */
void TestProjectSettings()
{
    nlohmann::json document = ValidDocument();
    document["rewards"]["generalized"] = {{"ownLossWeight", 30.F}, {"lowSpeedRiskWeight", 2.F}};
    patrol::PatrolTrainingSettings const custom = Read(document).training;
    Check(custom.ownLossWeight == 30.F && custom.lowSpeedRiskWeight == 2.F, "the generalized weights are read");

    patrol::PatrolSettings const settings =
        patrol::LoadPatrolSettings(patrol::PatrolSettingsIn(PPO_SHARED_SETTINGS, PatrolFile()));
    Check(settings.training.ownLossWeight == 24.F && settings.training.lowSpeedRiskWeight == 5.F,
        "the project keeps its generalized weights");
    Check(patrol::Valid(settings.parameters) && patrol::Valid(settings.geometry) && patrol::Valid(settings.training),
        "the settings of the project can be applied");
    RejectsNaming([] {
        (void)patrol::LoadPatrolSettings(patrol::PatrolSettingsIn(PPO_SHARED_SETTINGS, "/no/such/patrol.json"));
    }, "/no/such/patrol.json: cannot open the file", "a missing settings file is named");

    // The defaults and the project share the outer thresholds of the defense.
    for (auto const& defense : {patrol::DefenseSettings{}, settings.parameters.defense})
    {
        Check(defense.protectedRadiusMeters == 10000.F && defense.activationDistanceMeters == 90000.F
                && defense.deactivationDistanceMeters == 110000.F && defense.timeToIntrusionSeconds == 300.F,
            "the distances of the defense are the documented ones");
        patrol::DefenseTrack const objective{0.F, 0.F, 0.F, 0.F, true};
        Check(patrol::ObjectiveThreatRisk(defense, {10000.F, 0.F, 0.F, 0.F, true}, objective) == 1.F,
            "a red at the protected radius is the highest risk");
        Check(patrol::ObjectiveThreatRisk(defense, {10001.F, 0.F, 0.F, 0.F, true}, objective) < 1.F,
            "a red beyond the protected radius is a lower risk");
    }
}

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

/** @brief The circuit and the wedge drawn from `settings` with a generator seeded by `seed`. */
std::optional<patrol::PatrolGeometry> Draw(patrol::PatrolGeometrySettings const& settings,
    patrol::PatrolSamplingConstraints const& constraints, unsigned const seed)
{
    std::mt19937 rng{seed};
    return patrol::SamplePatrolGeometry(settings, constraints, rng);
}

/** @brief The start of an episode of `blues` blues drawn from `settings` with a generator seeded by `seed`. */
std::optional<patrol::GeneralizedPatrolStart> DrawStart(patrol::PatrolGeometrySettings const& settings,
    patrol::PatrolSamplingConstraints const& constraints, std::size_t const blues, unsigned const seed,
    std::optional<float> const phase = std::nullopt)
{
    std::mt19937 rng{seed};
    return patrol::SampleGeneralizedPatrolStart(settings, constraints, blues, rng, phase);
}

patrol::PatrolSamplingConstraints const kConstraints{22329.375F, 35727.F, 420.F, 0.50F, 1000.F};

/** @brief Settings with only one geometry: the large wedge of this file. */
patrol::PatrolGeometrySettings FixedSettings(patrol::PatrolGeometrySettings settings)
{
    settings.lengthMeters = {55000.F, 55000.F};
    settings.widthMeters = {18000.F, 18000.F};
    settings.headingRadians = {0.5F * patrol::kPatrolPi, 0.5F * patrol::kPatrolPi};
    settings.anchorNorthMeters = {0.F, 0.F};
    settings.anchorEastMeters = {0.F, 0.F};
    settings.separationDistanceMeters = {7500.F, 7500.F};
    settings.separationAngleRadians = {0.25F, 0.25F};
    return settings;
}

/** @brief A seed gives one geometry; its curve, projection and wedge agree. */
void TestSampledGeometry(patrol::PatrolGeometrySettings const& settings)
{
    auto const first = Draw(settings, kConstraints, 17U);
    auto const repeated = Draw(settings, kConstraints, 17U);
    Check(first && repeated && Same(*first, *repeated), "a seed draws the same geometry again");
    auto const different = Draw(settings, kConstraints, 18U);
    Check(different && !Same(*first, *different), "another seed draws another geometry");

    float const circuit = patrol::CircuitLength(*first);
    for (std::size_t sample = 0U; sample < 128U; ++sample)
    {
        std::string const where = " at sample " + std::to_string(sample);
        float const arclength = circuit * static_cast<float>(sample) / 128.F;
        auto const pose = patrol::EvaluatePatrolCurve(*first, arclength);
        auto const projection = patrol::ProjectOnPatrolCurve(*first, pose.north, pose.east);
        auto const wingman = patrol::EvaluateWedgePose(*first, pose);
        float const separation = std::hypot(pose.north - wingman.north, pose.east - wingman.east);
        Check(std::isfinite(pose.heading), "the heading of the curve is finite" + where);
        Check(projection.distance <= 0.05F && std::abs(projection.signedCrossTrackError) <= 0.05F,
            "a point of the curve projects on itself" + where);
        Check(Near(separation, first->separationDistance, 0.05F), "the wedge keeps its distance" + where);
    }

    auto impossible = settings;
    impossible.widthMeters = {500.F, 500.F};
    impossible.lengthMeters = {100000.F, 100000.F};
    impossible.maximumSamplingAttempts = 2U;
    Check(!Draw(impossible, kConstraints, 0U), "a circuit that cannot fit the world is not drawn");
}

/** @brief Nine blues need the phases of the circuit where their wedge fits the world. */
void TestFormationBounds(patrol::PatrolGeometrySettings const& fixed)
{
    auto const fixedA = Draw(fixed, kConstraints, 1U);
    auto const fixedB = Draw(fixed, kConstraints, 999U);
    Check(fixedA && fixedB && Same(*fixedA, *fixedB), "ranges of one value draw one geometry");

    auto const fits = [&](std::size_t const blues, float const arclength) {
        return patrol::GeneralizedFormationFitsBounds(*fixedA, fixed, kConstraints, blues, arclength);
    };
    Check(!fits(9U, 0.F), "nine blues do not fit the start of the circuit");
    std::mt19937 formationRng{71U};
    auto const bounded = patrol::SampleGeneralizedFormationArclength(*fixedA, fixed, kConstraints, 9U, formationRng);
    Check(bounded && fits(9U, *bounded), "nine blues fit the drawn phase");
    Check(!fits(0U, *bounded) && !fits(10U, *bounded), "a team has from 1 to 9 blues");

    auto const leader = patrol::EvaluatePatrolCurve(*fixedA, *bounded);
    for (std::size_t slot = 0U; slot < 8U; ++slot)
    {
        auto const teammate = patrol::EvaluateFormationPose(*fixedA, leader, slot);
        Check(std::abs(teammate.north) + fixed.boundaryMarginMeters <= kConstraints.halfNorth
                && std::abs(teammate.east) + fixed.boundaryMarginMeters <= kConstraints.halfEast,
            "teammate " + std::to_string(slot) + " starts inside the world");
    }

    // Zero-phase is invalid for this P=9 wedge but another phase fits.
    auto const evaluation = [&](patrol::PatrolGeometry const& geometry, float const phase) {
        return patrol::FindGeneralizedEvaluationArclength(geometry, fixed, kConstraints, 9U, phase);
    };
    auto const evaluationA = evaluation(*fixedA, 0.F);
    auto const evaluationB = evaluation(*fixedB, 0.F);
    Check(evaluationA && evaluationB && *evaluationA == *evaluationB && fits(9U, *evaluationA),
        "an evaluation finds the same feasible phase again");
    Check(!evaluation(*fixedA, -0.1F) && !evaluation(*fixedA, 1.F), "a phase is in [0, 1[");

    // Two physical exclusion spheres must not overlap nominal wedge slots.
    patrol::PatrolGeometry closeWedge{};
    closeWedge.separationDistance = 6000.F;
    closeWedge.separationAngle = 0.17453293F; // 10 degrees: 2084 m apart.
    patrol::PatrolGeometrySettings wideSettings{};
    wideSettings.boundaryMarginMeters = 0.F;
    patrol::PatrolSamplingConstraints const wideConstraints{200000.F, 200000.F, 300.F, 0.8F, 1000.F};
    Check(!patrol::GeneralizedFormationFitsBounds(closeWedge, wideSettings, wideConstraints, 3U, 0.F),
        "a wedge whose teammates are too close is refused");
    closeWedge.separationAngle = 0.35F;
    Check(patrol::GeneralizedFormationFitsBounds(closeWedge, wideSettings, wideConstraints, 3U, 0.F),
        "a wider wedge is accepted");
}

/** @brief The start of an episode: the geometry and the phase where the whole team fits. */
void TestEpisodeStart(patrol::PatrolGeometrySettings const& fixed)
{
    // A valid racetrack can have an impossible P=3 wedge at every phase.
    // The combined sampler must reject it, while P=1 and P=2 stay feasible.
    auto impossibleFormation = fixed;
    impossibleFormation.separationDistanceMeters = {6000.F, 6000.F};
    impossibleFormation.separationAngleRadians = {0.17453293F, 0.17453293F};
    impossibleFormation.maximumSamplingAttempts = 3U;
    Check(!DrawStart(impossibleFormation, kConstraints, 3U, 73U), "three blues have no start in a narrow wedge");
    for (std::size_t const blues : {1U, 2U})
    {
        auto const start = DrawStart(impossibleFormation, kConstraints, blues, 73U);
        Check(start && patrol::GeneralizedFormationFitsBounds(
                start->geometry, impossibleFormation, kConstraints, blues, start->arclength),
            std::to_string(blues) + " blue(s) have a start in a narrow wedge");
    }

    // Regress run 17: if the first wedge is too narrow, a subsequent
    // geometry must be sampled rather than permanently failing the episode.
    auto recoverableFormation = impossibleFormation;
    recoverableFormation.separationAngleRadians = {0.17453293F, 0.35F};
    recoverableFormation.maximumSamplingAttempts = 32U;
    bool recoveredNarrowWedge = false;
    for (unsigned int seed = 0U; seed < 128U && !recoveredNarrowWedge; ++seed)
    {
        auto const initiallySampled = Draw(recoverableFormation, kConstraints, seed);
        if (!initiallySampled
            || 2.F * initiallySampled->separationDistance
                * std::sin(initiallySampled->separationAngle)
                >= 2.25F * kConstraints.collisionDistance)
            continue;
        auto const recovered = DrawStart(recoverableFormation, kConstraints, 3U, seed);
        auto const repeated = DrawStart(recoverableFormation, kConstraints, 3U, seed);
        recoveredNarrowWedge = recovered && repeated
            && Same(recovered->geometry, repeated->geometry)
            && recovered->arclength == repeated->arclength
            && patrol::GeneralizedFormationFitsBounds(
                recovered->geometry, recoverableFormation, kConstraints, 3U, recovered->arclength);
    }
    Check(recoveredNarrowWedge, "a wedge that is too narrow is drawn again");

    // Evaluation phase selection and maximum-size blue teams use the same
    // formation-aware geometry transaction with deterministic seeds.
    // The former large fixed wedge fitted selected spawn phases only. Reject
    // it for P=9 rather than promising an impossible complete circuit.
    Check(!DrawStart(fixed, kConstraints, 9U, 31U), "a wedge that does not fit the whole circuit is refused");
    patrol::PatrolGeometrySettings const feasibleSettings{};
    patrol::PatrolSamplingConstraints const feasibleConstraints{
        22329.375F, 35727.F, 300.F, 0.8F, 1000.F, 2500.F, 750.F};
    auto const start = DrawStart(feasibleSettings, feasibleConstraints, 9U, 31U, 0.F);
    auto const repeated = DrawStart(feasibleSettings, feasibleConstraints, 9U, 31U, 0.F);
    Check(start && repeated && Same(start->geometry, repeated->geometry) && start->arclength == repeated->arclength,
        "an evaluation of nine blues starts the same way again");
    Check(patrol::GeneralizedFormationFitsBounds(
            start->geometry, feasibleSettings, feasibleConstraints, 9U, start->arclength),
        "an evaluation of nine blues starts inside the world");
    Check(!DrawStart(fixed, kConstraints, 9U, 31U, 1.F), "the phase 1 is refused");
    Check(!DrawStart(fixed, kConstraints, 0U, 31U), "a team without a blue is refused");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense patrol geometry", [] {
        TestInvalidSettings();
        TestProjectSettings();
        patrol::PatrolGeometrySettings const settings = Read(ValidDocument()).geometry;
        patrol::PatrolGeometrySettings const fixed = FixedSettings(settings);
        TestSampledGeometry(settings);
        TestFormationBounds(fixed);
        TestEpisodeStart(fixed);
    });
}
