// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/FlightControl3D/tests/visualiser_tests.cpp
 * @brief The FlightControl3D Visualiseur end to end, and the level a curriculum stage sets.
 * @details
 * - ppokit-run plays T6's policy in a copy of the project whose flight_watch sends to this
 *   test's port; the frames arrive in UDP and FlightView draws the last one on a recording
 *   canvas: the 3D scene (runway surfaces), the profile, and each tab of the panel, chosen
 *   by clicks as a user would.
 * - FlightView on known frames: the values of its instruments (targets, slope, episode clock,
 *   deck motion, sink rates, profile, reward bars, crash reasons), written as the panels write
 *   them.
 * - The environment DLL starts its episodes up to the level a curriculum stage gives it
 *   (ppokit-run runs the project's curriculum.json), reports whether an episode measures
 *   that level, and saves the level with its training stream. It refuses a learner whose
 *   discount is not the scenario's, and applies the studio's reward weights whole or not at all.
 *
 * Why it matters: the panel is how a person judges a training, and the curriculum level must
 * survive a checkpoint and a resume.
 */
#include "check.hpp"
#include "end_to_end.hpp"
#include "flight_world.hpp"
#include "recording_canvas.hpp"

#include "ppokit/environment/environment_library.hpp"
#include "ppokit/view/frames.hpp"
#include "ppokit/view/view_library.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace world = ppo::examples::flight::world;
using namespace ppo::shared::testing;

/** @brief A copy of T6 whose Visualiseur sends to `port`, at its highest rate. */
fs::path CopyProject(fs::path const& folder, int port)
{
    fs::path const original(PPO_FLIGHT_T6_PROJECT);
    for (char const* file : {"config/scenario.json", "network.json", "project.json", "task.json", "training.json",
             "curriculum.json", "eval/validation.json", "checkpoints/best/validation.json",
             "checkpoints/best/policy.ppokit", "checkpoints/best/training.ppokit", "checkpoints/latest/policy.ppokit"})
    {
        fs::create_directories((folder / file).parent_path());
        fs::copy_file(original / file, folder / file);
    }
    EditJson(folder / "network.json", [port](Json& network) {
        network["observers"]["nodes"]["watch"]["config"] = {{"port", port}, {"rate", 240}};
    });
    EditJson(folder / "project.json", [](Json& project) {
        project["libraries"] = {{"environment", FLIGHT_ENVIRONMENT_LIBRARY}, {"network", FLIGHT_NETWORK_LIBRARY}};
    });
    // network.json names its Visualiseur: the component library sits in runtime/.
    fs::path const visualiser(FLIGHT_VISUALISER_LIBRARY);
    fs::create_directories(folder / "runtime");
    fs::copy_file(visualiser, folder / "runtime" / visualiser.filename());
    return folder;
}

/** @brief A left click at (x, y): pressed in one frame, released in the next. */
void Click(ppokit::view::ViewerSession& session, float x, float y)
{
    PpokitViewInput input{};
    input.mouseX = x;
    input.mouseY = y;
    input.buttons = 1U;
    session.Input(input);
    input.buttons = 0U;
    session.Input(input);
}

/** @brief The centre of the panel's tab `tab` in a 1280 x 720 window. */
float TabX(int tab)
{
    float const panelX = 1280.F - 470.F;
    float const tabWidth = (470.F - 20.F) / 4.F;
    return panelX + 10.F + (static_cast<float>(tab) + 0.5F) * tabWidth;
}

/** @brief Plays T6 with its Visualiseur and checks what the view draws of the frames. */
void CheckPlayedEpisode(fs::path const& root)
{
    auto const library = ppokit::view::ViewLibrary::Open(FLIGHT_VISUALISER_LIBRARY);
    ppokit::view::ViewerSession session(library, "", 0);
    Check(std::string(session.ViewName()) == "flight", "the FlightControl3D view is the DLL's view");
    Recording const waiting = Rendered(session);
    Check(!waiting.texts.empty() && waiting.texts[0].find("waiting") == 0, "the view says it waits");

    fs::path const project = CopyProject(root / "T6", session.Port());
    int const code = RunWhileReceiving(
        "play --episodes 1 --realtime --step-seconds 0.002 --project \"" + project.string() + "\"", session);
    Check(code == 0, "ppokit-run plays T6 with its Visualiseur");
    Check(session.Received() > 100, "the frames of the episode arrive in UDP");

    // The flight tab (the first): status, guidance, runway, landing; the scene and the profile.
    Recording const flight = Rendered(session);
    // The runway alone is 36 quads: surface, 2 edges, 24 centreline dashes, threshold bar, 8 stripes.
    constexpr std::size_t RunwayTriangles = 2 * 36;
    Check(flight.scenes == 1 && flight.triangles3d >= RunwayTriangles + 2,
        "the view draws the 3D scene: the sea and the marked runway (" + std::to_string(flight.scenes) + " scene(s), "
            + std::to_string(flight.triangles3d) + " triangles)");
    Check(Drew(flight, "Aircraft dynamics: T-6 Texan II"), "the status names the T-6");
    Check(Drew(flight, "Inference | level 12 / 12"), "the status says ppokit-run plays, on the full task");
    Check(Drew(flight, "Guidance: ") && Drew(flight, "Aim point: ") && Drew(flight, "Episode time "),
        "the status shows the guidance, the aim point and the episode clock");
    Check(Drew(flight, "CAS (m/s)") && Drew(flight, "Slope (deg)") && Drew(flight, "Track azimuth (deg)"),
        "the targets table shows the speed, the slope and the track");
    Check(Drew(flight, "Runway dimensions: ") && Drew(flight, "Runway threshold above sea: "),
        "the runway panel shows the runway and the sea");
    Check(Drew(flight, "Sink rate target / actual: "), "the status shows the sink rate and its target");
    Check(Drew(flight, "Episodes ") && Drew(flight, "Crashes "), "the status counts the episodes and their ends");
    Check(Drew(flight, "Approach profile | runway-relative"), "the view draws the approach profile");
    Check(Drew(flight, "Aircraft chase") && Drew(flight, "Runway / flightplan") && Drew(flight, "Runway"),
        "the three cameras can be chosen");

    // Each tab, chosen by a click on its label.
    Click(session, TabX(1), 20.F);
    Recording const controls = Rendered(session);
    Check(Drew(controls, "Network mean") && Drew(controls, "elevator") && Drew(controls, "Episode rewards"),
        "the controls tab shows the played network mean, the applied controls and the reward bars");
    Click(session, TabX(2), 20.F);
    Recording const diagnostics = Rendered(session);
    Check(Drew(diagnostics, "Window: the last") && Drew(diagnostics, "Observation"),
        "the diagnostics tab shows the window of the episode and the observations");
    Click(session, TabX(3), 20.F);
    Recording const crash = Rendered(session);
    Check(Drew(crash, "Last crash reasons"), "the crash tab lists the last crash reasons");
    // The overview camera draws the aircraft's marker in the same scene.
    Click(session, 10.F + 125.F + 6.F + 85.F, 22.F);
    Recording const overview = Rendered(session);
    Check(
        overview.scenes == 1 && overview.triangles3d == flight.triangles3d, "the overview camera draws the same scene");
}

/** @brief A world row, an action and rewards. */
struct KnownFrame final
{
    std::uint64_t sequence = 0; /**< Of the last time it was sent. */
    std::vector<float> row = std::vector<float>(world::Size, 0.F);
    std::vector<float> action = std::vector<float>(6, 0.F);
    std::vector<float> rewards = std::vector<float>(7, 0.F);

    float& At(std::size_t group, std::size_t index) { return row[group + index]; }
};

/** @brief Hands the frame to the view as flight_watch@3 sends it. */
void Send(KnownFrame& frame, ppokit::view::ViewerSession& view)
{
    static std::vector<ppokit::view::FramePort> const ports = {{"aircraft", world::AircraftSize},
        {"airfield", world::AirfieldSize}, {"deck", world::DeckSize}, {"guidance", world::GuidanceSize},
        {"mission", world::MissionSize}, {"landing", world::LandingSize}, {"crash", world::CrashSize},
        {"episode_rewards", world::EpisodeRewardsSize}, {"diagnostics", world::DiagnosticsSize},
        {"action", 6}, {"rewards", 7}};
    std::vector<float const*> values;
    for (std::size_t const offset : {world::AircraftAt, world::AirfieldAt, world::DeckAt, world::GuidanceAt,
             world::MissionAt, world::LandingAt, world::CrashAt, world::EpisodeRewardsAt, world::DiagnosticsAt})
    {
        values.push_back(frame.row.data() + offset);
    }
    values.push_back(frame.action.data());
    values.push_back(frame.rewards.data());
    ppokit::view::FrameWriter writer(ports, 1);
    std::size_t const size = writer.Write(++frame.sequence, 1, values.data());
    view.Show(writer.Data(), size);
}

/** @brief The instruments of the panels, on frames with known values. */
void CheckKnownFrames()
{
    constexpr double DegreesToRadians = 3.14159265358979323846 / 180.0;
    constexpr PpokitColor Blue = 0x66bfffffU;
    constexpr PpokitColor Red = 0xe62937ffU;
    constexpr std::size_t SilhouetteCorners = 3 * 36;
    ppokit::view::ViewerSession view(ppokit::view::ViewLibrary::Open(FLIGHT_VISUALISER_LIBRARY), "", 0);
    KnownFrame frame;
    frame.At(world::AircraftAt, world::AircraftAirspeed) = 61.5F;
    frame.At(world::AircraftAt, world::AircraftPitch) = static_cast<float>(8 * DegreesToRadians);
    frame.At(world::AirfieldAt, world::RunwayLength) = 3600.F;
    frame.At(world::AirfieldAt, world::RunwayWidth) = 120.F;
    frame.At(world::DeckAt, world::ThresholdHeight) = 15.F;
    frame.At(world::GuidanceAt, world::TargetSpeed) = 56.F;
    frame.At(world::GuidanceAt, world::TargetSlope) = static_cast<float>(-3 * DegreesToRadians);
    frame.At(world::GuidanceAt, world::RelativeAlong) = 100.F;
    frame.At(world::GuidanceAt, world::RelativeUp) = static_cast<float>(-100 * std::tan(2 * DegreesToRadians));
    frame.At(world::GuidanceAt, world::AimAlong) = 286.F;
    frame.At(world::GuidanceAt, world::GlideDegrees) = 3.F;
    frame.At(world::GuidanceAt, world::Along) = -300.F;
    frame.At(world::GuidanceAt, world::Height) = 40.F;
    frame.At(world::MissionAt, world::ElapsedSeconds) = 12.5F;
    frame.At(world::MissionAt, world::MaximumSeconds) = 900.F;
    frame.At(world::MissionAt, world::LastOutcome) = 2.F; // Crash
    frame.At(world::MissionAt, world::LastSeconds) = 7.5F;
    frame.At(world::MissionAt, world::AircraftType) = static_cast<float>(world::Pc7);
    Send(frame, view);
    Recording flight = Rendered(view);
    auto const& silhouette = flight.corners3d[Blue];
    bool const leftWing = std::any_of(silhouette.begin(), silhouette.end(),
        [](auto const& corner) { return std::abs(corner[0] + 0.06F) < 1e-5F; });
    bool const rightWing = std::any_of(silhouette.begin(), silhouette.end(),
        [](auto const& corner) { return std::abs(corner[0] - 0.06F) < 1e-5F; });
    Check(flight.modelLoads == 0 && flight.modelsDrawn == 0 && silhouette.size() == SilhouetteCorners
            && leftWing && rightWing,
        "the master silhouette has its closed tapered fuselage and twelve metre wingspan without a fighter model");
    Check(Drew(flight, "Aircraft dynamics: Pilatus PC-7"), "the status names the aircraft of the scenario");
    Check(Drew(flight, "56.0") && Drew(flight, "61.5") && Drew(flight, "+5.5"),
        "the targets compare the target and actual CAS");
    Check(Drew(flight, "-3.00") && Drew(flight, "-2.00"), "the targets compare the flight-path slopes, not the pitch");
    Check(Drew(flight, "Guidance: Approach") && Drew(flight, "Episode time 12.5 / 900 simulated s")
            && Drew(flight, "Last episode: Crash after 7.5 simulated s"),
        "the status shows the guidance and the simulated durations");
    Check(Drew(flight, "Deck: static") && !Drew(flight, "Swell"), "a static deck is shown without motion details");
    Check(Drew(flight, "Aim point: 286 m past the threshold"), "the status shows the aim point");

    // A moving deck, a commanded descent and a sink rate.
    frame.At(world::DeckAt, world::DeckSpeed) = 6.F;
    frame.At(world::DeckAt, world::SwellAmplitude) = 0.6F;
    frame.At(world::DeckAt, world::SwellPeriod) = 9.F;
    frame.At(world::DeckAt, world::Heave) = 0.3F;
    frame.At(world::DeckAt, world::DeckVerticalSpeed) = 0.25F;
    frame.At(world::GuidanceAt, world::DirectionUp) = -0.05F;
    frame.At(world::GuidanceAt, world::RelativeUp) = -4.F;
    Send(frame, view);
    Recording const moving = Rendered(view);
    Check(Drew(moving, "Deck speed: 6.0 m/s along the runway") && Drew(moving, "Deck vertical speed: +0.25 m/s")
            && Drew(moving, "Swell: +/-0.60 m, period 9.0 s, wavelength 126 m") && Drew(moving, "heave +0.30 m"),
        "a moving deck shows its speed, its swell and the present heave");
    // The target of the VerticalSpeed reward: 100 m/s over the deck along the 3-degree slope.
    Check(Drew(moving, "Sink rate target / actual: 5.24 / 4.00 m/s"), "the status compares the sink rates");
    Check(Drew(moving, "Approach profile | runway-relative") && Drew(moving, "Height 40.0 m | path error "),
        "the profile shows the height and its error to the glide plane");
    Check(Drew(moving, "DECK 6.0 m/s (12 kt)   SWELL +/-0.6 m, 9 s   HEAVE +0.30 m"), "the scene shows the deck banner");

    frame.At(world::MissionAt, world::Outcome) = 2.F;
    Send(frame, view);
    Check(Rendered(view).corners3d[Red].size() == SilhouetteCorners, "the original silhouette turns red for a crash");
    // A truncated episode reached its time, distance or altitude limit: the row does not say which.
    frame.At(world::MissionAt, world::Outcome) = 3.F;
    frame.At(world::MissionAt, world::LastOutcome) = 3.F;
    frame.At(world::MissionAt, world::Timeouts) = 4.F;
    Send(frame, view);
    Recording const truncated = Rendered(view);
    Check(Drew(truncated, "Approach | Limit reached") && Drew(truncated, "Crashes 0 | Limits reached 4")
            && Drew(truncated, "Last episode: Limit reached after 7.5 simulated s"),
        "a truncated episode is not said to be out of time");
    frame.At(world::MissionAt, world::Outcome) = 0.F;

    // The episode's reward bars, against the active Stop and Crash weights.
    frame.At(world::EpisodeRewardsAt, world::EpisodeSums) = -25.F;
    frame.At(world::EpisodeRewardsAt, world::ActiveWeights + 5) = 100.F;
    frame.At(world::EpisodeRewardsAt, world::ActiveWeights + 6) = -100.F;
    Send(frame, view);
    Click(view, TabX(1), 20.F);
    Recording const controls = Rendered(view);
    Check(Drew(controls, "Path  -25.00"), "the reward bars show the signed episode sum");

    // The crash panel: each failed measurement and its limit.
    std::size_t const speed = world::CrashConditions + 8 * world::CrashConditionValues;
    std::size_t const pitchLow = world::CrashConditions + 10 * world::CrashConditionValues;
    Click(view, TabX(3), 20.F);
    Check(Drew(Rendered(view), "No crash recorded"), "the crash panel has an explicit empty state");
    frame.At(world::CrashAt, world::HasCrash) = 1.F;
    frame.At(world::CrashAt, speed) = 1.F;
    frame.At(world::CrashAt, speed + 1) = 65.F;
    frame.At(world::CrashAt, speed + 2) = 60.F;
    frame.At(world::CrashAt, pitchLow) = 1.F;
    frame.At(world::CrashAt, pitchLow + 1) = -7.F;
    frame.At(world::CrashAt, pitchLow + 2) = -5.F;
    Send(frame, view);
    Recording const crash = Rendered(view);
    Check(Drew(crash, "Speed (deck-relative)") && Drew(crash, "65.0 / max 60.0 m/s") && Drew(crash, "Pitch")
            && Drew(crash, "-7.0 / min -5.0 deg"),
        "the crash panel shows each failed measurement and its minimum or maximum");
}

/** @brief Values of the world row's mission group after a step or reset. */
struct MissionRow final
{
    double level = 0.0;
    double levels = 0.0;
    double difficulty = 0.0;
    bool startedAirborne = false;
    double mode = 0.0;
};

MissionRow MissionOf(std::vector<float> const& row)
{
    MissionRow mission;
    mission.level = row[world::MissionAt + world::CurriculumLevel];
    mission.levels = row[world::MissionAt + world::CurriculumLevels];
    mission.difficulty = row[world::MissionAt + world::Difficulty];
    mission.startedAirborne = row[world::MissionAt + world::StartedAirborne] > 0.5F;
    mission.mode = row[world::MissionAt + world::Mode];
    return mission;
}

/** @brief Index of the metrics of task.json "metrics" this test reads. */
constexpr std::size_t StoppedMetric = 0;
constexpr std::size_t AirborneStoppedMetric = 7;
constexpr std::size_t MetricCount = 8;

/** @brief One finished training episode: the mission values of its last step and its metrics. */
struct PlayedEpisode final
{
    MissionRow mission;
    std::array<double, MetricCount> metrics{};
};

/**
 * @brief Plays training episodes with neutral actions until one that started airborne
 *        (`airborne`) or rolling ends.
 * @throws std::runtime_error when the training stream has no such episode soon enough.
 */
PlayedEpisode PlayEpisode(ppokit::environment::Environment& environment, bool airborne)
{
    PpokitEnvironmentInfo const& info = environment.Info();
    std::vector<float> observation(info.observationSize);
    std::vector<std::uint8_t> available(1);
    std::vector<float> row(info.worldSize);
    std::vector<float> action(info.actionSize, 0.F);
    std::vector<double> rewards(1);
    std::vector<double> channels(info.rewardChannels);
    constexpr int MaximumEpisodes = 40;
    constexpr int MaximumSteps = 20000;
    for (int episode = 0; episode < MaximumEpisodes; ++episode)
    {
        environment.Reset(observation.data(), available.data(), row.data());
        bool const startedAirborne = MissionOf(row).startedAirborne;
        for (int step = 0; step < MaximumSteps; ++step)
        {
            ppokit::runtime::StepEnd const end = environment.Step(action.data(), observation.data(), available.data(),
                row.data(), rewards.data(), channels.data());
            if (end != ppokit::runtime::StepEnd::Running)
            {
                break;
            }
        }
        if (startedAirborne == airborne)
        {
            PlayedEpisode played;
            played.mission = MissionOf(row);
            environment.EpisodeMetrics(played.metrics.data());
            return played;
        }
    }
    throw std::runtime_error(std::string("no ") + (airborne ? "airborne" : "rolling") + " episode in the training stream");
}

/**
 * @brief The first observation of the last episode of a campaign of 20 seeded episodes.
 * @param inference True for an inference campaign (reset_inference), false for a validation.
 */
std::vector<float> CampaignStart(ppokit::environment::Environment& environment, bool inference)
{
    constexpr std::uint32_t Seed = 4342;
    constexpr std::uint32_t Episodes = 20;
    PpokitEnvironmentInfo const& info = environment.Info();
    std::vector<float> observation(info.observationSize);
    std::vector<float> row(info.worldSize);
    std::vector<std::uint8_t> available(1);
    if (inference)
    {
        environment.ResetInference(Seed, Episodes - 1, Episodes, observation.data(), available.data(), row.data());
    }
    else
    {
        environment.ResetEvaluation(Seed, Episodes - 1, Episodes, observation.data(), available.data(), row.data());
    }
    return observation;
}

/** @brief Levels of T6's start scale and its last one, the full task. */
constexpr double ScaleLevels = 13.0;
constexpr int LastLevel = 12;
/** @brief A level of the start scale below the last one (the "downwind" stage of curriculum.json). */
constexpr int StageLevel = 8;

/**
 * @brief A curriculum stage sets the level episodes start up to; only an airborne start
 *        measures it; playing or training changes the run mode, never the level.
 */
void CheckCurriculumStage(fs::path const& root)
{
    fs::path const project = CopyProject(root / "T6_stage", 47999);
    // Half of the starts roll, so that both kinds of episode come soon in the training stream.
    EditJson(project / "config" / "scenario.json",
        [](Json& scenario) { scenario["training"]["startScale"]["rolloutStartShare"] = 0.5; });
    // With its run profile, as ppokit-run opens it for a project that declares one (reset_inference).
    auto const library = ppokit::environment::EnvironmentLibrary::Open(FLIGHT_ENVIRONMENT_LIBRARY, {}, true);
    Check(library->Info().worldSize == world::Size, "the environment writes the world row of flight_world.hpp");
    Check(library->Info().metricCount == MetricCount, "the environment reports the metrics of task.json");
    ppokit::environment::Environment environment(library, project, 11);

    PlayedEpisode const fullTask = PlayEpisode(environment, true);
    Check(fullTask.mission.level == LastLevel && fullTask.mission.levels == ScaleLevels
            && fullTask.mission.difficulty == 1.0 && fullTask.mission.mode == world::TrainMode,
        "without a curriculum stage, training starts on the full task");

    environment.ApplyCurriculumStage("downwind", R"({"level": 8})");
    PlayedEpisode const airborne = PlayEpisode(environment, true);
    Check(airborne.mission.level == StageLevel
            && std::abs(airborne.mission.difficulty - StageLevel / (ScaleLevels - 1.0)) < 1e-6,
        "a curriculum stage sets the level of the start scale");
    Check(airborne.metrics[AirborneStoppedMetric] == airborne.metrics[StoppedMetric],
        "an airborne episode measures the level: airborne_stopped is its stop");
    PlayedEpisode const rolling = PlayEpisode(environment, false);
    Check(std::isnan(rolling.metrics[AirborneStoppedMetric]) && !std::isnan(rolling.metrics[StoppedMetric]),
        "a rolling start does not measure the level: airborne_stopped is not a number");

    environment.SetLearning(false);
    PlayedEpisode const played = PlayEpisode(environment, true);
    Check(played.mission.mode == world::PlayMode && played.mission.level == StageLevel,
        "playing changes the run mode and leaves the level");

    // The last episode of a campaign of 20: the hardest start of the level for a validation,
    // of the full task for an inference, whatever the level.
    ppokit::environment::Environment fullTaskEnvironment(library, project, 11);
    Check(CampaignStart(environment, true) == CampaignStart(fullTaskEnvironment, true),
        "inference plays the full task whatever level the run trains at");
    Check(CampaignStart(environment, false) != CampaignStart(fullTaskEnvironment, false),
        "a validation campaign plays up to the level of the stage");

    RejectsNaming([&] { environment.ApplyCurriculumStage("beyond", R"({"level": 13})"); },
        "level 13 of a start scale of 13 levels", "a stage beyond the start scale is refused");
    for (char const* payload : {"{}", R"({"level": 1, "window": 30})", R"({"level": "1"})"})
    {
        RejectsNaming([&] { environment.ApplyCurriculumStage("wrong", payload); }, "its payload must be {\"level\": n}",
            "a stage payload that is not exactly a level is refused");
    }
    Check(Json::parse(environment.TrainingState()).at("level") == StageLevel, "a refused stage leaves the level");
}

/** @brief The environment takes the discount of its rewards in the training.json of its project. */
void CheckLearnerDiscount(fs::path const& root)
{
    fs::path const project = CopyProject(root / "T6_discount", 47997);
    EditJson(project / "training.json", [](Json& training) { training["ppo"]["gamma"] = 2; });
    auto const library = ppokit::environment::EnvironmentLibrary::Open(FLIGHT_ENVIRONMENT_LIBRARY);
    RejectsNaming([&] { ppokit::environment::Environment const environment(library, project, 11); },
        (project / "training.json").string() + ": ppo.gamma: 2 must be at most 1", "the discount of the learner is read");
}

/** @brief The active reward weights, in the order of flight::Reward: Path first, Crash last. */
std::vector<double> WeightsOf(ppokit::environment::Environment const& environment)
{
    std::vector<double> weights(environment.Info().rewardChannels);
    environment.Weights(weights.data());
    return weights;
}

/** @brief The studio replaces all the reward weights, or none when one of them is refused. */
void CheckRewardWeights(fs::path const& root)
{
    fs::path const project = CopyProject(root / "T6_weights", 47996);
    auto const library = ppokit::environment::EnvironmentLibrary::Open(FLIGHT_ENVIRONMENT_LIBRARY);
    ppokit::environment::Environment environment(library, project, 11);
    std::vector<double> const initial = WeightsOf(environment);
    std::vector<double> weights = initial;
    weights.front() = 3.0;
    weights.back() = 1.0;
    RejectsNaming([&] { environment.SetWeights(weights.data()); }, "reward.weights.Crash: 1 must be at most 0",
        "a crash cannot be rewarded");
    Check(WeightsOf(environment) == initial, "a refused weight leaves all the others");
    weights.back() = -2.0;
    environment.SetWeights(weights.data());
    Check(WeightsOf(environment) == weights, "valid weights replace the scenario's");
}

/** @brief The training state of the environment, parsed. */
Json StateOf(ppokit::environment::Environment const& environment)
{
    return Json::parse(environment.TrainingState());
}

/**
 * @brief The first observation of the next training episode (the world row also shows the
 *        episodes played before, which differ between a run and its resumption).
 */
std::vector<float> NextStart(ppokit::environment::Environment& environment)
{
    PpokitEnvironmentInfo const& info = environment.Info();
    std::vector<float> observation(info.observationSize);
    std::vector<float> row(info.worldSize);
    std::vector<std::uint8_t> available(1);
    environment.Reset(observation.data(), available.data(), row.data());
    return observation;
}

/**
 * @brief The training state follows the run: a fresh run starts on the full task until a
 *        stage is applied, and a resumed run continues its level and its stream of starts
 *        exactly.
 */
void CheckTrainingState(fs::path const& root)
{
    fs::path const project = CopyProject(root / "T6_state", 47998);
    auto const library = ppokit::environment::EnvironmentLibrary::Open(FLIGHT_ENVIRONMENT_LIBRARY);

    ppokit::environment::Environment trained(library, project, 11);
    Check(StateOf(trained).at("level") == LastLevel, "an environment starts on the full task");
    trained.ApplyCurriculumStage("downwind", R"({"level": 8})");
    PlayEpisode(trained, true);
    std::string const saved = trained.TrainingState();
    Json const state = Json::parse(saved);
    Check(state.at("level") == StageLevel && state.size() == 4 && state.contains("random") && state.contains("next_side"),
        "the state holds the level and the stream of starts of the run");
    std::vector<float> const next = NextStart(trained);

    ppokit::environment::Environment resumed(library, project, 99);
    resumed.RestoreTrainingState(saved);
    Check(resumed.TrainingState() == saved, "a restored state reads back the same");
    Check(NextStart(resumed) == next, "a resumed run draws the same next start as the run it continues");

    // A state saved while the environment owned its curriculum also held a promotion window.
    Json earlier = state;
    earlier["window"] = {{"episodes", 3}, {"stops", 2}};
    earlier["curriculum_state"] = Json::object();
    ppokit::environment::Environment fromEarlier(library, project, 99);
    fromEarlier.RestoreTrainingState(earlier.dump());
    Check(fromEarlier.TrainingState() == saved && NextStart(fromEarlier) == next,
        "a state of an earlier version resumes its level and its stream");

    resumed.RestoreTrainingState({});
    Check(StateOf(resumed).at("level") == LastLevel, "a fresh run forgets the level: the full task until a stage is applied");

    Json beyond = state;
    beyond["level"] = 99;
    RejectsNaming([&] { resumed.RestoreTrainingState(beyond.dump()); }, "outside the start scale of 13 levels",
        "a level beyond the start scale is refused");
    RejectsNaming([&] { resumed.RestoreTrainingState("{}"); }, "not a flight.training_state/1",
        "a state of another schema is refused");
    RejectsNaming([&] { resumed.RestoreTrainingState("level 3"); }, "training state",
        "a state that is not JSON is refused");
    Check(StateOf(resumed).at("level") == LastLevel, "a refused state leaves the level");

    // The BEST of a project records the level it was evaluated at; only a played actor takes it.
    std::string const evaluationLevel = R"({"level": 3, "schema": "flight.evaluation_level/1"})";
    RejectsNaming([&] { resumed.RestoreTrainingState(evaluationLevel); }, "not a flight.training_state/1",
        "a training run refuses an evaluation level");
    resumed.SetLearning(false);
    resumed.RestoreTrainingState(evaluationLevel);
    Check(StateOf(resumed).at("level") == 3, "a played actor is evaluated at the level its record names");
}

} // namespace

int main()
{
    return Run("FlightControl3D Visualiseur", [] {
        ScratchFolder const scratch("flight-visualiser");
        CheckKnownFrames();
        CheckPlayedEpisode(scratch.Path());
        CheckCurriculumStage(scratch.Path());
        CheckTrainingState(scratch.Path());
        CheckLearnerDiscount(scratch.Path());
        CheckRewardWeights(scratch.Path());
    });
}
