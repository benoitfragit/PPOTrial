/**
 * @file Examples/Cloudbreak/tests/pilot_course_tests.cpp
 * @brief The pilot's course (CloudbreakPilot): goals, safety, measures, rewards, observation.
 */
#include "pilot_course.hpp"
#include "pilot_observation.hpp"

#include "check.hpp"
#include "cloudbreak_pilot_layout.hpp"
#include "combat_rules.hpp"
#include "flight_laws.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <random>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::RejectsNaming;
using Layout = pilot_task::TaskLayout;

std::filesystem::path const Project = CLOUDBREAK_PILOT_PROJECT;

nlohmann::json ReadJson(std::filesystem::path const& file)
{
    std::ifstream input(file);
    return nlohmann::json::parse(input);
}

PilotStage StageNamed(std::string const& name)
{
    nlohmann::json const curriculum = ReadJson(Project / "curriculum.json");
    for (nlohmann::json const& stage : curriculum.at("stages"))
    {
        if (stage.at("name") == name)
        {
            return ParsePilotStage(name, stage.at("payload").dump());
        }
    }
    throw std::runtime_error("no pilot stage " + name);
}

/** @brief The reference pilot's actions on the course. */
std::array<double, ControlActions> Reference(PilotCourse const& course)
{
    Unit const& unit = course.Aircraft();
    return FlyTowards(course.Goal(), unit.flight, LoadoutOf(course.Game(), unit).aircraft.laws);
}

/** @brief Flies an episode; returns the discounted return with the task's weights. */
double FlyEpisode(PilotCourse& course, std::uint32_t seed, bool reference)
{
    std::mt19937 random(seed);
    course.Reset(random);
    double total = 0.0;
    double discount = 1.0;
    while (!course.Ended())
    {
        std::array<double, ControlActions> const actions = reference ? Reference(course) : std::array<double, ControlActions>{};
        PilotChannelValues const raw = course.Step(actions);
        for (std::size_t channel = 0; channel < PilotChannelCount; ++channel)
        {
            total += discount * Layout::Reward::DefaultWeights[channel] * raw[channel];
        }
        discount *= course.Settings().gamma;
    }
    return total;
}

/** @brief The settings and the curriculum: the discount is the learner's, every stage parses. */
void SettingsAndStages()
{
    PilotSettings const settings = LoadPilotSettings(Project);
    double const learner = ReadJson(Project / "training.json").at("ppo").at("gamma").get<double>();
    Check(Near(settings.gamma, learner, 1e-12), "the pilot's potential uses the learner's discount");
    Check(std::filesystem::is_regular_file(settings.game / "config" / "arena.json"), "the pilot flies the game project's aircraft");
    nlohmann::json const curriculum = ReadJson(Project / "curriculum.json");
    Check(curriculum.at("stages").size() == 8, "the pilot's curriculum has its eight stages");
    for (nlohmann::json const& stage : curriculum.at("stages"))
    {
        PilotStage const parsed = ParsePilotStage(stage.at("name"), stage.at("payload").dump());
        Check(parsed.holdAfterSettling == (parsed.name != "cadence"), "only the cadence stage gives goals faster than they can be reached");
    }
    Check(settings.bankLimit > 0.0 && settings.pitchLimit > 0.0 && settings.heightMarginScale > 0.0 && settings.wallMarginScale > 0.0,
        "the envelope's attitude limits and the margins' scales are read");
    RejectsNaming([] { ParsePilotStage("bad", R"({"hold_s":[0.01,2],"heading_change_deg":0,"climb_deg":0,"airspeed_mps":[90,100],"max_seconds":60,"tracking_required":0.5})"); },
        "hold_s", "a hold shorter than a decision step is refused");
    RejectsNaming([] { ParsePilotStage("bad", R"({"hold_s":[1,2],"heading_change_deg":0,"climb_deg":0,"airspeed_mps":[90,100],"max_seconds":60,"tracking_required":0.5,"spin":true})"); },
        "spin", "an unknown field of a stage is refused");
}

/** @brief The same seed and actions give the same episode; a lost aircraft ends it as a terminal state. */
void Determinism()
{
    PilotCourse first(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    PilotCourse second(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    PilotStage const stage = StageNamed("combined");
    first.Configure(stage);
    second.Configure(stage);
    double const one = FlyEpisode(first, 4, true);
    double const two = FlyEpisode(second, 4, true);
    Check(one == two && first.Aircraft().flight.position.x == second.Aircraft().flight.position.x,
        "the same seed and actions give the same episode, bit for bit");
    Check(first.Episode().goals > 1 && !first.Terminated(), "the episode gives several goals and ends at its time limit");
}

/** @brief The reference pilot holds its goals and earns more than a pilot that does not fly. */
void ReferenceRanksFirst()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    for (char const* name : {"level", "speed", "heading"})
    {
        course.Configure(StageNamed(name));
        double const reference = FlyEpisode(course, 930001, true);
        bool const succeeded = course.Succeeded();
        double const tracking = course.Episode().Tracking();
        double const neutral = FlyEpisode(course, 930001, false);
        Check(reference > neutral, std::string("stage ") + name + ": the reference pilot earns more than the neutral one");
        Check(tracking > course.Episode().Tracking(), std::string("stage ") + name + ": and holds its goals longer");
        Check(succeeded || std::string(name) == "heading", std::string("stage ") + name + ": the reference pilot succeeds");
    }
}

/** @brief The observation has the task's size, finite values of about 1, and the goal's errors. */
void Observation()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    course.Configure(StageNamed("varied"));
    std::mt19937 random(11);
    course.Reset(random);
    std::vector<float> observation(PilotObservationSize(), 0.0F);
    Check(PilotObservationSize() == Layout::Observation::Size, "the observation has task.json's size");
    for (int step = 0; step < 300 && !course.Ended(); ++step)
    {
        course.Step(Reference(course));
        Unit const& unit = course.Aircraft();
        WritePilotObservation(unit, course.Goal(), LoadoutOf(course.Game(), unit).aircraft.domains, course.State().arena, course.Settings(),
            observation.data());
        for (float const value : observation)
        {
            Check(std::isfinite(value) && std::abs(value) <= 2.0F, "every value is finite and softly bounded");
        }
    }
    Unit const& unit = course.Aircraft();
    FlightGoal goal = course.Goal();
    goal.heading = unit.flight.attitude.heading + 0.5;
    WritePilotObservation(unit, goal, LoadoutOf(course.Game(), unit).aircraft.domains, course.State().arena, course.Settings(), observation.data());
    using Goal = Layout::Observation::Goal;
    Check(Near(observation[Goal::Offset + static_cast<std::size_t>(Goal::Feature::HeadingErrorSin)], std::sin(0.5), 1e-6),
        "the heading error is observed by its sine");
    // The margins to the arena's limits: 0 on a limit, growing inside, the nearest wall.
    using Navigation = Layout::Observation::Navigation;
    auto const margin = [&observation](Navigation::Feature feature) {
        return static_cast<double>(observation[Navigation::Offset + static_cast<std::size_t>(feature)]);
    };
    ppo::shared::world3d::Arena const& arena = course.State().arena;
    Unit low = unit;
    low.flight.position = {arena.halfNorth - 1000.0, 0.0, arena.floor};
    WritePilotObservation(low, goal, LoadoutOf(course.Game(), unit).aircraft.domains, arena, course.Settings(), observation.data());
    Check(Near(margin(Navigation::Feature::FloorMargin), 0.0, 1e-6), "on the floor the floor margin is 0");
    Check(margin(Navigation::Feature::CeilingMargin) > 1.0, "and the ceiling is far");
    Check(Near(margin(Navigation::Feature::WallMargin), 1000.0 / course.Settings().wallMarginScale, 1e-6),
        "the wall margin is the distance to the nearest wall over its scale");
    low.flight.position.z = arena.floor + 0.5 * course.Settings().heightMarginScale;
    WritePilotObservation(low, goal, LoadoutOf(course.Game(), unit).aircraft.domains, arena, course.Settings(), observation.data());
    Check(Near(margin(Navigation::Feature::FloorMargin), 0.5, 1e-6), "half the scale above the floor reads 0.5");
}

/** @brief What an episode measures beyond its tracking: each axis, the time to hold a goal, the safety, the cause of a loss. */
void Measures()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    course.Configure(StageNamed("heading"));
    FlyEpisode(course, 930001, true);
    PilotEpisode const& episode = course.Episode();
    Check(episode.steps > 0 && episode.settledSteps > 0 && episode.settledSteps <= episode.steps, "steps are counted, the settled ones among them");
    Check(episode.Share(episode.headingHeldSteps) >= episode.Tracking() && episode.Share(episode.climbHeldSteps) >= episode.Tracking()
            && episode.Share(episode.airspeedHeldSteps) >= episode.Tracking(),
        "each axis is held at least as long as all three together");
    Check(episode.Share(episode.climbHeldSteps) > episode.Share(episode.headingHeldSteps),
        "in the heading stage the heading is the axis that is held least");
    Check(episode.goalsReached >= 1 && episode.goalsReached <= episode.goals && episode.reachSeconds > 0.0,
        "goals are reached, each after some time");
    Check(!episode.lost && !episode.lostAtFloor && !episode.lostAtCeiling && !episode.lostAtWall, "no loss, no cause of loss");
}

/**
 * @brief Goals at a copilot's rhythm: several per second at the fastest, replaced before they
 *        can be reached; the reference pilot keeps the flight on every validation seed tried.
 */
void CopilotCadence()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    PilotStage const stage = StageNamed("cadence");
    course.Configure(stage);
    for (std::uint32_t seed : {930001U, 930002U, 930003U})
    {
        FlyEpisode(course, seed, true);
        PilotEpisode const& episode = course.Episode();
        double const seconds = episode.steps * course.Game().arena.timing.DecisionStep();
        Check(!episode.lost && course.Succeeded(), "the reference pilot keeps the flight under goals at a copilot's rhythm");
        Check(episode.goals > seconds / stage.hold.maximum, "goals follow each other at the rhythm of the stage's hold");
    }
}

/** @brief Rewards: the progress potential, the loss and the costs. */
void Rewards()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    course.Configure(StageNamed("level"));
    std::mt19937 random(2);
    course.Reset(random);
    PilotChannelValues const held = course.Step(Reference(course));
    Check(held[static_cast<std::size_t>(PilotChannel::Tracking)] > 0.9 * course.Game().arena.timing.DecisionStep(),
        "a goal held pays nearly its full closeness per second");
    Check(held[static_cast<std::size_t>(PilotChannel::Loss)] == 0.0, "no loss, no loss penalty");
    Check(held[static_cast<std::size_t>(PilotChannel::FlightEnvelope)] == 0.0, "level flight is inside the envelope");
    PilotChannelValues const jerk = course.Step({1.0, -1.0, 1.0, -1.0});
    Check(jerk[static_cast<std::size_t>(PilotChannel::ControlEffort)] < 0.0, "a jerk of the controls costs");
    // Dive into the floor: the aircraft is lost, the episode is a terminal state.
    PilotChannelValues last{};
    double steepest = 0.0;
    double envelope = 0.0;
    while (!course.Ended())
    {
        last = course.Step({-1.0, 0.0, 0.0, 1.0});
        if (!course.Ended() && std::abs(course.Aircraft().flight.attitude.pitch) > steepest)
        {
            steepest = std::abs(course.Aircraft().flight.attitude.pitch);
            envelope = last[static_cast<std::size_t>(PilotChannel::FlightEnvelope)];
        }
    }
    Check(steepest > course.Settings().pitchLimit && envelope < 0.0, "a dive steeper than the pitch limit is outside the envelope");
    Check(course.Terminated() && course.Episode().lost && last[static_cast<std::size_t>(PilotChannel::Loss)] == -1.0,
        "a lost aircraft ends the episode with the loss penalty");
    Check(course.Episode().lostAtFloor && !course.Episode().lostAtCeiling && !course.Episode().lostAtWall,
        "a dive is lost at the floor, and nowhere else");
    // A roll held: beyond the bank limit the attitude costs, whatever the goal.
    course.Reset(random);
    double banked = 0.0;
    for (int step = 0; step < 100 && !course.Ended(); ++step)
    {
        PilotChannelValues const rolled = course.Step({0.0, 1.0, 0.0, 0.5});
        if (!course.Ended() && std::abs(course.Aircraft().flight.attitude.roll) > 1.2 * course.Settings().bankLimit)
        {
            banked = rolled[static_cast<std::size_t>(PilotChannel::FlightEnvelope)];
            break;
        }
    }
    Check(banked < 0.0, "a bank beyond the limit is outside the envelope");
    Check(!course.Succeeded(), "a lost aircraft does not succeed");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakPilotCourseTests", [] {
        SettingsAndStages();
        Determinism();
        ReferenceRanksFirst();
        Observation();
        Measures();
        CopilotCadence();
        Rewards();
    });
}
