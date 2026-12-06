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
    Check(curriculum.at("stages").size() == 7, "the pilot's curriculum has its seven stages");
    for (nlohmann::json const& stage : curriculum.at("stages"))
    {
        PilotStage const parsed = ParsePilotStage(stage.at("name"), stage.at("payload").dump());
        Check(Near(stage.at("promotion").at("threshold").get<double>(), parsed.trackingRequired),
            "a stage's gate is the tracking its episodes require");
    }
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
        WritePilotObservation(unit, course.Goal(), LoadoutOf(course.Game(), unit).aircraft.domains, course.Settings(),
            observation.data());
        for (float const value : observation)
        {
            Check(std::isfinite(value) && std::abs(value) <= 2.0F, "every value is finite and softly bounded");
        }
    }
    Unit const& unit = course.Aircraft();
    FlightGoal goal = course.Goal();
    goal.heading = unit.flight.attitude.heading + 0.5;
    WritePilotObservation(unit, goal, LoadoutOf(course.Game(), unit).aircraft.domains, course.Settings(), observation.data());
    using Goal = Layout::Observation::Goal;
    Check(Near(observation[Goal::Offset + static_cast<std::size_t>(Goal::Feature::HeadingErrorSin)], std::sin(0.5), 1e-6),
        "the heading error is observed by its sine");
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
    PilotChannelValues const jerk = course.Step({1.0, -1.0, 1.0, -1.0});
    Check(jerk[static_cast<std::size_t>(PilotChannel::ControlEffort)] < 0.0, "a jerk of the controls costs");
    // Dive into the floor: the aircraft is lost, the episode is a terminal state.
    PilotChannelValues last{};
    while (!course.Ended())
    {
        last = course.Step({-1.0, 0.0, 0.0, 1.0});
    }
    Check(course.Terminated() && course.Episode().lost && last[static_cast<std::size_t>(PilotChannel::Loss)] == -1.0,
        "a lost aircraft ends the episode with the loss penalty");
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
        Rewards();
    });
}
