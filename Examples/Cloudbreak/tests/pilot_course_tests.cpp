// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/pilot_course_tests.cpp
 * @brief The pilot's course (CloudbreakPilot): goals, safety, measures, rewards, observation.
 *
 * Why it matters: the pilot is trained only on this course and then flies every copilot goal,
 * so the course must be fair (both turn directions), reachable by the reference laws and identical from
 * one evaluation to the next.
 */
#include "pilot_course.hpp"
#include "pilot_observation.hpp"

#include "check.hpp"
#include "cloudbreak_pilot_layout.hpp"
#include "combat_rules.hpp"
#include "flight_laws.hpp"
#include "ppokit/runtime/curriculum.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::RejectsNaming;
using Layout = pilot_task::TaskLayout;

std::filesystem::path const Project = CLOUDBREAK_PILOT_PROJECT;
constexpr double Degree = ppo::shared::math3d::DegreesToRadians;
/** @brief The update at which a stage starts in the rehearsal checks: one of an earlier run, as after a transfer. */
constexpr std::uint64_t StageStart = 1000;

/** @brief The steps of 90 degree turns between `heading` and `heading-fast`, with the airspeed each asks. */
std::vector<std::pair<std::string, double>> const SpeedSteps{
    {"heading-340", 340.0}, {"heading-350", 350.0}, {"heading-360", 360.0},
    {"heading-380", 380.0}, {"heading-400", 400.0}, {"heading-420", 420.0}};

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
    std::vector<std::string> names;
    for (nlohmann::json const& stage : curriculum.at("stages"))
    {
        names.push_back(stage.at("name").get<std::string>());
    }
    std::vector<std::string> const expected{"level", "speed", "climb", "heading-45", "heading", "heading-340", "heading-350",
        "heading-360", "heading-380", "heading-400", "heading-420", "heading-fast", "combined", "waypoints", "varied", "cadence"};
    Check(names == expected, "the pilot's curriculum has its sixteen stages, in order");
    for (nlohmann::json const& stage : curriculum.at("stages"))
    {
        PilotStage const parsed = ParsePilotStage(stage.at("name"), stage.at("payload").dump());
        Check(parsed.holdAfterSettling == (parsed.name != "cadence"), "only the cadence stage gives goals faster than they can be reached");
    }
    Check(settings.rudderAuthority > 0.0 && settings.rudderAuthority < 1.0 && settings.heightMarginScale > 0.0,
        "the airborne rudder authority and the height margins' scale are read");
    FlightLaws laws{};
    laws.maximumBank = 1.2;
    laws.rollPerBankError = 2.0;
    ppo::shared::aircraft3d::AircraftState flight{};
    std::array<double, ControlActions> const controls = PilotControls({0.5, -0.5, 2.0, 0.25}, settings, flight, laws);
    Check(controls[YawAction] == settings.rudderAuthority && controls[0] == 0.5 && controls[1] == -0.5 && controls[3] == 0.25,
        "within the bank limit only the yaw action is reduced, to the rudder's airborne authority");
    flight.attitude.roll = -1.4;
    std::array<double, ControlActions> const limited = PilotControls({0.5, -0.5, 0.0, 0.25}, settings, flight, laws);
    Check(Near(limited[RollAction], 0.4, 1e-9) && limited[0] == 0.5, "banked 0.2 rad past the limit, the roll action rolls back as the laws would");
    Check(PilotControls({0.0, 0.9, 0.0, 0.0}, settings, flight, laws)[RollAction] == 0.9, "and a pilot that rolls back harder keeps its action");
    flight.attitude.roll = 1.4;
    Check(Near(PilotControls({0.0, 0.5, 0.0, 0.0}, settings, flight, laws)[RollAction], -0.4, 1e-9), "the same on the other side");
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
        // In level flight the jet's own flight controls hold the trim: the neutral pilot tracks
        // as well as the reference there, and only there.
        Check(tracking > course.Episode().Tracking() || (std::string(name) == "level" && tracking == course.Episode().Tracking()),
            std::string("stage ") + name + ": and holds its goals longer");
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
    // The directions in the aircraft's axes: a goal along the velocity points where the aircraft flies.
    using Directions = Layout::Observation::Directions;
    auto const direction = [&observation](Directions::Feature feature) {
        return static_cast<double>(observation[Directions::Offset + static_cast<std::size_t>(feature)]);
    };
    FlightGoal along = goal;
    along.heading = std::atan2(unit.flight.localVelocity.y, unit.flight.localVelocity.x);
    along.climbAngle = ClimbAngle(unit.flight);
    WritePilotObservation(unit, along, LoadoutOf(course.Game(), unit).aircraft.domains, course.State().arena, course.Settings(), observation.data());
    Check(Near(direction(Directions::Feature::TargetForward), direction(Directions::Feature::VelocityForward), 1e-4)
            && Near(direction(Directions::Feature::TargetRight), direction(Directions::Feature::VelocityRight), 1e-4)
            && Near(direction(Directions::Feature::TargetUp), direction(Directions::Feature::VelocityUp), 1e-4),
        "a goal along the velocity and the velocity have the same direction in the aircraft's axes");
    Check(direction(Directions::Feature::VelocityForward) > 0.9, "an aircraft flies mostly forward");
    // Wings level: banked, the right wing no longer points a quarter turn to the right.
    Unit level = unit;
    level.flight.attitude.roll = 0.0;
    level.flight.attitude.pitch = 0.0;
    along.heading = level.flight.attitude.heading + 0.5 * 3.14159265358979323846;
    along.climbAngle = 0.0;
    WritePilotObservation(level, along, LoadoutOf(course.Game(), unit).aircraft.domains, course.State().arena, course.Settings(), observation.data());
    Check(direction(Directions::Feature::TargetRight) > 0.9, "a goal a quarter turn to the right points to the right wing");
    // The margins to the floor and the ceiling: 0 on a limit, growing inside.
    using Navigation = Layout::Observation::Navigation;
    auto const margin = [&observation](Navigation::Feature feature) {
        return static_cast<double>(observation[Navigation::Offset + static_cast<std::size_t>(feature)]);
    };
    ppo::shared::world3d::Arena const& arena = course.State().arena;
    Unit low = unit;
    low.flight.altitude = arena.floor;
    WritePilotObservation(low, goal, LoadoutOf(course.Game(), unit).aircraft.domains, arena, course.Settings(), observation.data());
    Check(Near(margin(Navigation::Feature::FloorMargin), 0.0, 1e-6), "on the floor (in altitude) the floor margin is 0");
    Check(margin(Navigation::Feature::CeilingMargin) > 1.0, "and the ceiling is far");
    // A generic pilot (README, decision 171): the same flight in its local horizon reads the
    // same anywhere, here and 500 km away, where the world plane sees its place, its velocity
    // and its local axes otherwise (a quarter turn of the axes stands for any change).
    std::vector<float> here(PilotObservationSize());
    std::vector<float> farAway(PilotObservationSize());
    Unit far = low;
    far.flight.position = {300000.0, -400000.0, low.flight.altitude - 19600.0};
    far.flight.velocity = {-low.flight.velocity.y, low.flight.velocity.x, low.flight.velocity.z - 30.0};
    far.flight.localAxes = {{0.0, 1.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}};
    WritePilotObservation(low, goal, LoadoutOf(course.Game(), unit).aircraft.domains, arena, course.Settings(), here.data());
    WritePilotObservation(far, goal, LoadoutOf(course.Game(), unit).aircraft.domains, arena, course.Settings(), farAway.data());
    Check(here == farAway, "the observation reads the local horizon only, not the place in the world");
    Check(PilotObservationSize() == 31, "the observation has 31 values (no wall margin)");
    low.flight.altitude = arena.floor + 0.5 * course.Settings().heightMarginScale;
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
    Check(episode.Share(episode.climbHeldSteps) >= episode.Share(episode.headingHeldSteps),
        "in the heading stage the heading is the axis that is held least, or as much as the others");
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

/** @brief Rewards: the direction, the climb and the airspeed paid per second, and the loss. */
void Rewards()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    course.Configure(StageNamed("level"));
    // A start high in the start box (3762 m): at the jet's 330 m/s trim the push rotates the
    // nose 1.65 times slower than at 200 m/s, and only from this height does the dive reach
    // the vertical, where the heading turns away, before the floor.
    std::mt19937 random(8);
    course.Reset(random);
    double const step = course.Game().arena.timing.DecisionStep();
    auto const value = [](PilotChannelValues const& raw, PilotChannel channel) { return raw[static_cast<std::size_t>(channel)]; };
    PilotChannelValues const held = course.Step(Reference(course));
    Check(value(held, PilotChannel::Direction) > 0.999 * step && value(held, PilotChannel::Direction) <= step,
        "flying where the goal points pays the full direction reward");
    Check(value(held, PilotChannel::Climb) > 0.8 * step && value(held, PilotChannel::Speed) > 0.8 * step,
        "a goal held pays nearly the full climb and airspeed rewards");
    Check(value(held, PilotChannel::Loss) == 0.0, "no loss, no loss penalty");
    // Dive into the floor: every term pays less, then the aircraft is lost, a terminal state.
    PilotChannelValues last{};
    PilotChannelValues lowest = held;
    while (!course.Ended())
    {
        last = course.Step({-1.0, 0.0, 0.0, 1.0});
        if (!course.Ended())
        {
            for (std::size_t channel = 0; channel < PilotChannelCount; ++channel)
            {
                lowest[channel] = std::min(lowest[channel], last[channel]);
            }
        }
    }
    Check(value(lowest, PilotChannel::Direction) < 0.95 * step && value(lowest, PilotChannel::Direction) >= 0.0,
        "a dive away from a level goal pays less direction, never less than 0");
    Check(value(lowest, PilotChannel::Climb) < 0.2 * step && value(lowest, PilotChannel::Speed) < value(held, PilotChannel::Speed),
        "and less climb and airspeed");
    Check(course.Terminated() && course.Episode().lost && value(last, PilotChannel::Loss) == -1.0,
        "a lost aircraft ends the episode with the loss penalty");
    Check(value(last, PilotChannel::Direction) == 0.0 && value(last, PilotChannel::Climb) == 0.0 && value(last, PilotChannel::Speed) == 0.0,
        "and earns nothing at its last step");
    Check(course.Episode().lostAtFloor && !course.Episode().lostAtCeiling && !course.Episode().lostAtWall,
        "a dive is lost at the floor, and nowhere else");
    Check(!course.Succeeded(), "a lost aircraft does not succeed");
}

/**
 * @brief The speed steps: each asks turns of up to 90 degrees at one airspeed, its own from the
 *        first goal on; the airspeeds rise from the start's to heading-fast's fastest, and
 *        heading-fast asks what it asked before the steps.
 */
void SpeedStepsAskTheirAirspeed()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    // The heading stage has no airspeed axis: its turns are flown at the start's airspeed.
    course.Configure(StageNamed("heading"));
    std::mt19937 random(EvaluationSeed(930001U, 0U));
    course.Reset(random);
    double const start = course.Aircraft().flight.airspeed;
    Check(course.Goal().airspeed == start, "the heading stage turns at the start's airspeed");
    double previous = start;
    for (auto const& [name, airspeed] : SpeedSteps)
    {
        PilotStage const stage = StageNamed(name);
        Check(stage.heading && stage.airspeed && !stage.climb && !stage.waypoints && stage.holdAfterSettling,
            name + ": turns at a held airspeed, each goal held once it could be reached");
        Check(stage.airspeedGoals.minimum == airspeed && stage.airspeedGoals.maximum == airspeed, name + ": one airspeed, its own");
        Check(Near(stage.headingChange, 90.0 * Degree, 1e-12) && stage.climbAngle == 0.0, name + ": level turns of up to 90 degrees");
        Check(stage.hold.minimum == 45.0 && stage.hold.maximum == 60.0 && stage.maximumSeconds == 180.0 && stage.trackingRequired == 0.6,
            name + ": holds of 45 to 60 s in 180 s, 60 % of the measured time held");
        Check(airspeed > previous, name + ": each step is faster than the one before, the first than the start");
        previous = airspeed;
        course.Configure(stage);
        for (std::uint32_t episode = 0; episode < 3; ++episode)
        {
            std::mt19937 draw(EvaluationSeed(930001U, episode));
            course.Reset(draw);
            Check(course.Goal().airspeed == airspeed, name + ": the first goal already asks the step's airspeed");
        }
    }
    PilotStage const fast = StageNamed("heading-fast");
    Check(fast.heading && fast.airspeed && !fast.climb && fast.airspeedGoals.minimum == 360.0 && fast.airspeedGoals.maximum == 420.0
            && Near(fast.headingChange, 90.0 * Degree, 1e-12) && fast.hold.minimum == 45.0 && fast.hold.maximum == 60.0
            && fast.maximumSeconds == 270.0 && fast.trackingRequired == 0.6,
        "heading-fast asks what it asked before the steps: 90 degree turns at 360 to 420 m/s");
    Check(previous == fast.airspeedGoals.maximum, "the last step reaches heading-fast's fastest airspeed");
}

/**
 * @brief Left and right turns alike: the course draws as many of each, none beyond the stage's
 *        change; a goal mirrored to the other side is observed mirrored, and the reference law
 *        rolls the other way by as much.
 */
void TurnsBothWays()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    PilotStage const stage = StageNamed("heading-400");
    course.Configure(stage);
    std::uint32_t constexpr Episodes = 200;
    std::uint32_t left = 0;
    double largest = 0.0;
    for (std::uint32_t episode = 0; episode < Episodes; ++episode)
    {
        std::mt19937 random(EvaluationSeed(940001U, episode));
        course.Reset(random);
        // Starts are at the centre: the first goal is the drawn turn, on its drawn side.
        double const turn = ppo::shared::math3d::WrapAngle(course.Goal().heading - course.Aircraft().flight.attitude.heading);
        left += turn < 0.0 ? 1U : 0U;
        largest = std::max(largest, std::abs(turn));
    }
    Check(left >= 2 * Episodes / 5 && left <= 3 * Episodes / 5, "the course draws as many left turns as right ones, 40 to 60 % each");
    Check(largest <= stage.headingChange + 1e-9, "and none beyond the stage's 90 degrees");
    // Wings level, no roll rate: the only side the aircraft favours is the goal's.
    Unit level = course.Aircraft();
    level.flight.attitude.roll = 0.0;
    level.flight.rollRate = 0.0;
    double const heading = level.flight.attitude.heading;
    FlightGoal const right{heading + 0.5, 0.0, level.flight.airspeed};
    FlightGoal const mirrored{heading - 0.5, 0.0, level.flight.airspeed};
    Loadout const& loadout = LoadoutOf(course.Game(), level);
    std::vector<float> seen(PilotObservationSize(), 0.0F);
    std::vector<float> seenMirrored(PilotObservationSize(), 0.0F);
    WritePilotObservation(level, right, loadout.aircraft.domains, course.State().arena, course.Settings(), seen.data());
    WritePilotObservation(level, mirrored, loadout.aircraft.domains, course.State().arena, course.Settings(), seenMirrored.data());
    std::size_t const headingSin = Layout::Observation::Goal::Offset
        + static_cast<std::size_t>(Layout::Observation::Goal::Feature::HeadingErrorSin);
    std::size_t const targetRight = Layout::Observation::Directions::Offset
        + static_cast<std::size_t>(Layout::Observation::Directions::Feature::TargetRight);
    for (std::size_t index = 0; index < seen.size(); ++index)
    {
        bool const sided = index == headingSin || index == targetRight;
        double const expected = sided ? -seenMirrored[index] : seenMirrored[index];
        Check(Near(seen[index], expected, 1e-6), "a mirrored goal is observed mirrored: its side changes sign, nothing else");
    }
    Check(seen[headingSin] > 0.4, "a goal to the right is seen to the right");
    FlightLaws const& laws = loadout.aircraft.laws;
    std::array<double, ControlActions> const toRight = FlyTowards(right, level.flight, laws);
    std::array<double, ControlActions> const toLeft = FlyTowards(mirrored, level.flight, laws);
    Check(Near(toRight[RollAction], -toLeft[RollAction], 1e-9) && toRight[RollAction] > 0.0,
        "the reference law rolls towards the goal, by as much on either side");
    Check(toRight[0] == toLeft[0] && toRight[YawAction] == toLeft[YawAction] && toRight[3] == toLeft[3],
        "and pulls, yaws and sets the power alike");
}

/**
 * @brief Measured time: every stage whose success is measured leaves time to measure its
 *        slowest first goal before its time limit, a turning stage its shortest hold whole; an
 *        episode with nothing measured does not succeed, even with its flight kept.
 */
void MeasuredPeriods()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    PilotSettings const& settings = course.Settings();
    // The starts' airspeeds: the jet's trim, within a few m/s of each other.
    course.Configure(StageNamed("heading"));
    double slowest = std::numeric_limits<double>::max();
    double fastest = 0.0;
    for (std::uint32_t episode = 0; episode < 26; ++episode)
    {
        std::mt19937 random(EvaluationSeed(940001U, episode));
        course.Reset(random);
        slowest = std::min(slowest, course.Aircraft().flight.airspeed);
        fastest = std::max(fastest, course.Aircraft().flight.airspeed);
    }
    nlohmann::json const curriculum = ReadJson(Project / "curriculum.json");
    for (nlohmann::json const& entry : curriculum.at("stages"))
    {
        PilotStage const stage = ParsePilotStage(entry.at("name"), entry.at("payload").dump());
        if (stage.trackingRequired > 0.0)
        {
            // An episode that measures nothing, as one kept to its end under a safety goal,
            // never succeeds: here one just started, with its flight kept.
            course.Configure(stage);
            std::mt19937 random(EvaluationSeed(940101U, 0U));
            course.Reset(random);
            Check(course.Episode().settledSteps == 0 && !course.Episode().lost && !course.Succeeded(),
                stage.name + ": an episode with nothing measured does not succeed");
        }
        if (stage.trackingRequired == 0.0)
        {
            // Waypoints, varied, cadence: their success is to keep the flight, whatever is measured.
            continue;
        }
        // The course's own time to reach a goal (TimeToReach): settling, turn, change of airspeed.
        // A safety goal out of the safe heights starts the settling again: such an episode
        // measures less, or nothing.
        double const turn = stage.heading ? stage.headingChange : 0.0;
        double const speedChange = stage.airspeed
            ? std::max({stage.airspeedGoals.maximum - slowest, fastest - stage.airspeedGoals.minimum, 0.0})
            : 0.0;
        double const reached = settings.settle + turn / settings.turnRate + speedChange / settings.acceleration;
        Check(reached < stage.maximumSeconds, stage.name + ": its slowest first goal is measured before the time limit");
        if (stage.heading && !stage.climb)
        {
            Check(reached + stage.hold.minimum <= stage.maximumSeconds, stage.name + ": and the shortest hold of a turn is measured whole");
        }
    }
    Check(PilotEpisode{}.Tracking() == 0.0, "nothing measured, nothing tracked");
}

/**
 * @brief Free flight (README, decision 171): the course's arena has no side wall and every
 *        episode starts at the centre. Flying the fastest and the longest stages, the reference
 *        law goes past where the walls of a match stand, and of the old course, without a loss.
 */
void FliesFree()
{
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    course.Configure(StageNamed("heading-400"));
    double matchHalf = 0.0;
    for (std::uint32_t episode = 0; episode < 8; ++episode)
    {
        std::mt19937 random(EvaluationSeed(930001U, episode));
        course.Reset(random);
        Check(!course.State().arena.walls, "the course's arena has no side wall");
        matchHalf = course.State().arena.halfNorth;
        ppo::shared::math3d::Vec3 const& start = course.Aircraft().flight.position;
        Check(std::hypot(start.x, start.y) < 1.0, "an episode starts at the centre of the arena");
    }
    double farthest = 0.0;
    for (char const* name : {"heading-fast", "combined"})
    {
        course.Configure(StageNamed(name));
        for (std::uint32_t episode = 0; episode < 2; ++episode)
        {
            std::mt19937 random(EvaluationSeed(930001U + episode, episode));
            course.Reset(random);
            while (!course.Ended())
            {
                course.Step(Reference(course));
                ppo::shared::math3d::Vec3 const& position = course.Aircraft().flight.position;
                farthest = std::max(farthest, std::hypot(position.x, position.y));
            }
            Check(!course.Episode().lost && !course.Episode().lostAtWall && course.Episode().settledSteps > 0,
                std::string(name) + ": the reference keeps its flight and its measured goals");
        }
    }
    Check(farthest > 2.0 * matchHalf, "the reference flies past where the walls of a match, and of the old 140 km course, stand");
}

/** @brief The share of a stage's training updates each stage of `plan` is trained in, over a whole cycle of its rehearsals. */
std::map<std::string, double> RehearsalShares(ppokit::runtime::OrchestrationPlan const& plan, std::size_t stage)
{
    std::uint64_t weights = 0;
    for (std::uint32_t const weight : plan.stages[stage].rehearsalWeights)
    {
        weights += weight;
    }
    std::uint64_t const cycle = weights * plan.blockUpdates;
    ppokit::runtime::CurriculumEngine engine(plan);
    engine.Restore(stage, 0, 0, StageStart, StageStart);
    std::map<std::string, double> shares;
    for (std::uint64_t update = StageStart; update < StageStart + cycle; ++update)
    {
        engine.RecordUpdate(update);
        shares[engine.ActiveStageName()] += 1.0 / static_cast<double>(cycle);
    }
    return shares;
}

/** @brief The sum of the shares of the stages named. */
double ShareOf(std::map<std::string, double> const& shares, std::vector<std::string> const& names)
{
    double total = 0.0;
    for (std::string const& name : names)
    {
        auto const found = shares.find(name);
        total += found == shares.end() ? 0.0 : found->second;
    }
    return total;
}

/**
 * @brief Rehearsals: each stage names only itself and stages learned before it; from the first
 *        speed step on, PPOKit's schedule trains 55 % of the updates on the stage, 20 % on the
 *        stages just before it, 10 % on turns at the start's airspeed, 10 % on the speed stage
 *        and 5 % on level flight and climbs, and starts with the stage itself.
 */
void Rehearsals()
{
    nlohmann::json const curriculum = ReadJson(Project / "curriculum.json");
    std::vector<std::string> learned;
    for (nlohmann::json const& stage : curriculum.at("stages"))
    {
        std::string const name = stage.at("name").get<std::string>();
        learned.push_back(name);
        if (!stage.contains("rehearsal_weights"))
        {
            continue;
        }
        // PPOKit weighs the plan's stages by name and ignores any other name, silently.
        for (auto const& weight : stage.at("rehearsal_weights").items())
        {
            Check(std::find(learned.begin(), learned.end(), weight.key()) != learned.end() && weight.value().get<int>() > 0,
                name + " rehearses " + weight.key() + ", itself or a stage learned before it");
        }
    }
    ppokit::runtime::OrchestrationPlan const plan = ppokit::runtime::LoadOrchestrationPlan(Project / "curriculum.json");
    std::optional<std::size_t> const found = ppokit::runtime::CurriculumEngine(plan).StageIndex(SpeedSteps.front().first);
    Check(found.has_value(), "the first speed step is a stage of the plan");
    std::size_t const firstStep = *found;
    for (std::size_t index = firstStep; index < plan.stages.size(); ++index)
    {
        std::string const& name = plan.stages[index].name;
        std::map<std::string, double> const shares = RehearsalShares(plan, index);
        double const current = ShareOf(shares, {name});
        double const speed = ShareOf(shares, {"speed"});
        double const fundamentals = ShareOf(shares, {"level", "climb"});
        double const initialTurns = ShareOf(shares, {"heading-45", "heading"});
        Check(Near(current, 0.55, 1e-12), name + ": 55 % of the updates on the stage itself");
        Check(Near(speed, 0.10, 1e-12) && Near(fundamentals, 0.05, 1e-12), name + ": 10 % on the speed stage, 5 % on level flight and climbs");
        double const previousSteps = 1.0 - current - speed - fundamentals - initialTurns;
        if (index == firstStep)
        {
            // The stage just before heading-340 is heading: its turns at the start's airspeed are
            // both the initial turns and the previous stage's.
            Check(Near(initialTurns, 0.30, 1e-12) && Near(previousSteps, 0.0, 1e-12),
                name + ": 30 % on the turns at the start's airspeed, those of the stage just before");
        }
        else
        {
            Check(Near(initialTurns, 0.10, 1e-12) && Near(previousSteps, 0.20, 1e-12),
                name + ": 10 % on turns at the start's airspeed, 20 % on the stages just before");
        }
        std::size_t previous = 0;
        std::vector<std::string> const others{name, "speed", "level", "climb", "heading-45", "heading"};
        for (auto const& share : shares)
        {
            previous += std::find(others.begin(), others.end(), share.first) == others.end() ? 1 : 0;
        }
        // Before heading-350 there is one step, heading-340, and the heading stage's turns.
        Check(index <= firstStep + 1 || previous >= 2, name + ": the previous share spreads over at least two stages");
        ppokit::runtime::CurriculumEngine engine(plan);
        engine.Restore(index, 0, 0, StageStart, StageStart);
        engine.RecordUpdate(StageStart);
        Check(engine.ActiveStageName() == name, name + ": its first block trains the stage itself");
    }
}

/**
 * @brief The seed of an evaluation episode: the suite's seed spread by the golden ratio plus the
 *        episode's index in the campaign, as the PPO evaluations have always drawn them; two
 *        episodes of one seed fly different scenarios.
 */
void EvaluationSeeds()
{
    Check(EvaluationSeed(940001U, 3U) == 2436749980U, "the evaluation scenarios of the PPO runs stay the ones they were");
    PilotCourse course(Project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    course.Configure(StageNamed("heading-400"));
    std::mt19937 first(EvaluationSeed(940001U, 0U));
    course.Reset(first);
    FlightGoal const one = course.Goal();
    std::mt19937 second(EvaluationSeed(940001U, 1U));
    course.Reset(second);
    Check(one.heading != course.Goal().heading, "two episodes of one seed of a suite fly different scenarios");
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
        SpeedStepsAskTheirAirspeed();
        TurnsBothWays();
        MeasuredPeriods();
        FliesFree();
        Rehearsals();
        EvaluationSeeds();
    });
}
