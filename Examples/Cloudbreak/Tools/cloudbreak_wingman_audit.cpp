/**
 * @file cloudbreak_wingman_audit.cpp
 * @brief Replay a deterministic patrol X-ray and measure how individual observation
 *        groups affect climb requests below the altitude band and the assigned slot.
 */
#include "cloudbreak_layout.hpp"
#include "mission_control.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/view/xray.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace {
using namespace ppo::examples::cloudbreak;
using Task = task::TaskLayout;
using Obs = Task::Observation;
using Patrol = Obs::Patrol;
using Feature = Patrol::Feature;
using Json = nlohmann::json;
using Observations = std::array<float, Task::MaximumAgents * Obs::Size>;
using Actions = std::array<float, Task::MaximumAgents * Task::Action::Size>;
using Mask = std::array<std::uint8_t, Task::MaximumAgents>;

/** @brief A single ablation, starting from the original observations every time. */
struct Probe final
{
    char const* name;
    Feature first;
    std::size_t width;
    double sum = 0.0;
    double absoluteSum = 0.0;
    std::size_t lower = 0;
    std::size_t higher = 0;
    std::size_t descentWithout = 0;
};

/** @brief Angle the pilot receives, including saturation of the Gaussian action. */
double ClimbDegrees(Actions const& actions, std::size_t slot, FlightLaws const& laws,
    MissionControlSettings const& mission)
{
    GoalAction goal{};
    auto const first = actions.begin() + slot * Task::Action::Size + Task::Action::Goal::Offset;
    std::copy_n(first, goal.size(), goal.begin());
    if (!std::all_of(goal.begin(), goal.end(), [](double value) { return std::isfinite(value); }))
    {
        throw std::runtime_error("non-finite goal action");
    }
    return GoalOfAction(goal, {}, laws, mission).climbAngle / ppo::shared::math3d::DegreesToRadians;
}

/** @brief Replay all live rows first. A mismatch invalidates the entire report. */
Mask Replay(ppokit::view::XrayRecord const& record, ppokit::view::XrayLayout const& layout,
    ppokit::network::TeamPolicy& actor, Observations& observations, Actions& baseline)
{
    Mask live{};
    for (std::size_t slot = 0; slot < live.size(); ++slot)
    {
        auto const* row = record.Row(layout, slot);
        if ((row[layout.Available] != 0.0F && row[layout.Available] != 1.0F)
            || !std::all_of(row + layout.Observation, row + layout.GaussianMean(), [](float v) { return std::isfinite(v); }))
        {
            throw std::runtime_error("invalid mask, observation or action in X-ray");
        }
        live[slot] = row[layout.Available] == 1.0F;
        constexpr auto enemies = Obs::Team::Offset + static_cast<std::size_t>(Obs::Team::Feature::EnemiesAlive);
        if (live[slot] && row[layout.Observation + enemies] > 0.0F)
        {
            throw std::runtime_error("expected a patrol without opponents");
        }
        std::copy_n(row + layout.Observation, Obs::Size, observations.data() + slot * Obs::Size);
    }
    actor.Act(observations.data(), live.data(), baseline.data());
    for (std::size_t slot = 0; slot < live.size(); ++slot)
    {
        auto const* expected = record.Row(layout, slot) + layout.Action();
        if (live[slot] && !std::equal(expected, expected + Task::Action::Size, baseline.data() + slot * Task::Action::Size))
        {
            throw std::runtime_error("replayed action differs from the X-ray");
        }
    }
    return live;
}

/** @brief Use exactly the pilot's altitude domain and the reward band's lower edge. */
bool LowBelowSlot(float const* row, double low) noexcept
{
    auto const* patrol = row + Patrol::Offset;
    constexpr auto altitude = Obs::Flight::Offset + static_cast<std::size_t>(Obs::Flight::Feature::Altitude);
    return patrol[static_cast<std::size_t>(Feature::Wingman)] == 1.0F
        && patrol[static_cast<std::size_t>(Feature::SlotValid)] == 1.0F
        && patrol[static_cast<std::size_t>(Feature::SlotOffsetUp)] > 0.0F && row[altitude] < low;
}

/** @brief Compare policies on exactly the same observations, including the original live masks. */
struct Sample final
{
    std::array<Probe, 4> probes{{
        {"slot_up", Feature::SlotOffsetUp, 1},
        {"slot_horizontal", Feature::SlotOffsetForward, 2},
        {"track_up", Feature::TrackOffsetUp, 1},
        {"track_horizontal", Feature::TrackOffsetForward, 2}
    }};
    std::size_t decisions = 0;
    std::size_t descent = 0;
    std::size_t referenceDescent = 0;

    /** @brief Change only this wingman's inputs. Every probe starts from its original row. */
    void Observe(std::size_t slot, ppokit::network::TeamPolicy& actor, Observations const& original,
        Mask const& live, double angle, FlightLaws const& laws, MissionControlSettings const& mission)
    {
        ++decisions;
        descent += angle < 0.0;
        for (Probe& probe : probes)
        {
            Observations input = original;
            auto const start = slot * Obs::Size + Patrol::Offset + static_cast<std::size_t>(probe.first);
            std::fill_n(input.data() + start, probe.width, 0.0F);
            Actions changed{};
            actor.Act(input.data(), live.data(), changed.data());
            double const without = ClimbDegrees(changed, slot, laws, mission);
            double const delta = angle - without;
            probe.sum += delta;
            probe.absoluteSum += std::abs(delta);
            probe.lower += delta < 0.0;
            probe.higher += delta > 0.0;
            probe.descentWithout += without < 0.0;
        }
    }

    /** @brief Empty samples have no mean, even for an exactly reproducible flight. */
    Json Report() const
    {
        Json result{{"low_below_slot", decisions}, {"descent_requested", descent},
            {"reference_descent_requested", referenceDescent}};
        for (Probe const& probe : probes)
        {
            result["probes"][probe.name] = {{"original_lower", probe.lower}, {"original_higher", probe.higher},
                {"descent_without", probe.descentWithout},
                {"mean_delta_deg", decisions ? Json(probe.sum / decisions) : Json(nullptr)},
                {"mean_abs_delta_deg", decisions ? Json(probe.absoluteSum / decisions) : Json(nullptr)}};
        }
        return result;
    }
};

/** @brief Reproduce the reference before evaluating any candidate on its trajectory. */
Json Measure(ppokit::view::XrayReader& reader, ppokit::network::TeamPolicy& reference,
    ppokit::network::TeamPolicy& actor, AircraftType const& aircraft, MissionControlSettings const& mission, double minimum)
{
    double const low = ppo::shared::obsnorm::Observe(minimum, aircraft.domains.altitude);
    Sample sample;
    ppokit::view::XrayRecord record;
    Observations original{};
    Actions baseline{};
    Actions proposed{};
    std::size_t episodes = 0;
    for (std::size_t index = 0; index < reader.Records(); ++index)
    {
        reader.Read(index, record);
        if (record.terminal)
        {
            ++episodes;
            continue;
        }
        if (record.step == 0)
        {
            reference.StartEpisode();
            if (&actor != &reference)
            {
                actor.StartEpisode();
            }
        }
        Mask const live = Replay(record, reader.Layout(), reference, original, baseline);
        if (&actor != &reference)
        {
            actor.Act(original.data(), live.data(), proposed.data());
        }
        auto const& actions = &actor == &reference ? baseline : proposed;
        for (std::size_t slot = 0; slot < live.size(); ++slot)
        {
            auto const offset = slot * Obs::Size;
            if (!live[slot] || !LowBelowSlot(original.data() + offset, low))
            {
                continue;
            }
            sample.referenceDescent += ClimbDegrees(baseline, slot, aircraft.laws, mission) < 0.0;
            double const angle = ClimbDegrees(actions, slot, aircraft.laws, mission);
            sample.Observe(slot, actor, original, live, angle, aircraft.laws, mission);
        }
    }
    if (episodes == 0 || !record.terminal)
    {
        throw std::runtime_error("expected a complete patrol X-ray");
    }
    Json result = sample.Report();
    result["reference_sha256"] = reader.Header().policySha256;
    result["episodes"] = episodes;
    result["altitude_below_m"] = minimum;
    return result;
}

/** @brief Refuse a different policy, incompatible layouts, and stateful actors before replay. */
Json Audit(std::filesystem::path const& project, std::filesystem::path const& policy,
    std::filesystem::path const& trace, std::filesystem::path const& candidate)
{
    auto const files = ppokit::schema::LoadProject(project);
    auto const schema = ppokit::schema::LoadTaskSchema(files.Task());
    ppokit::view::XrayReader reader(trace);
    auto const& header = reader.Header();
    auto const& layout = reader.Layout();
    if (!header.verified || header.recurrent || header.taskContract != schema.contract || schema.shapeHash != Task::ShapeHash
        || layout.agents != Task::MaximumAgents || layout.observationSize != Obs::Size
        || layout.actionSize != Task::Action::Size || header.policySha256 != ppokit::artifacts::Sha256OfFile(policy))
    {
        throw std::runtime_error("expected a verified non-recurrent Cloudbreak X-ray matching the policy and task");
    }
    auto const path = ppokit::schema::FindLibrary(files, files.networkLibrary, {});
    auto const library = ppokit::network::NetworkLibrary::Open(path.string(), {}, &schema);
    auto const& info = library->Info();
    if (info.agentCapacity != layout.agents || info.observationSize != layout.observationSize
        || info.actionSize != layout.actionSize)
    {
        throw std::runtime_error("network dimensions differ from the X-ray");
    }
    ppokit::network::TeamPolicy reference(library, files.root, policy);
    std::optional<ppokit::network::TeamPolicy> other;
    if (!candidate.empty())
    {
        other.emplace(library, files.root, candidate);
    }
    Json result = Measure(reader, reference, other ? *other : reference, LoadGameSettings(project).blue.aircraft,
        LoadMissionControlSettings(project), LoadRewardSettings(project).altitudeBand.minimum);
    result["policy_sha256"] = other ? ppokit::artifacts::Sha256OfFile(candidate) : header.policySha256;
    return result;
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc != 4 && argc != 5)
        {
            throw std::runtime_error("usage: cloudbreak_wingman_audit PROJECT POLICY XRAY [CANDIDATE]");
        }
        auto const candidate = argc == 5 ? std::filesystem::absolute(argv[4]) : std::filesystem::path{};
        auto const project = std::filesystem::absolute(argv[1]);
        std::cout << Audit(project, std::filesystem::absolute(argv[2]), argv[3], candidate).dump(2) << '\n';
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
