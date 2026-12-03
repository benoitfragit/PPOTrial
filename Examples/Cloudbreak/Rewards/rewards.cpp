/**
 * @file Examples/Cloudbreak/Rewards/rewards.cpp
 * @brief One function per reward channel, and the table that maps task.json to them.
 */
#include "rewards.hpp"

#include "config_reader.hpp"
#include "obsnorm.hpp"
#include "rules.hpp"

#include <algorithm>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

using shared::obsnorm::Centre;
using shared::obsnorm::Excess;

constexpr char RewardsSchema[] = "cloudbreak.rewards/1";

Unit const& UnitOf(GameState const& state, Side side, std::size_t slot) noexcept
{
    return state.TeamOf(side).units[slot];
}

/** @brief Whether the context's unit acted in the step: it was alive before it. */
bool Acted(RewardContext const& context) noexcept
{
    return UnitOf(context.before, context.side, context.slot).alive;
}

/** @brief Whether the context's unit was lost during the step. */
bool LostNow(RewardContext const& context) noexcept
{
    return Acted(context) && !UnitOf(context.after, context.side, context.slot).alive;
}

/** @brief Whether an episode in this state is over for good (not by the time limit). */
bool Terminal(GameState const& state) noexcept
{
    return state.outcome == Outcome::Defeat || state.outcome == Outcome::MissionSuccess;
}

/** @brief How far a value is outside a band, in the band's unit (0 inside). */
double DistanceOutside(double value, shared::obsnorm::Domain band) noexcept
{
    if (value < band.minimum)
    {
        return band.minimum - value;
    }
    if (value > band.maximum)
    {
        return value - band.maximum;
    }
    return 0.0;
}

// ---- Potentials -----------------------------------------------------------------------

/** @brief -min(deviation from the speed and height band, 1). */
double BandPotential(Unit const& unit, RewardSettings const& rewards) noexcept
{
    double const speed = DistanceOutside(unit.flight.airspeed, rewards.airspeedBand) / rewards.airspeedScale;
    double const height = DistanceOutside(unit.flight.position.z, rewards.altitudeBand) / rewards.altitudeScale;
    return -std::min(std::max(speed, height), 1.0);
}

/** @brief Whether the patrol channels apply: the mission has racetracks and the patrol is not engaged. */
bool PatrolChannelsActive(GameState const& state, Patrol const& patrol) noexcept
{
    return state.mission == Mission::Patrol && patrol.mode == PatrolMode::Patrol;
}

/** @brief tolerance / (tolerance + distance to the racetrack), for a leader in patrol mode. */
double PatrolPotential(GameState const& state, Team const& team, std::size_t slot,
    RewardSettings const& rewards) noexcept
{
    Unit const& unit = team.units[slot];
    Patrol const& patrol = team.patrols[unit.patrol];
    if (unit.role != Role::Leader || !PatrolChannelsActive(state, patrol))
    {
        return 0.0;
    }
    double const distance = ProjectOnTrack(patrol.track, unit.flight.position).distance;
    return rewards.patrolTolerance / (rewards.patrolTolerance + distance);
}

/** @brief 1 / (1 + error), error = distance to the wedge place over the scale, for a wingman in patrol mode. */
double FormationPotential(GameState const& state, Team const& team, std::size_t slot, GameSettings const& game,
    RewardSettings const& rewards) noexcept
{
    Unit const& unit = team.units[slot];
    if (!PatrolChannelsActive(state, team.patrols[unit.patrol]))
    {
        return 0.0;
    }
    std::optional<Vec3> const place = WedgePlace(team, slot, game.arena.patrol);
    if (!place)
    {
        return 0.0;
    }
    double const error = shared::math3d::Distance(unit.flight.position, *place) / rewards.formationScale;
    return 1.0 / (1.0 + error);
}

/** @brief gamma Phi(after) - Phi(before) of a potential channel for the context's unit. */
double Shaping(Channel channel, RewardContext const& context) noexcept
{
    double const before =
        ChannelPotential(channel, context.before, context.side, context.slot, context.game, context.rewards);
    double const after =
        ChannelPotential(channel, context.after, context.side, context.slot, context.game, context.rewards);
    return context.rewards.gamma * after - before;
}

// ---- Events ---------------------------------------------------------------------------

/** @brief -1 when the unit is lost by a collision. */
double OwnLoss(RewardContext const& context) noexcept
{
    bool const collided = UnitOf(context.after, context.side, context.slot).loss == LossCause::Collision;
    return LostNow(context) && collided ? -1.0 : 0.0;
}

/** @brief -1 when the unit is lost at a limit of the arena; never together with OwnLoss. */
double OutOfArena(RewardContext const& context) noexcept
{
    bool const boundary = UnitOf(context.after, context.side, context.slot).loss == LossCause::Boundary;
    return LostNow(context) && boundary ? -1.0 : 0.0;
}

/** @brief +1 when the unit, a leader in patrol mode, validated a lap in this step. */
double LapCompleted(RewardContext const& context) noexcept
{
    return UnitOf(context.after, context.side, context.slot).events.lapCompleted ? 1.0 : 0.0;
}

/** @brief +1 for an accomplished mission, -1 for a defeat, to every unit that acted. */
double MissionOutcome(RewardContext const& context) noexcept
{
    if (context.after.outcome == Outcome::MissionSuccess)
    {
        return 1.0;
    }
    if (context.after.outcome == Outcome::Defeat)
    {
        return -1.0;
    }
    return 0.0;
}

/** @brief -1 at the time limit when the stage had a mission and it is not accomplished. */
double Timeout(RewardContext const& context) noexcept
{
    bool const hadMission = context.after.mission != Mission::Fly;
    return context.after.outcome == Outcome::TimeLimit && hadMission ? -1.0 : 0.0;
}

// ---- Running costs --------------------------------------------------------------------

/** @brief -min(largest excess of a flight quantity outside its domain, 1) per second. */
double FlightEnvelope(RewardContext const& context) noexcept
{
    Unit const& unit = UnitOf(context.after, context.side, context.slot);
    if (!unit.alive)
    {
        return 0.0;
    }
    FlightDomains const& domains = context.game.blueAircraft.domains;
    shared::aircraft3d::AircraftState const& flight = unit.flight;
    double const excess = std::max({Excess(Centre(flight.airspeed, domains.airspeed)),
        Excess(Centre(flight.position.z, domains.altitude)), Excess(Centre(flight.angleOfAttack, domains.angleOfAttack)),
        Excess(Centre(flight.sideslip, domains.sideslip)), Excess(Centre(flight.loadFactor, domains.loadFactor)),
        Excess(Centre(flight.rollRate, domains.rollRate)), Excess(Centre(flight.pitchRate, domains.pitchRate)),
        Excess(Centre(flight.yawRate, domains.yawRate))});
    return -std::min(excess, 1.0) * context.game.arena.timing.DecisionStep();
}

/** @brief -min(squared change of the control actions since the previous step, 1) per second. */
double ControlEffort(RewardContext const& context) noexcept
{
    Unit const& unit = UnitOf(context.after, context.side, context.slot);
    double squared = 0.0;
    for (std::size_t axis = 0; axis < ControlActions; ++axis)
    {
        double const change = unit.action[axis] - unit.previousAction[axis];
        squared += change * change;
    }
    return -std::min(squared, 1.0) * context.game.arena.timing.DecisionStep();
}

/**
 * @brief Closest distance two aircraft reach within `horizon` seconds on straight paths.
 * @param offset, closing Position and velocity of the other aircraft relative to the unit.
 */
double ClosestApproach(Vec3 offset, Vec3 closing, double horizon) noexcept
{
    double const speedSquared = shared::math3d::Dot(closing, closing);
    double time = 0.0;
    if (speedSquared > 0.0)
    {
        time = std::clamp(-shared::math3d::Dot(offset, closing) / speedSquared, 0.0, horizon);
    }
    return shared::math3d::Norm(offset + closing * time);
}

/** @brief -risk of coming closer than the minimum to a living teammate within the horizon, per second. */
double Separation(RewardContext const& context) noexcept
{
    Team const& team = context.after.TeamOf(context.side);
    Unit const& unit = team.units[context.slot];
    if (!unit.alive)
    {
        return 0.0;
    }
    double risk = 0.0;
    for (std::size_t other = 0; other < team.count; ++other)
    {
        Unit const& mate = team.units[other];
        if (other == context.slot || !mate.alive)
        {
            continue;
        }
        double const closest = ClosestApproach(mate.flight.position - unit.flight.position,
            mate.flight.velocity - unit.flight.velocity, context.rewards.separationHorizon);
        double const shortfall = (context.rewards.separationMinimum - closest) / context.rewards.separationMinimum;
        risk = std::max(risk, std::clamp(shortfall, 0.0, 1.0));
    }
    return -risk * context.game.arena.timing.DecisionStep();
}

} // namespace

RewardSettings LoadRewardSettings(std::filesystem::path const& project)
{
    std::filesystem::path const file = project / "config" / "rewards.json";
    nlohmann::json const document = ReadJsonFile(file);
    ConfigNode root(document, file.filename().string(), "");
    std::string const schema = root.Text("schema");
    if (schema != RewardsSchema)
    {
        root.Fail("schema", "'" + schema + "' is not '" + RewardsSchema + "'");
    }
    RewardSettings settings{};
    settings.gamma = root.Number("gamma", 0.5, 1.0);
    settings.stepClamp = root.Number("step_clamp", 1.0, 1e6);
    ConfigNode band = root.Object("band");
    settings.airspeedBand = band.Domain("airspeed_mps", 0.0, 1000.0);
    settings.altitudeBand = band.Domain("altitude_m", 0.0, 20000.0);
    settings.airspeedScale = band.Number("airspeed_scale_mps", 1.0, 1000.0);
    settings.altitudeScale = band.Number("altitude_scale_m", 1.0, 20000.0);
    band.Finish();
    settings.patrolTolerance = root.Number("patrol_tolerance_m", 10.0, 100000.0);
    settings.formationScale = root.Number("formation_scale_m", 1.0, 10000.0);
    ConfigNode separation = root.Object("separation");
    settings.separationHorizon = separation.Number("horizon_s", 0.1, 120.0);
    settings.separationMinimum = separation.Number("minimum_m", 1.0, 10000.0);
    separation.Finish();
    root.Finish();
    return settings;
}

double ChannelPotential(Channel channel, GameState const& state, Side side, std::size_t slot,
    GameSettings const& game, RewardSettings const& rewards) noexcept
{
    Team const& team = state.TeamOf(side);
    if (slot >= team.count || !team.units[slot].alive || Terminal(state))
    {
        return 0.0;
    }
    switch (channel)
    {
    case Channel::SpeedAltitudeBand: return BandPotential(team.units[slot], rewards);
    case Channel::PatrolTracking: return PatrolPotential(state, team, slot, rewards);
    case Channel::FormationKeeping: return FormationPotential(state, team, slot, game, rewards);
    default: return 0.0;
    }
}

double ChannelValue(Channel channel, RewardContext const& context) noexcept
{
    if (context.slot >= context.before.TeamOf(context.side).count || !Acted(context))
    {
        return 0.0;
    }
    switch (channel)
    {
    case Channel::OwnLoss: return OwnLoss(context);
    case Channel::OutOfArena: return OutOfArena(context);
    case Channel::FlightEnvelope: return FlightEnvelope(context);
    case Channel::SpeedAltitudeBand:
    case Channel::PatrolTracking:
    case Channel::FormationKeeping: return Shaping(channel, context);
    case Channel::ControlEffort: return ControlEffort(context);
    case Channel::LapCompleted: return LapCompleted(context);
    case Channel::Separation: return Separation(context);
    case Channel::MissionOutcome: return MissionOutcome(context);
    case Channel::Timeout: return Timeout(context);
    // Channels of the combat stages: no signal until their rules exist.
    case Channel::Engagement:
    case Channel::HitDealt:
    case Channel::RedNeutralization:
    case Channel::HitTaken:
    case Channel::FriendlyFire:
    case Channel::ShotCost:
    case Channel::ObjectiveStrike:
    case Channel::ThreatContainment:
    case Channel::ObjectiveSurvival:
    case Channel::RedZoneDepth:
    case Channel::Count: return 0.0;
    }
    return 0.0;
}

ChannelValues AllChannels(RewardContext const& context) noexcept
{
    ChannelValues values{};
    for (std::size_t channel = 0; channel < ChannelCount; ++channel)
    {
        values[channel] = ChannelValue(static_cast<Channel>(channel), context);
    }
    return values;
}

double WeightedReward(ChannelValues const& raw, std::array<double, ChannelCount> const& weights,
    RewardSettings const& rewards) noexcept
{
    double total = 0.0;
    for (std::size_t channel = 0; channel < ChannelCount; ++channel)
    {
        total += weights[channel] * raw[channel];
    }
    return std::clamp(total, -rewards.stepClamp, rewards.stepClamp);
}

} // namespace ppo::examples::cloudbreak
