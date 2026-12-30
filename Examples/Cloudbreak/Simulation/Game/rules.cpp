// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/rules.cpp
 * @brief Implementation of the rules (see rules.hpp for what each one decides).
 */
#include "rules.hpp"

#include <algorithm>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

/** @brief The time limit is reached within this tolerance, in seconds (rounding of the step). */
constexpr double TimeTolerance = 1e-6;

/** @brief Slots of patrol `patrol`: [first, last). */
struct SlotRange final
{
    /** @brief First slot of the patrol. */
    std::size_t first{};
    /** @brief One past its last slot, never beyond the team. */
    std::size_t last{};
};

/** @brief The slots of a patrol of a team, by its patrol size. */
SlotRange SlotsOf(std::size_t patrol, Team const& team) noexcept
{
    return {patrol * team.patrolSize, std::min(team.count, (patrol + 1) * team.patrolSize)};
}

/** @brief Living unit of smallest slot in a patrol, or -1. */
int FirstLiving(Team const& team, std::size_t patrol) noexcept
{
    SlotRange const slots = SlotsOf(patrol, team);
    for (std::size_t slot = slots.first; slot < slots.last; ++slot)
    {
        if (team.units[slot].alive)
        {
            return static_cast<int>(slot);
        }
    }
    return -1;
}

/** @brief Gives the patrol's lead to `slot` (or to nobody), with a lap to start from nothing. */
void SetLeader(Team& team, std::size_t patrol, int slot) noexcept
{
    Patrol& state = team.patrols[patrol];
    state.leader = slot;
    state.lap = LapProgress{};
    state.laps = 0;
    SlotRange const slots = SlotsOf(patrol, team);
    for (std::size_t member = slots.first; member < slots.last; ++member)
    {
        team.units[member].role = static_cast<int>(member) == slot ? Role::Leader : Role::Wingman;
    }
}

/** @brief Whether a slot holds the living leader of its patrol. */
bool IsLivingLeader(Team const& team, std::size_t slot) noexcept
{
    if (slot >= team.count || !team.units[slot].alive)
    {
        return false;
    }
    return team.patrols[team.units[slot].patrol].leader == static_cast<int>(slot);
}

} // namespace

std::size_t LivingCount(Team const& team) noexcept
{
    std::size_t living = 0;
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        if (team.units[slot].alive)
        {
            ++living;
        }
    }
    return living;
}

std::size_t PendingCount(Team const& team) noexcept
{
    std::size_t pending = 0;
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        if (team.units[slot].pending)
        {
            ++pending;
        }
    }
    return pending;
}

std::size_t LostCount(Team const& team) noexcept
{
    std::size_t lost = 0;
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        if (team.units[slot].loss != LossCause::None)
        {
            ++lost;
        }
    }
    return lost;
}

void FormPatrols(Team& team, std::array<Racetrack, MaximumPatrols> const& racetracks,
    std::array<double, MaximumPatrols> const& leaderDraws) noexcept
{
    std::size_t const patrols = (team.count + team.patrolSize - 1) / team.patrolSize;
    for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
    {
        team.patrols[patrol] = Patrol{};
        if (patrol >= patrols)
        {
            continue;
        }
        SlotRange const slots = SlotsOf(patrol, team);
        for (std::size_t slot = slots.first; slot < slots.last; ++slot)
        {
            team.units[slot].patrol = static_cast<std::uint8_t>(patrol);
        }
        team.patrols[patrol].present = true;
        team.patrols[patrol].track = racetracks[patrol];
        std::size_t const members = slots.last - slots.first;
        auto const drawn = static_cast<std::size_t>(leaderDraws[patrol] * static_cast<double>(members));
        SetLeader(team, patrol, static_cast<int>(slots.first + std::min(drawn, members - 1)));
    }
}

void PromoteLeaders(Team& team) noexcept
{
    for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
    {
        Patrol const& state = team.patrols[patrol];
        if (!state.present || state.leader < 0)
        {
            continue;
        }
        if (!team.units[static_cast<std::size_t>(state.leader)].alive)
        {
            SetLeader(team, patrol, FirstLiving(team, patrol));
        }
    }
}

void AdmitArrival(Team& team, std::size_t slot) noexcept
{
    Unit& unit = team.units[slot];
    unit.pending = false;
    unit.present = true;
    unit.alive = true;
    // A patrol whose aircraft were all pending or lost has no leader: the newcomer leads it.
    Patrol const& patrol = team.patrols[unit.patrol];
    if (patrol.present && patrol.leader < 0)
    {
        SetLeader(team, unit.patrol, static_cast<int>(slot));
    }
}

bool HasAssistedGun(GameState const& state, Unit const& unit) noexcept
{
    return state.assistedGuns && unit.redType < 0;
}

bool FireAvailable(GameState const& state, Side side, std::size_t slot) noexcept
{
    Team const& team = state.TeamOf(side);
    if (slot >= team.count || HasAssistedGun(state, team.units[slot]))
    {
        return false;
    }
    return state.TeamOf(shared::world3d::Opponent(side)).count > 0;
}

std::optional<Vec3> WedgePlace(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept
{
    if (slot >= team.count || !team.units[slot].alive)
    {
        return std::nullopt;
    }
    std::size_t const patrol = team.units[slot].patrol;
    int const leader = team.patrols[patrol].leader;
    if (leader < 0 || leader == static_cast<int>(slot))
    {
        return std::nullopt;
    }
    // Rank among the patrol's living wingmen, by slot.
    SlotRange const slots = SlotsOf(patrol, team);
    std::size_t rank = 0;
    for (std::size_t member = slots.first; member < slot; ++member)
    {
        if (team.units[member].alive && static_cast<int>(member) != leader)
        {
            ++rank;
        }
    }
    // Rows of two behind the leader, as BlueDefense's wedge: ranks 0 and 1 hold the first row
    // (left, right), ranks 2 and 3 the second, twice as far back and aside, and so on.
    double const row = static_cast<double>(rank / 2 + 1);
    double const side = (rank % 2 == 0 ? -1.0 : 1.0) * row * settings.wedgeSide;
    double const back = row * settings.wedgeBack;
    shared::aircraft3d::AircraftState const& lead = team.units[static_cast<std::size_t>(leader)].flight;
    // The wedge is level and follows the leader's heading, not its roll or pitch.
    double const cosine = std::cos(lead.attitude.heading);
    double const sine = std::sin(lead.attitude.heading);
    // Heading frame to world: forward = (cos, sin), right = (-sin, cos) in (north, east).
    return Vec3{lead.position.x - back * cosine - side * sine,
        lead.position.y - back * sine + side * cosine, lead.position.z};
}

double HeadingRate(shared::aircraft3d::AircraftState const& flight) noexcept
{
    double const cosinePitch = std::cos(flight.attitude.pitch);
    if (std::abs(cosinePitch) < 1e-3)
    {
        return 0.0;
    }
    double const roll = flight.attitude.roll;
    return (flight.pitchRate * std::sin(roll) + flight.yawRate * std::cos(roll)) / cosinePitch;
}

namespace {

/** @brief The leader of a wingman's patrol, when WedgePlace gives the wingman a place. */
shared::aircraft3d::AircraftState const& LeaderFlight(Team const& team, std::size_t slot) noexcept
{
    return team.units[static_cast<std::size_t>(team.patrols[team.units[slot].patrol].leader)].flight;
}

/** @brief Horizontal offset of a place from its leader, in the leader's heading frame (forward, right). */
struct WedgeOffset final
{
    /** @brief Metres ahead of the leader (negative behind). */
    double forward{};
    /** @brief Metres to the right of the leader (negative to the left). */
    double right{};
};

/** @brief A world place seen in the leader's heading frame (the inverse of WedgePlace's turn). */
WedgeOffset OffsetFromLeader(Vec3 place, shared::aircraft3d::AircraftState const& lead) noexcept
{
    double const cosine = std::cos(lead.attitude.heading);
    double const sine = std::sin(lead.attitude.heading);
    double const north = place.x - lead.position.x;
    double const east = place.y - lead.position.y;
    return {north * cosine + east * sine, -north * sine + east * cosine};
}

} // namespace

std::optional<Vec3> WedgePlaceVelocity(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept
{
    std::optional<Vec3> const place = WedgePlace(team, slot, settings);
    if (!place)
    {
        return std::nullopt;
    }
    shared::aircraft3d::AircraftState const& lead = LeaderFlight(team, slot);
    double const rate = HeadingRate(lead);
    double const north = place->x - lead.position.x;
    double const east = place->y - lead.position.y;
    // The offset turns with the heading: d(offset)/dt = rate * (up x offset) = rate * (-east, north).
    return Vec3{lead.velocity.x - rate * east, lead.velocity.y + rate * north, lead.velocity.z};
}

std::optional<Vec3> AnticipatedWedgePlace(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept
{
    std::optional<Vec3> const place = WedgePlace(team, slot, settings);
    if (!place)
    {
        return std::nullopt;
    }
    shared::aircraft3d::AircraftState const& lead = LeaderFlight(team, slot);
    WedgeOffset const offset = OffsetFromLeader(*place, lead);
    double const heading = lead.attitude.heading;
    double const speed = std::hypot(lead.velocity.x, lead.velocity.y);
    double const rate = HeadingRate(lead);
    // Time the leader takes to fly the look-ahead; a leader nearly at rest keeps the straight carry.
    double const time = speed > 1.0 ? settings.lookahead / speed : 0.0;
    double const turned = rate * time;
    // The leader's displacement in its heading frame: along a circle of radius speed / rate, or straight.
    double forward = settings.lookahead;
    double right = 0.0;
    if (std::abs(turned) > 1e-6)
    {
        double const radius = speed / rate;
        forward = radius * std::sin(turned);
        right = radius * (1.0 - std::cos(turned));
    }
    double const cosine = std::cos(heading);
    double const sine = std::sin(heading);
    Vec3 const leader{lead.position.x + forward * cosine - right * sine, lead.position.y + forward * sine + right * cosine,
        lead.position.z + lead.velocity.z * time};
    // The wedge turned with the leader's new heading, level.
    double const futureCosine = std::cos(heading + turned);
    double const futureSine = std::sin(heading + turned);
    return Vec3{leader.x + offset.forward * futureCosine - offset.right * futureSine,
        leader.y + offset.forward * futureSine + offset.right * futureCosine, leader.z};
}

std::optional<Vec3> PatrolGuidancePoint(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept
{
    if (slot >= team.count || !team.units[slot].alive)
    {
        return std::nullopt;
    }
    Unit const& unit = team.units[slot];
    Patrol const& patrol = team.patrols[unit.patrol];
    if (patrol.leader == static_cast<int>(slot))
    {
        return TrackGuidancePoint(patrol.track, unit.flight.position, settings.lookahead);
    }
    return AnticipatedWedgePlace(team, slot, settings);
}

void LoseUnit(Team& team, std::size_t slot, LossCause cause) noexcept
{
    Unit& unit = team.units[slot];
    if (!unit.alive)
    {
        return;
    }
    unit.alive = false;
    unit.loss = cause;
    unit.events.lost = true;
    ++team.lossesThisStep;
}

void ResolveCollisions(GameState& state, double distance) noexcept
{
    // Pairs are looked at once: first unit before second in (team, slot) order.
    std::array<std::array<bool, TeamCapacity>, 2> collided{};
    for (std::size_t firstTeam = 0; firstTeam < state.teams.size(); ++firstTeam)
    {
        for (std::size_t first = 0; first < state.teams[firstTeam].count; ++first)
        {
            Unit const& firstUnit = state.teams[firstTeam].units[first];
            if (!firstUnit.alive)
            {
                continue;
            }
            for (std::size_t secondTeam = firstTeam; secondTeam < state.teams.size(); ++secondTeam)
            {
                std::size_t const start = secondTeam == firstTeam ? first + 1 : 0;
                for (std::size_t second = start; second < state.teams[secondTeam].count; ++second)
                {
                    Unit const& secondUnit = state.teams[secondTeam].units[second];
                    if (secondUnit.alive
                        && shared::math3d::Distance(firstUnit.flight.position, secondUnit.flight.position) < distance)
                    {
                        collided[firstTeam][first] = true;
                        collided[secondTeam][second] = true;
                    }
                }
            }
        }
    }
    // Losses are applied after every pair was looked at: three aircraft may collide together,
    // and the result does not depend on the order of the slots.
    for (std::size_t team = 0; team < state.teams.size(); ++team)
    {
        for (std::size_t slot = 0; slot < state.teams[team].count; ++slot)
        {
            if (collided[team][slot])
            {
                LoseUnit(state.teams[team], slot, LossCause::Collision);
            }
        }
    }
}

void ResolveArenaLimits(GameState& state) noexcept
{
    for (Team& team : state.teams)
    {
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            Unit const& unit = team.units[slot];
            // The walls stand in the world plane, the floor and the ceiling are altitudes: far
            // from the tangent point the plane passes above the ground (Aircraft3D).
            shared::aircraft3d::AircraftState const& flight = unit.flight;
            Vec3 const measured{flight.position.x, flight.position.y, flight.altitude};
            if (unit.alive && (!flight.finite || !shared::world3d::Contains(state.arena, measured)))
            {
                LoseUnit(team, slot, LossCause::Boundary);
            }
        }
    }
}

void TrackLaps(Team& team, PatrolSettings const& settings) noexcept
{
    for (std::size_t index = 0; index < MaximumPatrols; ++index)
    {
        Patrol& patrol = team.patrols[index];
        if (!patrol.present || patrol.leader < 0)
        {
            continue;
        }
        Unit& leader = team.units[static_cast<std::size_t>(patrol.leader)];
        // One sample per decision step. The wingmen are not looked at: the leader's lap does not
        // depend on the formation or its losses.
        TrackProjection const sample = ProjectOnTrack(patrol.track, leader.flight.position);
        int const crossedBefore = patrol.lap.gatesCrossed;
        bool const completed = AdvanceLap(patrol.lap, patrol.track, sample, settings.lap);
        // The expected gate was crossed when the lap's count grew, or when the lap closed.
        if (completed || patrol.lap.gatesCrossed > crossedBefore)
        {
            ++leader.events.gatesValidated;
        }
        else if (patrol.lap.gatesCrossed < crossedBefore)
        {
            // The lap was broken: the gates validated since it started are given back.
            leader.events.gatesForfeited += crossedBefore;
        }
        if (completed)
        {
            ++patrol.laps;
        }
    }
}

bool PatrolMissionAccomplished(Team const& team, PatrolSettings const& settings) noexcept
{
    bool anyLeader = false;
    for (Patrol const& patrol : team.patrols)
    {
        if (!patrol.present || patrol.leader < 0)
        {
            continue;
        }
        anyLeader = true;
        if (patrol.laps < settings.lapsRequired)
        {
            return false;
        }
    }
    return anyLeader;
}

void DecideOutcome(GameState& state, PatrolSettings const& settings) noexcept
{
    Team const& blue = state.TeamOf(Side::Blue);
    Team const& red = state.TeamOf(Side::Red);
    Objective const& blueObjective = state.objectives[TeamIndex(Side::Blue)];
    Objective const& redObjective = state.objectives[TeamIndex(Side::Red)];
    bool const blueObjectiveLost = blueObjective.present && !shared::world3d::Alive(blueObjective.target);
    bool const redObjectiveLost = redObjective.present && !shared::world3d::Alive(redObjective.target);
    // The order of the tests is the precedence: a loss on the last step beats a win, and a
    // mission accomplished on the last step beats the time limit.
    if (LivingCount(blue) == 0 || blueObjectiveLost)
    {
        // Both teams out at the same step is a defeat: nobody is left to hold the sky.
        state.outcome = Outcome::Defeat;
    }
    else if (state.mission == Mission::Combat && ((LivingCount(red) == 0 && PendingCount(red) == 0) || redObjectiveLost))
    {
        state.outcome = Outcome::Victory;
    }
    else if (state.mission == Mission::Patrol && PatrolMissionAccomplished(blue, settings))
    {
        state.outcome = Outcome::MissionSuccess;
    }
    else if (state.seconds >= state.limitSeconds - TimeTolerance)
    {
        state.outcome = Outcome::TimeLimit;
    }
    else
    {
        state.outcome = Outcome::Running;
    }
}

} // namespace ppo::examples::cloudbreak
