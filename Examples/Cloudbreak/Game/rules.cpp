/**
 * @file Examples/Cloudbreak/Game/rules.cpp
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
    std::size_t first{};
    std::size_t last{};
};

SlotRange SlotsOf(std::size_t patrol, std::size_t count) noexcept
{
    return {patrol * PatrolSize, std::min(count, (patrol + 1) * PatrolSize)};
}

/** @brief Living unit of smallest slot in a patrol, or -1. */
int FirstLiving(Team const& team, std::size_t patrol) noexcept
{
    SlotRange const slots = SlotsOf(patrol, team.count);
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
    SlotRange const slots = SlotsOf(patrol, team.count);
    for (std::size_t member = slots.first; member < slots.last; ++member)
    {
        team.units[member].role = static_cast<int>(member) == slot ? Role::Leader : Role::Wingman;
    }
}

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

void FormPatrols(Team& team, Side side, shared::world3d::Arena const& arena, PatrolSettings const& settings,
    std::array<double, MaximumPatrols> const& leaderDraws) noexcept
{
    std::size_t const patrols = PatrolCount(team.count);
    for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
    {
        team.patrols[patrol] = Patrol{};
        if (patrol >= patrols)
        {
            continue;
        }
        SlotRange const slots = SlotsOf(patrol, team.count);
        for (std::size_t slot = slots.first; slot < slots.last; ++slot)
        {
            team.units[slot].patrol = static_cast<std::uint8_t>(patrol);
        }
        team.patrols[patrol].present = true;
        team.patrols[patrol].track = MakeRacetrack(settings, arena, side, patrol);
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
    // Rank among the patrol's living wingmen: the first holds the left place, the second the right.
    SlotRange const slots = SlotsOf(patrol, team.count);
    std::size_t rank = 0;
    for (std::size_t member = slots.first; member < slot; ++member)
    {
        if (team.units[member].alive && static_cast<int>(member) != leader)
        {
            ++rank;
        }
    }
    double const side = rank == 0 ? -settings.wedgeSide : settings.wedgeSide;
    shared::aircraft3d::AircraftState const& lead = team.units[static_cast<std::size_t>(leader)].flight;
    // The wedge is level and follows the leader's heading, not its roll or pitch.
    double const cosine = std::cos(lead.attitude.heading);
    double const sine = std::sin(lead.attitude.heading);
    return Vec3{lead.position.x - settings.wedgeBack * cosine - side * sine,
        lead.position.y - settings.wedgeBack * sine + side * cosine, lead.position.z};
}

Vec3 PatrolCourse(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept
{
    if (slot >= team.count || !team.units[slot].alive)
    {
        return Vec3{};
    }
    Unit const& unit = team.units[slot];
    Patrol const& patrol = team.patrols[unit.patrol];
    if (unit.role == Role::Leader)
    {
        TrackProjection const projection = ProjectOnTrack(patrol.track, unit.flight.position);
        return PointOnTrack(patrol.track, projection.arc + settings.lookahead) - unit.flight.position;
    }
    std::optional<Vec3> const place = WedgePlace(team, slot, settings);
    if (!place)
    {
        return Vec3{};
    }
    double const heading = team.units[static_cast<std::size_t>(patrol.leader)].flight.attitude.heading;
    Vec3 const ahead{std::cos(heading), std::sin(heading), 0.0};
    return *place + ahead * settings.lookahead - unit.flight.position;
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
    // Losses are applied after every pair was looked at: three aircraft may collide together.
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
            if (unit.alive && (!unit.flight.finite || !shared::world3d::Contains(state.arena, unit.flight.position)))
            {
                LoseUnit(team, slot, LossCause::Boundary);
            }
        }
    }
}

ArenaLimit LimitLeft(shared::world3d::Arena const& arena, Unit const& unit) noexcept
{
    double const height = unit.flight.position.z;
    if (height <= arena.floor)
    {
        return ArenaLimit::Floor;
    }
    return height >= arena.ceiling ? ArenaLimit::Ceiling : ArenaLimit::Wall;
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

void RecordPatrolFlight(Team const& team, PatrolSettings const& settings, PatrolFlight& flight) noexcept
{
    for (Patrol const& patrol : team.patrols)
    {
        if (!patrol.present || patrol.leader < 0)
        {
            continue;
        }
        Unit const& leader = team.units[static_cast<std::size_t>(patrol.leader)];
        TrackProjection const sample = ProjectOnTrack(patrol.track, leader.flight.position);
        ++flight.steps;
        flight.corridorSteps += sample.distance <= settings.lap.corridorHalfWidth ? 1 : 0;
        flight.gatesValidated += leader.events.gatesValidated;
        flight.gatesForfeited += leader.events.gatesForfeited;
        flight.distanceSum += sample.distance;
        flight.distanceMaximum = std::max(flight.distanceMaximum, sample.distance);
        flight.heightSum += leader.flight.position.z - patrol.track.center.z;
    }
}

void DecideOutcome(GameState& state, PatrolSettings const& settings) noexcept
{
    Team const& blue = state.TeamOf(Side::Blue);
    Team const& red = state.TeamOf(Side::Red);
    Objective const& blueObjective = state.objectives[TeamIndex(Side::Blue)];
    Objective const& redObjective = state.objectives[TeamIndex(Side::Red)];
    bool const blueObjectiveLost = blueObjective.present && !shared::world3d::Alive(blueObjective.target);
    bool const redObjectiveLost = redObjective.present && !shared::world3d::Alive(redObjective.target);
    if (LivingCount(blue) == 0 || blueObjectiveLost)
    {
        // Both teams out at the same step is a defeat: nobody is left to hold the sky.
        state.outcome = Outcome::Defeat;
    }
    else if (state.mission == Mission::Combat && (LivingCount(red) == 0 || redObjectiveLost))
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
