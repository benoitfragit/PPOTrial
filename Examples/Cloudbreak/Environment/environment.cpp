/**
 * @file Examples/Cloudbreak/Environment/environment.cpp
 * @brief The Cloudbreak environment DLL for ppokit-run: the only place that assembles the
 *        game, the observation, the rewards and the adaptation to PPOKit.
 * @details Rows follow the candidate's slots. It plays Blue except in the return leg of
 * a paired evaluation, where the candidate plays Red and the frozen team plays Blue.
 *
 * - Reds: scripted pilots, or in a self-play stage (payload "opponent": "frozen") a frozen
 *   policy of the learned team (its goals flown by the camp's pilot, as the Blues' are): the
 *   project's BEST, else its initial transfer opponent or LATEST when the stage
 *   is applied. The opponent only changes when ppokit-run applies a stage, which it does for
 *   all the environments at the same update and between two episodes. A training episode of
 *   a self-play stage meets the frozen opponent (the scripted Reds come back with the
 *   rehearsed stages); an evaluation pairs both camps on the same initial world,
 *   then plays the scripted Reds. A self-play stage without any policy file plays its scripted Reds.
 *
 * - Stages: ppokit-run owns the curriculum; the environment applies the payload it is given
 *   (apply_curriculum_stage) between two episodes. Without one it plays the default stage of
 *   config/arena.json.
 * - Episode ends: a defeat, an accomplished mission and the time limit terminate the team's
 *   episode. The copilots see the clock and are paid Timeout at the limit: nothing follows it,
 *   so the learner bootstraps no value there.
 * - Copilot and pilot: a row's action is a copilot's decision (goal and missile launch;
 *   MissionControl/mission_control.hpp). It is flown for config/mission_control.json
 *   "pilot_steps" steps of the game by the camp's pilot (FlightControl/goal_pilot.hpp: the
 *   reference flight laws, or a frozen neural pilot), never trained here.
 * - Rewards: each channel is a function of the state before a step of the game and the state
 *   after it (Rewards/rewards.hpp); a Blue receives them for a step when it acted in it. The
 *   channels are reported weighted; each step's total is bounded by config/rewards.json, and
 *   the steps of a decision are summed with the discount of one step of the game.
 * - Determinism: one random generator per environment, seeded by ppokit-run; an evaluation
 *   episode draws from a generator made of its seed and its place in the campaign, so the
 *   same arguments give the same episode. The training state (stage and generator) is saved
 *   with each checkpoint and restored with it.
 * - World: the rows of task.json "world" show the scene to the observers (the Visualiseur);
 *   the learner never reads them. Their layout is World/world_ports.hpp.
 * - Parallel collection: environments share no state a reset or a step changes.
 */
#include "cloudbreak_layout.hpp"
#include "config_reader.hpp"
#include "frozen_policy_pilot.hpp"
#include "game.hpp"
#include "goal_pilot.hpp"
#include "mission_control.hpp"
#include "observation.hpp"
#include "paired_duels.hpp"
#include "patrol_metrics.hpp"
#include "rewards.hpp"
#include "rules.hpp"
#include "scripted_pilot.hpp"
#include "world_ports.hpp"
#include "world_writer.hpp"

#include "ppokit/environment/sdk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using namespace ppo::examples::cloudbreak;
using Layout = task::TaskLayout;

/** @brief Episode metrics, in the order of task.json "metrics". */
enum class Metric : std::size_t
{
    Success,
    Victory,
    Draw,
    Defeat,
    FlightHeld,
    ScriptedSuccess,
    Duel,
    SelfplayGeneration,
    SelfplayStageGeneration,
    BlueSurvival,
    RedNeutralization,
    HitsDealt,
    HitsTaken,
    ObjectiveSurvived,
    EnemyObjectiveDestroyed,
    LossesShot,
    LossesCollision,
    LossesZone,
    LossesBoundary,
    Laps,
    BlueCount,
    RedCount,
    RedType,
    Missiles,
    MissileHits,
    DuelProbability,
    CandidateRed,
    BoundaryFloor,
    BoundaryCeiling,
    BoundaryWall,
    BoundaryInvalid,
    BoundaryLeader,
    PatrolIntact,
    WingmanDecisions,
    WingmanDistance,
    WingmanNearSlot,
    WingmanLowBelowSlot,
    WingmanDescentRequested,
    WingmanDescending,
    Count
};

constexpr std::size_t Agents = MaximumBlues;
constexpr std::size_t ObservationValues = Layout::Observation::Size;
constexpr std::size_t ActionValues = Layout::Action::Size;
constexpr std::size_t Channels = Layout::Reward::Count;
constexpr std::size_t WorldValues = world::RowValues;
constexpr char TrainingStateSchema[] = "cloudbreak.training_state/2";
/** @brief Score of a match against the frozen opponent: a win, a draw, a loss. */
constexpr double DuelWin = 1.0;
constexpr double DuelDraw = 0.5;
constexpr double DuelLoss = 0.0;
/** @brief Multiplier that spreads an evaluation seed before its episode index is added. */
constexpr std::uint32_t EvaluationSeedSpread = 0x9e3779b9U;

static_assert(Layout::MaximumAgents == Agents, "task.json agents.max is the largest blue team");

class CloudbreakEnvironment final
{
public:
    static constexpr std::size_t Agents = ::Agents;
    static constexpr std::size_t MetricCount = static_cast<std::size_t>(Metric::Count);
    static constexpr bool ParallelInstances = true;

    /**
     * @param project Cloudbreak project folder (config/, aircraft/).
     * @param seed Seed of the training episodes of this environment.
     */
    CloudbreakEnvironment(std::filesystem::path const& project, std::uint64_t seed)
        : settings_(std::make_shared<GameSettings const>(LoadGameSettings(project))),
          mission_(LoadMissionControlSettings(project)),
          game_(settings_, CLOUDBREAK_JSBSIM_DATA_ROOT),
          observer_(settings_),
          pilot_(settings_, mission_.pilot, CLOUDBREAK_PROGRAM_REGISTRY),
          redPilot_(settings_),
          frozenPilot_(project, CLOUDBREAK_PROGRAM_REGISTRY),
          scriptedReds_(redPilot_),
          frozenOpponent_(frozenPilot_, pilot_, observer_, mission_, campaign_),
          shotCounter_(episode_, campaign_),
          rewards_(LoadRewardSettings(project)),
          seed_(static_cast<std::uint32_t>(seed)),
          random_(seed_),
          weights_(Layout::Reward::DefaultWeights)
    {
        RequireLearnerDiscount(project, CopilotDiscount(rewards_, mission_),
            "config/rewards.json gamma to the power of config/mission_control.json pilot_steps");
    }

    void Reset(float* observations, std::uint8_t* available, float* world)
    {
        campaign_ = PairedDuels{};
        measuringPatrol_ = false;
        StartEpisode(random_, frozenPilot_.Loaded());
        WriteTeam(observations, available, world);
    }

    /** @brief Pair the self-play legs within one campaign. Scripted stages retain the original draws. */
    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observations,
        std::uint8_t* available, float* world)
    {
        std::uint32_t draw = seed * EvaluationSeedSpread + episode;
        if (frozenPilot_.Loaded())
        {
            campaign_.Start(episode, episodes, draw);
            draw = campaign_.Draw();
        }
        else
        {
            campaign_ = PairedDuels{};
        }
        std::mt19937 random(draw);
        measuringPatrol_ = game_.Stage().mission == Mission::Patrol;
        StartEpisode(random, campaign_.Duel());
        WriteTeam(observations, available, world);
    }

    ppokit::runtime::StepEnd Step(float const* actions, float* observations, std::uint8_t* available, float* world,
        double* rewards, double* rewardChannels)
    {
        // The state of the decision: every copilot decides on it, the Reds' too.
        before_ = game_.State();
        TeamCommands commands{};
        ReadCommands(actions, before_, CandidateSide(), *settings_, mission_, commands);
        if (measuringPatrol_)
        {
            episode_.patrol.Observe(before_, commands, settings_->arena.patrol, rewards_);
        }
        OpponentPilot& opponent = before_.frozenOpponent ? static_cast<OpponentPilot&>(frozenOpponent_) : scriptedReds_;
        FlyMacroStep(game_, commands, pilot_, opponent, &shotCounter_, mission_, rewards_, weights_,
            stepBefore_, macro_, CandidateSide());
        if (game_.State().outcome != Outcome::Running && campaign_.Active())
        {
            campaign_.Finish(DuelScore());
        }
        WriteRewards(rewards, rewardChannels);
        WriteTeam(observations, available, world);
        switch (game_.State().outcome)
        {
        case Outcome::Running: return ppokit::runtime::StepEnd::Running;
        // The copilots see the clock and are paid Timeout at the limit: the limit is an end of
        // the mission like the others, with nothing after it. Reported as a truncation, the
        // critic would be asked the value of a state it never trains on (no time left), and
        // would chain its own estimate to the penalty update after update, without bound.
        case Outcome::TimeLimit:
        case Outcome::Defeat:
        case Outcome::Victory:
        case Outcome::MissionSuccess: return ppokit::runtime::StepEnd::Terminated;
        }
        return ppokit::runtime::StepEnd::Running;
    }

    /** @brief Candidate-relative metrics. The historical blue/red keys mean candidate/opponent. */
    void EpisodeMetrics(double* metrics) const
    {
        GameState const& state = game_.State();
        Team const& controlled = state.TeamOf(CandidateSide());
        Team const& rival = state.TeamOf(OpponentSide());
        std::fill(metrics, metrics + MetricCount, std::numeric_limits<double>::quiet_NaN());
        auto const set = [metrics](Metric metric, double value) { metrics[static_cast<std::size_t>(metric)] = value; };
        std::size_t const living = LivingCount(controlled);
        bool const flightHeld = living == controlled.count;
        double const score = DuelScore();
        bool const won = score == DuelWin;
        bool const success = state.mission == Mission::Fly ? flightHeld : won;
        set(Metric::Success, success ? 1.0 : 0.0);
        if (state.mission == Mission::Patrol)
        {
            set(Metric::PatrolIntact, PatrolCompletedIntact(state) ? 1.0 : 0.0);
            PatrolMetrics const& patrol = episode_.patrol;
            if (measuringPatrol_ && patrol.decisions != 0)
            {
                double const samples = static_cast<double>(patrol.decisions);
                set(Metric::WingmanDecisions, samples);
                set(Metric::WingmanDistance, patrol.distanceSum / samples);
                set(Metric::WingmanNearSlot, static_cast<double>(patrol.nearSlot) / samples);
                set(Metric::WingmanLowBelowSlot, static_cast<double>(patrol.lowBelowSlot));
                set(Metric::WingmanDescentRequested, static_cast<double>(patrol.descentRequested));
                set(Metric::WingmanDescending, static_cast<double>(patrol.descending));
            }
        }
        set(Metric::Victory, won ? 1.0 : 0.0);
        set(Metric::Draw, state.outcome == Outcome::TimeLimit ? 1.0 : 0.0);
        set(Metric::Defeat, score == DuelLoss ? 1.0 : 0.0);
        set(Metric::CandidateRed, campaign_.ReturnLeg() ? 1.0 : 0.0);
        set(Metric::FlightHeld, flightHeld ? 1.0 : 0.0);
        // One suite holds the gates of every stage. Outside self-play the duel's gate holds
        // and the generation is 0; in a self-play stage a match counts for the gate of its
        // kind of Reds only, and the generation is the opponent's, plus 1.
        bool const selfplay = game_.Stage().frozenOpponent;
        if (!state.frozenOpponent)
        {
            set(Metric::ScriptedSuccess, success ? 1.0 : 0.0);
        }
        if (state.frozenOpponent)
        {
            set(Metric::Duel, score);
        }
        else if (!selfplay)
        {
            set(Metric::Duel, DuelWin);
        }
        // The probability is one campaign statistic. All preceding episodes leave it NaN.
        if (!selfplay)
        {
            set(Metric::DuelProbability, 0.0);
        }
        else if (campaign_.Last())
        {
            set(Metric::DuelProbability, campaign_.Probability());
        }
        set(Metric::SelfplayGeneration, selfplay ? static_cast<double>(OpponentGeneration() + 1) : 0.0);
        set(Metric::SelfplayStageGeneration, selfplay ? static_cast<double>(OpponentGeneration() - StageStartGeneration()) : 0.0);
        set(Metric::BlueSurvival, static_cast<double>(living) / static_cast<double>(controlled.count));
        double shot = 0.0;
        double zone = 0.0;
        double collisions = 0.0;
        double floors = 0.0;
        double ceilings = 0.0;
        double walls = 0.0;
        double invalid = 0.0;
        double leaders = 0.0;
        double laps = 0.0;
        for (std::size_t slot = 0; slot < controlled.count; ++slot)
        {
            shot += controlled.units[slot].loss == LossCause::Shot ? 1.0 : 0.0;
            zone += controlled.units[slot].loss == LossCause::Zone ? 1.0 : 0.0;
            collisions += controlled.units[slot].loss == LossCause::Collision ? 1.0 : 0.0;
            Unit const& unit = controlled.units[slot];
            if (unit.loss == LossCause::Boundary)
            {
                // Classify once, even at a corner. The last flight state is frozen after loss.
                leaders += unit.roleAtLoss == Role::Leader ? 1.0 : 0.0;
                if (!unit.flight.finite)
                {
                    ++invalid;
                }
                else if (unit.flight.altitude < state.arena.floor)
                {
                    ++floors;
                }
                else if (unit.flight.altitude > state.arena.ceiling)
                {
                    ++ceilings;
                }
                else
                {
                    ++walls;
                }
            }
        }
        for (Patrol const& patrol : controlled.patrols)
        {
            laps += patrol.laps;
        }
        set(Metric::LossesCollision, collisions);
        set(Metric::LossesBoundary, floors + ceilings + walls + invalid);
        set(Metric::BoundaryFloor, floors);
        set(Metric::BoundaryCeiling, ceilings);
        set(Metric::BoundaryWall, walls);
        set(Metric::BoundaryInvalid, invalid);
        set(Metric::BoundaryLeader, leaders);
        if (state.zoneCount > 0)
        {
            set(Metric::LossesZone, zone);
        }
        Objective const& mine = state.objectives[TeamIndex(CandidateSide())];
        if (mine.present)
        {
            set(Metric::ObjectiveSurvived, ppo::shared::world3d::Alive(mine.target) ? 1.0 : 0.0);
        }
        Objective const& theirs = state.objectives[TeamIndex(OpponentSide())];
        if (theirs.present)
        {
            set(Metric::EnemyObjectiveDestroyed, ppo::shared::world3d::Alive(theirs.target) ? 0.0 : 1.0);
        }
        set(Metric::Laps, laps);
        set(Metric::BlueCount, static_cast<double>(controlled.count));
        set(Metric::RedCount, static_cast<double>(rival.count));
        if (rival.count > 0)
        {
            // What only exists against Reds: the fight's counts, and who the Reds were.
            // The Reds lost, not those missing: a Red still pending was not neutralized.
            set(Metric::RedNeutralization, static_cast<double>(LostCount(rival)) / static_cast<double>(rival.count));
            set(Metric::HitsDealt, static_cast<double>(episode_.hitsDealt));
            set(Metric::HitsTaken, static_cast<double>(episode_.hitsTaken));
            set(Metric::LossesShot, shot);
            set(Metric::Missiles, static_cast<double>(episode_.missiles));
            set(Metric::MissileHits, static_cast<double>(episode_.missileHits));
            // The type of the Reds when they all share it; a mix has no single type.
            bool sameType = true;
            for (std::size_t slot = 1; slot < rival.count; ++slot)
            {
                sameType = sameType && rival.units[slot].redType == rival.units[0].redType;
            }
            // The Reds of a frozen opponent fly the learned team's aircraft: they have no red type.
            if (sameType && rival.units[0].redType >= 0)
            {
                set(Metric::RedType, static_cast<double>(rival.units[0].redType));
            }
        }
    }

    void SetWeights(double const* weights)
    {
        for (std::size_t channel = 0; channel < Channels; ++channel)
        {
            if (!std::isfinite(weights[channel]))
            {
                throw std::invalid_argument("reward weights must be finite numbers");
            }
        }
        std::copy(weights, weights + Channels, weights_.begin());
    }

    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

    /** @brief Applies the payload of a stage of curriculum.json; the next call is a reset. */
    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        game_.Configure(ParseStage(name, payload));
        ChooseOpponent();
    }

    /**
     * @brief The stage, the generator of the training episodes and the self-play state, for
     *        the run's checkpoint: the fingerprint of the frozen opponent (SHA-256, null
     *        without one), whether it is a BEST, its generation, and the generation each
     *        self-play stage started at.
     */
    std::string TrainingState() const
    {
        std::ostringstream random;
        random << random_;
        FrozenOpponent const& opponent = frozenPilot_.Opponent();
        nlohmann::json state{{"schema", TrainingStateSchema}, {"stage", game_.Stage().name},
            {"payload", StagePayload(game_.Stage())}, {"random", random.str()},
            {"opponent", nullptr}, {"stage_start_generations", stageStartGenerations_},
            {"pilot", PilotIdentity()}};
        if (frozenPilot_.Loaded())
        {
            state["opponent"] = {{"sha256", opponent.digest}, {"best", opponent.best}, {"generation", opponent.generation}};
        }
        return state.dump();
    }

    /** @brief Restores a state written by TrainingState; the empty state is a run that starts afresh. */
    void RestoreTrainingState(std::string const& text)
    {
        if (text.empty())
        {
            random_.seed(seed_);
            stageStartGenerations_.clear();
            game_.Configure(ParseStage("default_stage", settings_->arena.defaultStage));
            ChooseOpponent();
            return;
        }
        nlohmann::json const state = nlohmann::json::parse(text);
        if (state.value("schema", std::string()) != TrainingStateSchema)
        {
            throw std::runtime_error("Cloudbreak: the training state is not a " + std::string(TrainingStateSchema));
        }
        // A copilot is the copilot of the pilot it learned with.
        RequireTrainedPilot(state.value("pilot", std::string()), PilotIdentity(), mission_.pilot.replaces);
        std::istringstream random(state.at("random").get<std::string>());
        random >> random_;
        if (random.fail())
        {
            throw std::runtime_error("Cloudbreak: the training state holds no valid random generator");
        }
        stageStartGenerations_ = state.at("stage_start_generations").get<std::map<std::string, int>>();
        game_.Configure(ParseStage(state.at("stage").get<std::string>(), state.at("payload").get<std::string>()));
        // The opponent is chosen again from the project's files: the saved fingerprint tells
        // who it was, the files tell who it is.
        ChooseOpponent();
    }

private:
    Side CandidateSide() const noexcept { return campaign_.ReturnLeg() ? Side::Red : Side::Blue; }
    Side OpponentSide() const noexcept { return campaign_.ReturnLeg() ? Side::Blue : Side::Red; }

    /** @brief Outcomes are always stored from Blue's point of view, including simultaneous losses. */
    double DuelScore() const noexcept
    {
        Outcome const result = game_.State().outcome;
        if (result == Outcome::TimeLimit)
        {
            return DuelDraw;
        }
        bool const blueWon = result == Outcome::Victory || result == Outcome::MissionSuccess;
        return blueWon != campaign_.ReturnLeg() ? DuelWin : DuelLoss;
    }

    /** @brief The pilot that flies the goals: "reference", or the SHA-256 of the neural pilot's policy. */
    std::string PilotIdentity() const { return pilot_.Neural() ? pilot_.Digest() : std::string(ReferencePilotName); }

    /** @brief Per-episode measurements, cleared at every reset. */
    struct EpisodeCounts final
    {
        PatrolMetrics patrol{};
        int hitsDealt = 0;
        int hitsTaken = 0;
        /** @brief Missiles launched, and enemies they destroyed. */
        int missiles = 0;
        int missileHits = 0;
    };

    /** @brief The scripted Reds decide at every step of the game, as they always did. */
    class ScriptedReds final : public OpponentPilot
    {
    public:
        explicit ScriptedReds(ScriptedPilot& pilot) noexcept : pilot_(pilot) {}
        void Command(GameState const& state, int /*substep*/, TeamCommands& commands) override
        {
            pilot_.Decide(state, Side::Red, commands);
        }

    private:
        ScriptedPilot& pilot_;
    };

    /**
     * @brief The frozen opponent is a copilot of the learned team: it decides at the first step
     *        of a decision, and the camp's pilot flies its goals at every step.
     */
    class FrozenTeam final : public OpponentPilot
    {
    public:
        FrozenTeam(FrozenPolicyPilot& policy, GoalPilot& pilot, Observer const& observer,
            MissionControlSettings const& mission, PairedDuels const& campaign) noexcept
            : policy_(policy), pilot_(pilot), observer_(observer), mission_(mission), campaign_(campaign)
        {
        }
        void Command(GameState const& state, int substep, TeamCommands& commands) override
        {
            Side const side = campaign_.ReturnLeg() ? Side::Blue : Side::Red;
            if (substep == 0)
            {
                held_ = TeamCommands{};
                policy_.Decide(state, side, observer_, mission_, held_);
            }
            pilot_.Fly(state, side, held_);
            commands = held_;
        }

    private:
        FrozenPolicyPilot& policy_;
        GoalPilot& pilot_;
        Observer const& observer_;
        MissionControlSettings const& mission_;
        PairedDuels const& campaign_;
        /** @brief The commands of the current decision. */
        TeamCommands held_{};
    };

    /** @brief Adds each step's launches and hits of the candidate to the episode's counts. */
    class ShotCounter final : public StepWatcher
    {
    public:
        ShotCounter(EpisodeCounts& counts, PairedDuels const& campaign) noexcept : counts_(counts), campaign_(campaign) {}
        void Stepped(GameState const& state) override
        {
            Team const& controlled = state.TeamOf(campaign_.ReturnLeg() ? Side::Red : Side::Blue);
            for (std::size_t slot = 0; slot < controlled.count; ++slot)
            {
                UnitStepEvents const& events = controlled.units[slot].events;
                counts_.hitsDealt += events.hitsDealt;
                counts_.hitsTaken += events.hitsTaken;
                counts_.missiles += events.launched ? 1 : 0;
                counts_.missileHits += events.missileHits;
            }
        }

    private:
        EpisodeCounts& counts_;
        PairedDuels const& campaign_;
    };

    /**
     * @brief Takes the frozen opponent of a self-play stage from the project's files, and
     *        notes the generation the stage starts at the first time it is applied.
     */
    void ChooseOpponent()
    {
        if (!game_.Stage().frozenOpponent)
        {
            frozenPilot_.Unload();
            return;
        }
        (void)frozenPilot_.Adopt();
        stageStartGenerations_.emplace(game_.Stage().name, OpponentGeneration());
    }

    /** @brief Generation of the frozen opponent: the one its promotion recorded, 0 for any other. */
    int OpponentGeneration() const noexcept { return frozenPilot_.Opponent().generation; }

    /** @brief Generation of the opponent when the current self-play stage was first applied. */
    int StageStartGeneration() const
    {
        auto const found = stageStartGenerations_.find(game_.Stage().name);
        return found == stageStartGenerations_.end() ? OpponentGeneration() : found->second;
    }

    /**
     * @brief Starts an episode of the game and of the pilots of its Reds, with the same generator.
     * @param frozenReds The frozen opponent flies the Reds; else the scripted pilots do.
     */
    void StartEpisode(std::mt19937& random, bool frozenReds)
    {
        game_.Reset(random, frozenReds);
        if (frozenReds)
        {
            frozenPilot_.StartEpisode();
        }
        else
        {
            redPilot_.Reset(game_.State(), Side::Red, random);
        }
        episode_ = EpisodeCounts{};
    }

    /** @brief Each controlled row's reward and weighted channels for the decision just flown. */
    void WriteRewards(double* rewards, double* rewardChannels) const noexcept
    {
        std::fill(rewards, rewards + Agents, 0.0);
        std::fill(rewardChannels, rewardChannels + Agents * Channels, 0.0);
        std::size_t const agents = before_.TeamOf(CandidateSide()).count;
        for (std::size_t slot = 0; slot < agents; ++slot)
        {
            rewards[slot] = macro_.reward[slot];
            std::copy(macro_.channels[slot].begin(), macro_.channels[slot].end(), rewardChannels + slot * Channels);
        }
    }

    /** @brief Observations and availability of the controlled rows, and the world rows for the observers. */
    void WriteTeam(float* observations, std::uint8_t* available, float* world) const noexcept
    {
        GameState const& state = game_.State();
        Team const& controlled = state.TeamOf(CandidateSide());
        for (std::size_t slot = 0; slot < Agents; ++slot)
        {
            observer_.Observe(state, CandidateSide(), slot, observations + slot * ObservationValues);
            available[slot] = slot < controlled.count && controlled.units[slot].alive ? 1 : 0;
        }
        if (world != nullptr)
        {
            WriteWorldRows(state, observer_, settings_->arena.lidar.lidar, world);
        }
    }

    std::shared_ptr<GameSettings const> settings_;
    MissionControlSettings mission_;
    Game game_;
    Observer observer_;
    /** @brief The pilot of the copilots' goals, the Blues' and a frozen opponent's. */
    GoalPilot pilot_;
    /** @brief The scripted pilots of this environment's Reds. */
    ScriptedPilot redPilot_;
    /** @brief The frozen opponent of a self-play stage; not loaded outside one. */
    FrozenPolicyPilot frozenPilot_;
    PairedDuels campaign_{};
    EpisodeCounts episode_{};
    bool measuringPatrol_ = false;
    ScriptedReds scriptedReds_;
    FrozenTeam frozenOpponent_;
    ShotCounter shotCounter_;
    /** @brief For each self-play stage applied so far, the opponent's generation at its start. */
    std::map<std::string, int> stageStartGenerations_;
    RewardSettings rewards_;
    /** @brief State of the decision in progress, and before the step of the game in progress. */
    GameState before_{};
    GameState stepBefore_{};
    /** @brief Rewards of the decision in progress. */
    MacroStepRewards macro_{};
    std::uint32_t seed_;
    /** @brief Generator of the training episodes; an evaluation episode uses its own. */
    std::mt19937 random_;
    std::array<double, Channels> weights_;
};

} // namespace

PPOKIT_ENVIRONMENT(CloudbreakEnvironment, "cloudbreak", ObservationValues, ActionValues, Channels, WorldValues)
