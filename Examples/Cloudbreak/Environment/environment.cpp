/**
 * @file Examples/Cloudbreak/Environment/environment.cpp
 * @brief The Cloudbreak environment DLL for ppokit-run: the only place that assembles the
 *        game, the observation, the rewards and the adaptation to PPOKit.
 * @details Rows of agents are the blue slots 0..8; the first `blue` of the stage are the
 * episode's Blues, and a lost Blue stops being available until the episode ends. The Reds
 * live in the environment: they are not PPOKit agents.
 *
 * - Reds: scripted pilots, or in a self-play stage (payload "opponent": "frozen") a frozen
 *   policy of the learned team (its goals flown by the camp's pilot, as the Blues' are): the
 *   project's BEST, else its LATEST as it is when the stage
 *   is applied. The opponent only changes when ppokit-run applies a stage, which it does for
 *   all the environments at the same update and between two episodes. A training episode of
 *   a self-play stage meets the frozen opponent (the scripted Reds come back with the
 *   rehearsed stages); an evaluation alternates frozen and scripted matches, so one suite
 *   holds both gates. A self-play stage without any policy file plays its scripted Reds.
 *
 * - Stages: ppokit-run owns the curriculum; the environment applies the payload it is given
 *   (apply_curriculum_stage) between two episodes. Without one it plays the default stage of
 *   config/arena.json.
 * - Episode ends: a defeat, an accomplished mission and the time limit terminate the team's
 *   episode. The copilots see the clock and are paid Timeout at the limit: nothing follows it,
 *   so the learner bootstraps no value there.
 * - Copilot and pilot: a row's action is a copilot's decision (goal, trigger, patrol mode;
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
#include "rewards.hpp"
#include "rules.hpp"
#include "scripted_pilot.hpp"
#include "world_ports.hpp"
#include "world_writer.hpp"

#include "ppokit/environment/sdk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
    AmmunitionEfficiency,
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
    Shots,
    TriggerShare,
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
          frozenReds_(frozenPilot_, pilot_, observer_, mission_),
          shotCounter_(episode_),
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
        StartEpisode(random_, frozenPilot_.Loaded());
        TrialTraceStart(false, 0);
        WriteTeam(observations, available, world);
    }

    /**
     * @brief The same seed and place in the campaign start the same episode. In a self-play
     *        stage the matches alternate along the campaign: the frozen opponent at the even
     *        places, the stage's scripted Reds at the odd ones.
     */
    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t /*episodes*/, float* observations,
        std::uint8_t* available, float* world)
    {
        std::mt19937 random(seed * EvaluationSeedSpread + episode);
        StartEpisode(random, frozenPilot_.Loaded() && episode % 2 == 0);
        TrialTraceStart(true, seed);
        WriteTeam(observations, available, world);
    }

    ppokit::runtime::StepEnd Step(float const* actions, float* observations, std::uint8_t* available, float* world,
        double* rewards, double* rewardChannels)
    {
        // The state of the decision: every copilot decides on it, the Reds' too.
        before_ = game_.State();
        TeamCommands blue{};
        ReadCommands(actions, before_, Side::Blue, *settings_, mission_, blue);
        TrialTraceDecision(actions);
        CountTriggers(blue);
        OpponentPilot& reds = before_.frozenOpponent ? static_cast<OpponentPilot&>(frozenReds_) : scriptedReds_;
        FlyMacroStep(game_, blue, pilot_, reds, &shotCounter_, mission_, rewards_, weights_, stepBefore_, macro_);
        WriteRewards(rewards, rewardChannels);
        WriteTeam(observations, available, world);
        TrialTraceAfterStep();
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

    /** @brief Results of the episode that just ended, in task.json order; NaN where a metric does not apply. */
    void EpisodeMetrics(double* metrics) const
    {
        GameState const& state = game_.State();
        Team const& blue = state.TeamOf(Side::Blue);
        Team const& red = state.TeamOf(Side::Red);
        std::fill(metrics, metrics + MetricCount, std::numeric_limits<double>::quiet_NaN());
        auto const set = [metrics](Metric metric, double value) { metrics[static_cast<std::size_t>(metric)] = value; };
        std::size_t const living = LivingCount(blue);
        bool const flightHeld = living == blue.count;
        bool const won = state.outcome == Outcome::MissionSuccess || state.outcome == Outcome::Victory;
        bool const success = state.mission == Mission::Fly ? flightHeld : won;
        set(Metric::Success, success ? 1.0 : 0.0);
        set(Metric::Victory, won ? 1.0 : 0.0);
        set(Metric::Draw, state.outcome == Outcome::TimeLimit ? 1.0 : 0.0);
        set(Metric::Defeat, state.outcome == Outcome::Defeat ? 1.0 : 0.0);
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
            set(Metric::Duel, won ? DuelWin : (state.outcome == Outcome::TimeLimit ? DuelDraw : DuelLoss));
        }
        else if (!selfplay)
        {
            set(Metric::Duel, DuelWin);
        }
        set(Metric::SelfplayGeneration, selfplay ? static_cast<double>(OpponentGeneration() + 1) : 0.0);
        set(Metric::SelfplayStageGeneration, selfplay ? static_cast<double>(OpponentGeneration() - StageStartGeneration()) : 0.0);
        set(Metric::BlueSurvival, static_cast<double>(living) / static_cast<double>(blue.count));
        double shot = 0.0;
        double zone = 0.0;
        double collisions = 0.0;
        double boundaries = 0.0;
        double laps = 0.0;
        for (std::size_t slot = 0; slot < blue.count; ++slot)
        {
            shot += blue.units[slot].loss == LossCause::Shot ? 1.0 : 0.0;
            zone += blue.units[slot].loss == LossCause::Zone ? 1.0 : 0.0;
            collisions += blue.units[slot].loss == LossCause::Collision ? 1.0 : 0.0;
            boundaries += blue.units[slot].loss == LossCause::Boundary ? 1.0 : 0.0;
        }
        for (Patrol const& patrol : blue.patrols)
        {
            laps += patrol.laps;
        }
        set(Metric::LossesCollision, collisions);
        set(Metric::LossesBoundary, boundaries);
        if (state.zoneCount > 0)
        {
            set(Metric::LossesZone, zone);
        }
        Objective const& mine = state.objectives[TeamIndex(Side::Blue)];
        if (mine.present)
        {
            set(Metric::ObjectiveSurvived, ppo::shared::world3d::Alive(mine.target) ? 1.0 : 0.0);
        }
        Objective const& theirs = state.objectives[TeamIndex(Side::Red)];
        if (theirs.present)
        {
            set(Metric::EnemyObjectiveDestroyed, ppo::shared::world3d::Alive(theirs.target) ? 0.0 : 1.0);
        }
        set(Metric::Laps, laps);
        set(Metric::BlueCount, static_cast<double>(blue.count));
        set(Metric::RedCount, static_cast<double>(red.count));
        if (red.count > 0)
        {
            // What only exists against Reds: the fight's counts, and who the Reds were.
            set(Metric::RedNeutralization,
                static_cast<double>(red.count - LivingCount(red)) / static_cast<double>(red.count));
            set(Metric::HitsDealt, static_cast<double>(episode_.hitsDealt));
            set(Metric::HitsTaken, static_cast<double>(episode_.hitsTaken));
            set(Metric::Shots, static_cast<double>(episode_.shots));
            if (episode_.triggerDecisions > 0)
            {
                set(Metric::TriggerShare,
                    static_cast<double>(episode_.triggerPulls) / static_cast<double>(episode_.triggerDecisions));
            }
            set(Metric::LossesShot, shot);
            if (episode_.shots > 0)
            {
                set(Metric::AmmunitionEfficiency,
                    static_cast<double>(episode_.hitsDealt) / static_cast<double>(episode_.shots));
            }
            // The type of the Reds when they all share it; a mix has no single type.
            bool sameType = true;
            for (std::size_t slot = 1; slot < red.count; ++slot)
            {
                sameType = sameType && red.units[slot].redType == red.units[0].redType;
            }
            // The Reds of a frozen opponent fly the learned team's aircraft: they have no red type.
            if (sameType && red.units[0].redType >= 0)
            {
                set(Metric::RedType, static_cast<double>(red.units[0].redType));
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
    /** @brief The pilot that flies the goals: "reference", or the SHA-256 of the neural pilot's policy. */
    std::string PilotIdentity() const { return pilot_.Neural() ? pilot_.Digest() : std::string(ReferencePilotName); }

    /** @brief What the learned team did with its guns during the episode, for the metrics. */
    struct EpisodeCounts final
    {
        int shots = 0;
        int hitsDealt = 0;
        int hitsTaken = 0;
        /** @brief Decisions of living Blues whose trigger was theirs (FireAvailable), and those that pulled it. */
        int triggerDecisions = 0;
        int triggerPulls = 0;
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
    class FrozenReds final : public OpponentPilot
    {
    public:
        FrozenReds(FrozenPolicyPilot& policy, GoalPilot& pilot, Observer const& observer,
            MissionControlSettings const& mission) noexcept
            : policy_(policy), pilot_(pilot), observer_(observer), mission_(mission)
        {
        }
        void Command(GameState const& state, int substep, TeamCommands& commands) override
        {
            if (substep == 0)
            {
                held_ = TeamCommands{};
                policy_.Decide(state, Side::Red, observer_, mission_, held_);
            }
            pilot_.Fly(state, Side::Red, held_);
            commands = held_;
        }

    private:
        FrozenPolicyPilot& policy_;
        GoalPilot& pilot_;
        Observer const& observer_;
        MissionControlSettings const& mission_;
        /** @brief The commands of the current decision. */
        TeamCommands held_{};
    };

    /** @brief Adds each step's shots and hits of the blue team to the episode's counts. */
    class ShotCounter final : public StepWatcher
    {
    public:
        explicit ShotCounter(EpisodeCounts& counts) noexcept : counts_(counts) {}
        void Stepped(GameState const& state) override
        {
            Team const& blue = state.TeamOf(Side::Blue);
            for (std::size_t slot = 0; slot < blue.count; ++slot)
            {
                UnitStepEvents const& events = blue.units[slot].events;
                counts_.shots += events.fired ? 1 : 0;
                counts_.hitsDealt += events.hitsDealt;
                counts_.hitsTaken += events.hitsTaken;
            }
        }

    private:
        EpisodeCounts& counts_;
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

    /** @brief Counts the decisions of the step in which a living Blue held the trigger, and pulled it. */
    void CountTriggers(TeamCommands const& commands) noexcept
    {
        Team const& blue = before_.TeamOf(Side::Blue);
        for (std::size_t slot = 0; slot < blue.count; ++slot)
        {
            if (blue.units[slot].alive && FireAvailable(before_, Side::Blue, slot))
            {
                ++episode_.triggerDecisions;
                episode_.triggerPulls += commands[slot].fire ? 1 : 0;
            }
        }
    }

    /** @brief Each blue row's reward and weighted channels for the decision just flown. */
    void WriteRewards(double* rewards, double* rewardChannels) const noexcept
    {
        std::fill(rewards, rewards + Agents, 0.0);
        std::fill(rewardChannels, rewardChannels + Agents * Channels, 0.0);
        std::size_t const blues = before_.TeamOf(Side::Blue).count;
        for (std::size_t slot = 0; slot < blues; ++slot)
        {
            rewards[slot] = macro_.reward[slot];
            std::copy(macro_.channels[slot].begin(), macro_.channels[slot].end(), rewardChannels + slot * Channels);
        }
    }

    /** @brief Observations and availability of the blue rows, and the world rows for the observers. */
    void WriteTeam(float* observations, std::uint8_t* available, float* world) const noexcept
    {
        GameState const& state = game_.State();
        Team const& blue = state.TeamOf(Side::Blue);
        for (std::size_t slot = 0; slot < Agents; ++slot)
        {
            observer_.Observe(state, Side::Blue, slot, observations + slot * ObservationValues);
            available[slot] = slot < blue.count && blue.units[slot].alive ? 1 : 0;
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
    ScriptedReds scriptedReds_;
    FrozenReds frozenReds_;
    ShotCounter shotCounter_;
    /** @brief For each self-play stage applied so far, the opponent's generation at its start. */
    std::map<std::string, int> stageStartGenerations_;
    EpisodeCounts episode_{};
    RewardSettings rewards_;
    /** @brief State of the decision in progress, and before the step of the game in progress. */
    GameState before_{};
    GameState stepBefore_{};
    /** @brief Rewards of the decision in progress. */
    MacroStepRewards macro_{};

    // TRIAL ONLY, not for merge: with CLOUDBREAK_TRIAL_TRACE set, every evaluation episode
    // prints, for each Blue, its loss (when, where, cause) or its end, with the copilot's raw
    // goal actions over its flight (mean, share beyond the [-1, 1] clamp, last).
    struct TrialTraceUnit
    {
        int decisions = 0;
        std::array<double, 3> sum{};
        std::array<int, 3> beyond{};
        std::array<double, 3> last{};
        bool done = false;
    };
    bool trialTracing_ = std::getenv("CLOUDBREAK_TRIAL_TRACE") != nullptr;
    bool trialEvaluating_ = false;
    std::uint32_t trialSeed_ = 0;
    std::array<TrialTraceUnit, MaximumBlues> trialUnits_{};

    void TrialTraceStart(bool evaluating, std::uint32_t seed)
    {
        trialEvaluating_ = trialTracing_ && evaluating;
        trialSeed_ = seed;
        trialUnits_ = {};
    }

    void TrialTraceDecision(float const* actions)
    {
        if (!trialEvaluating_)
        {
            return;
        }
        Team const& blue = before_.TeamOf(Side::Blue);
        for (std::size_t slot = 0; slot < blue.count; ++slot)
        {
            if (!blue.units[slot].alive)
            {
                continue;
            }
            TrialTraceUnit& unit = trialUnits_[slot];
            float const* row = actions + slot * Layout::Action::Size + Layout::Action::Goal::Offset;
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                unit.sum[axis] += row[axis];
                unit.last[axis] = row[axis];
                unit.beyond[axis] += std::fabs(row[axis]) > 1.0F ? 1 : 0;
            }
            ++unit.decisions;
        }
    }

    void TrialTraceReport(std::size_t slot, Unit const& unit, Role role, char const* what)
    {
        TrialTraceUnit& trace = trialUnits_[slot];
        trace.done = true;
        double const n = static_cast<double>(std::max(trace.decisions, 1));
        constexpr double Degrees = 57.29577951308232;
        std::printf("TRIAL-TRACE seed %u slot %zu %s %s at %.1f s: cause %d, north %.0f east %.0f up %.0f, "
                    "pitch %.1f deg, airspeed %.1f m/s, goal climb %.1f deg airspeed %.1f m/s; raw mean heading %.2f "
                    "climb %.2f airspeed %.2f; beyond clamp %.0f%% %.0f%% %.0f%%; last %.2f %.2f %.2f; decisions %d\n",
            trialSeed_, slot, role == Role::Leader ? "leader" : "wingman", what, game_.State().seconds,
            static_cast<int>(unit.loss), unit.flight.position.x, unit.flight.position.y, unit.flight.position.z,
            unit.flight.attitude.pitch * Degrees, unit.flight.airspeed, unit.goal.climbAngle * Degrees,
            unit.goal.airspeed, trace.sum[0] / n, trace.sum[1] / n, trace.sum[2] / n, 100.0 * trace.beyond[0] / n,
            100.0 * trace.beyond[1] / n, 100.0 * trace.beyond[2] / n, trace.last[0], trace.last[1], trace.last[2],
            trace.decisions);
        std::fflush(stdout);
    }

    void TrialTraceAfterStep()
    {
        if (!trialEvaluating_)
        {
            return;
        }
        GameState const& state = game_.State();
        Team const& blue = state.TeamOf(Side::Blue);
        Team const& was = before_.TeamOf(Side::Blue);
        for (std::size_t slot = 0; slot < blue.count; ++slot)
        {
            if (trialUnits_[slot].done)
            {
                continue;
            }
            if (was.units[slot].alive && !blue.units[slot].alive)
            {
                TrialTraceReport(slot, blue.units[slot], was.units[slot].role, "LOST");
            }
            else if (state.outcome != Outcome::Running && blue.units[slot].alive)
            {
                TrialTraceReport(slot, blue.units[slot], blue.units[slot].role, "ended");
            }
        }
    }
    std::uint32_t seed_;
    /** @brief Generator of the training episodes; an evaluation episode uses its own. */
    std::mt19937 random_;
    std::array<double, Channels> weights_;
};

} // namespace

PPOKIT_ENVIRONMENT(CloudbreakEnvironment, "cloudbreak", ObservationValues, ActionValues, Channels, WorldValues)
