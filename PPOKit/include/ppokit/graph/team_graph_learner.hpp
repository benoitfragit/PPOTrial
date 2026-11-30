/**
 * @file PPOKit/include/ppokit/graph/team_graph_learner.hpp
 * @brief MAPPO team learner of declarative projects: task.json and network.json, no client code.
 * @details One rollout of agentCapacity rows (task.json "agents" max): the shared actor acts
 * for every agent of the episode, the centralized critic reads what network.json's
 * "team_critic" section builds from one actor block of the whole team (ppokit/schema:
 * TeamCriticSpec). HostedTrainer runs the PPO update; TeamGraphModels holds the graphs and
 * their Adam optimizers.
 *
 * The members of an episode are the agents present at its first step: an agent that is not
 * available afterwards was destroyed (it still shares the return and trains the critic), a
 * row that was never present is absent (left out of everything). The team may change size
 * from one episode to the next (a curriculum stage), not within one. An episode ends with
 * the step that Observe reports as terminated or truncated; a host that resets its
 * simulation without such a step (between two rollouts) calls RestartEpisode.
 *
 * @code
 * TeamGraphLearner learner(task, graphs, plan.ppo.Settings(), plan.ppo.RolloutSteps());
 * learner.Act(observations, available, actions, false);        // agentCapacity rows
 * // ... environment step ...
 * bool const updated = learner.Observe(observations, available, rewards, end);
 * @endcode
 *
 * Several environments stepped together (the constructor's `environments`): each holds its
 * own team and its own episode, and the rollout keeps one row per environment, agent and
 * step (environments x agentCapacity trajectories of teamSteps / environments steps), so an
 * update trains on as many rows as with one environment. Act and Observe then take one
 * buffer per environment, in environment order. Sampling draws in that order, and no
 * advantage trace crosses two environments.
 *
 * Memory (a gru block in the actor, Recurrent()): the learner holds the state of the actor
 * for every agent of every environment. An episode starts from cleared states; each sampled
 * step starts from the states the previous one left, which are recorded with it; the critic
 * input of the next observations is computed from the states after the step without moving
 * them. An update then trains the actor on sequences of `sequenceLength` consecutive steps of
 * each agent (HostedTrainer::UseActorSequences): with unchanged weights it recomputes the
 * log-probabilities of the collection bit for bit. The deterministic actions (a policy) keep
 * their own states: StartEpisodes clears them, and an agent that appears starts from a cleared
 * one. The states are not saved: the host opens new episodes after a load. The centralized
 * critic keeps no memory of its own (a gru block there is refused): it reads the actor block
 * named by "team_critic", which may follow the memory of the actor.
 *
 * Every buffer is allocated at construction: a team step never allocates. Not thread-safe.
 */
#pragma once

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/graph/checkpoint_io.hpp"
#include "ppokit/graph/team_graph_models.hpp"
#include "ppokit/runtime/hosted_trainer.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::graph {

/** @brief The PPO settings of a hosted MAPPO update, from a learner's settings. */
inline runtime::TeamPpoSettings TeamSettingsOf(core::PpoSettings const& settings) noexcept
{
    runtime::TeamPpoSettings team;
    team.gamma = static_cast<float>(settings.gamma);
    team.lambda = static_cast<float>(settings.lambda);
    team.clip = static_cast<float>(settings.clip);
    team.entropyCoefficient = static_cast<float>(settings.entropyCoefficient);
    team.targetKl = static_cast<float>(settings.targetKl);
    team.epochs = settings.epochs;
    team.minibatch = settings.minibatch;
    return team;
}

/**
 * @brief Builds the critic input of every member of the team from one actor block of each.
 * @details Own row (zero once destroyed), mean and maximum over the living members (0 when
 * none lives), living members and members over the agent capacity, as TeamCriticSpec says.
 */
class TeamCriticBuilder final
{
public:
    TeamCriticBuilder(schema::TeamCriticSpec const& spec, schema::InputLayout const& critic, std::size_t capacity)
        : width_(spec.width), capacity_(capacity), criticSize_(critic.size),
          ownOffset_(critic.groups.at(spec.own).offset), meanOffset_(critic.groups.at(spec.mean).offset),
          maxOffset_(critic.groups.at(spec.max).offset),
          livingOffset_(critic.groups.at(spec.livingFraction).offset),
          teamOffset_(critic.groups.at(spec.teamFraction).offset), mean_(spec.width), maximum_(spec.width)
    {
    }

    /**
     * @param features `capacity` rows of `width` values (the actor block of each row).
     * @param members, alive Of each row; alive implies member.
     * @param critics Receives `capacity` rows of the critic input; rows of non-members are zero.
     * @param first Row of `members` and `alive` that holds the team's first agent, when they
     *        list the teams of several environments one after the other.
     */
    void Build(float const* features, std::vector<bool> const& members, std::vector<bool> const& alive,
        float* critics, std::size_t first = 0)
    {
        std::fill(mean_.begin(), mean_.end(), 0.F);
        std::fill(maximum_.begin(), maximum_.end(), -std::numeric_limits<float>::infinity());
        std::size_t living = 0;
        std::size_t memberCount = 0;
        for (std::size_t agent = 0; agent < capacity_; ++agent)
        {
            memberCount += members[first + agent] ? 1 : 0;
            if (!alive[first + agent])
            {
                continue;
            }
            ++living;
            float const* const row = features + agent * width_;
            for (std::size_t feature = 0; feature < width_; ++feature)
            {
                mean_[feature] += row[feature];
                maximum_[feature] = std::max(maximum_[feature], row[feature]);
            }
        }
        float const inverseLiving = InverseOf(living);
        float const livingFraction = static_cast<float>(living) / static_cast<float>(capacity_);
        float const teamFraction = static_cast<float>(memberCount) / static_cast<float>(capacity_);
        std::fill(critics, critics + capacity_ * criticSize_, 0.F);
        for (std::size_t agent = 0; agent < capacity_; ++agent)
        {
            if (!members[first + agent])
            {
                continue;
            }
            float* const critic = critics + agent * criticSize_;
            float const* const row = features + agent * width_;
            for (std::size_t feature = 0; feature < width_; ++feature)
            {
                // A destroyed member's own block stays zero: that is how the critic sees its death.
                if (alive[first + agent])
                {
                    critic[ownOffset_ + feature] = row[feature];
                }
                critic[meanOffset_ + feature] = mean_[feature] * inverseLiving;
                critic[maxOffset_ + feature] = living == 0 ? 0.F : maximum_[feature];
            }
            critic[livingOffset_] = livingFraction;
            critic[teamOffset_] = teamFraction;
        }
    }

private:
    static float InverseOf(std::size_t living) noexcept
    {
        if (living == 0)
        {
            return 0.F;
        }
        return 1.F / static_cast<float>(living);
    }

    std::size_t width_;
    std::size_t capacity_;
    std::size_t criticSize_;
    std::size_t ownOffset_;
    std::size_t meanOffset_;
    std::size_t maxOffset_;
    std::size_t livingOffset_;
    std::size_t teamOffset_;
    std::vector<float> mean_;
    std::vector<float> maximum_;
};

/** @brief Shared-actor MAPPO of a team task built from its schemas; see the file comment. */
class TeamGraphLearner final
{
public:
    /**
     * @param settings Learner settings (train.json); its seed seeds the weights and sampling.
     * @param teamSteps Team steps collected per update, all environments together.
     * @param environments Environments stepped together (1: a single environment).
     * @param sequenceLength Consecutive steps an actor with memory learns through (training.json
     *        "sequence_length"), from 1 to the minibatch; unused without a gru block.
     * @throws std::invalid_argument for a task that is not a team task, graphs without
     *         a "team_critic" section, team steps that the environments do not share equally,
     *         a gru block in the critic, or a sequence longer than the minibatch.
     */
    TeamGraphLearner(schema::TaskSchema const& task, schema::BlockGraphSchema const& graphs,
        core::PpoSettings const& settings, std::size_t teamSteps, std::size_t environments = 1,
        std::size_t sequenceLength = DefaultSequenceLength)
        : capacity_(RequireTeam(task, graphs)), environments_(RequireEnvironments(teamSteps, environments)),
          rows_(capacity_ * environments_), observationSize_(task.observation.size),
          criticSize_(task.critic->size), actionSize_(task.actionSize), seed_(settings.seed),
          models_(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
              schema::MakeInputSlices(graphs.actor, "actor", task), schema::MakeCriticInputSlices(graphs.critic, task),
              settings, observationSize_, criticSize_, actionSize_, schema::MakeActionHeads(task)),
          random_(settings.seed),
          trainer_(models_, random_, rows_, teamSteps / environments_, TeamSettingsOf(settings), models_.Heads()),
          critics_(*graphs.teamCritic, *task.critic, capacity_),
          featureNode_(models_.Actor().Find(graphs.teamCritic->features)), featureWidth_(graphs.teamCritic->width),
          members_(rows_, false), alive_(rows_, false), presence_(rows_),
          observationRows_(rows_, nullptr), criticRows_(rows_, nullptr),
          means_(rows_ * models_.OutputSize()),
          features_(rows_ * featureWidth_), criticValues_(rows_ * criticSize_),
          rewards_(rows_), ends_(rows_), actions_(environments_ == 1 ? 0 : rows_ * actionSize_),
          episodeStarts_(environments_, true), stateSize_(models_.ActorStateSize())
    {
        if (models_.Critic().StateSize() != 0)
        {
            throw std::invalid_argument("PPOKit team graph learner: the critic of a team keeps no memory: remove "
                                        "its gru block. Put the memory in the actor; the critic reads the actor "
                                        "block named by \"team_critic\", which may follow it");
        }
        if (stateSize_ != 0)
        {
            ReserveMemory(teamSteps / environments_, sequenceLength);
        }
    }

    /** @brief Steps of a sequence unless the caller says otherwise: enough to learn a short memory. */
    static constexpr std::size_t DefaultSequenceLength = 16;

    /** @brief True when the actor has a memory (a gru block): see the file comment. */
    bool Recurrent() const noexcept { return stateSize_ != 0; }

    /**
     * @brief The deterministic actions start an episode: the memory they carry is cleared for
     *        every agent. Nothing to do for an actor without memory.
     */
    void StartEpisodes() noexcept
    {
        std::fill(playState_.begin(), playState_.end(), 0.F);
        std::fill(playing_.begin(), playing_.end(), std::uint8_t{0});
    }

    /** @brief The trainer refers to the models and the generator: the learner stays in place. */
    TeamGraphLearner(TeamGraphLearner const&) = delete;
    TeamGraphLearner& operator=(TeamGraphLearner const&) = delete;
    TeamGraphLearner(TeamGraphLearner&&) = delete;
    TeamGraphLearner& operator=(TeamGraphLearner&&) = delete;

    std::uint64_t Updates() const noexcept { return updates_; }
    /** @brief Environments stepped together. */
    std::size_t Environments() const noexcept { return environments_; }
    runtime::TeamUpdateStatistics const& LastUpdate() const noexcept { return trainer_.LastUpdate(); }
    runtime::TeamPpoSettings const& Settings() const noexcept { return trainer_.Settings(); }
    TeamGraphModels& Models() noexcept { return models_; }
    /** @brief True between two rollouts: nothing collected, nothing pending (save, evaluate). */
    bool AtUpdateBoundary() const noexcept { return trainer_.AtUpdateBoundary(); }
    /**
     * @brief Rows of the rollout being collected, for diagnostics and tests: one stream per
     *        environment and agent (stream = environment x agentCapacity + agent).
     */
    runtime::TeamRollout<float> const& Rollout() const noexcept { return trainer_.RolloutRows(); }

    /**
     * @brief Actions of the agents of the episode, sampled (and recorded) or their means.
     * @param observations agentCapacity rows; rows of absent agents are ignored.
     * @param available Of each row: an agent that acts now.
     * @param actions Receives agentCapacity rows; rows of agents that do not act are zero.
     * @param deterministic True for the means, nothing recorded (between two rollouts only).
     * @throws std::logic_error for a learner of several environments (see the other Act).
     */
    void Act(float const* observations, std::uint8_t const* available, float* actions, bool deterministic)
    {
        RequireSingleEnvironment();
        Act(&observations, &available, &actions, deterministic);
    }

    /**
     * @brief Actions of the agents of every environment's episode.
     * @param observations, available, actions One buffer per environment, in environment order,
     *        each as the single-environment Act takes it.
     */
    void Act(float const* const* observations, std::uint8_t const* const* available, float* const* actions,
        bool deterministic)
    {
        if (deterministic)
        {
            ActMeans(observations, available, actions);
            return;
        }
        for (std::size_t environment = 0; environment < environments_; ++environment)
        {
            if (episodeStarts_[environment])
            {
                BeginEpisode(environment, available[environment]);
            }
            ReadTeam(environment, observations[environment], available[environment]);
        }
        BuildCritics();
        if (stateSize_ != 0)
        {
            AdvanceMemory();
        }
        for (std::size_t row = 0; row < rows_; ++row)
        {
            presence_[row] = PresenceOf(row);
        }
        trainer_.ChooseActionsFromMeans(observationRows_.data(), means_.data(), criticRows_.data(), presence_.data(),
            ActionStorage(actions));
        DeliverActions(actions);
    }

    /**
     * @brief Records the step after the sampled actions; updates when the rollout is full.
     * @param observations, available The next decision observations and the agents present.
     * @param rewards Each row's reward (agentCapacity values; ignored for absent rows).
     * @param end The team's episode end.
     * @return True when an update was made.
     * @throws std::logic_error for a learner of several environments (see the other Observe).
     */
    bool Observe(float const* observations, std::uint8_t const* available, double const* rewards,
        runtime::StepEnd end)
    {
        RequireSingleEnvironment();
        return Observe(&observations, &available, &rewards, &end);
    }

    /**
     * @brief Records the step every environment made after the sampled actions.
     * @param observations, available, rewards One buffer per environment, in environment order.
     * @param ends The episode end of each environment's team.
     * @return True when an update was made.
     */
    bool Observe(float const* const* observations, std::uint8_t const* const* available,
        double const* const* rewards, runtime::StepEnd const* ends)
    {
        for (std::size_t environment = 0; environment < environments_; ++environment)
        {
            ReadTeam(environment, observations[environment], available[environment]);
        }
        BuildCritics();
        for (std::size_t environment = 0; environment < environments_; ++environment)
        {
            ReadRewards(environment, rewards[environment], ends[environment]);
        }
        bool const updated = trainer_.Observe(criticRows_.data(), rewards_.data(), ends_.data());
        for (std::size_t environment = 0; environment < environments_; ++environment)
        {
            episodeStarts_[environment] = runtime::EndsEpisode(ends[environment]);
        }
        updates_ += updated ? 1 : 0;
        return updated;
    }

    /**
     * @brief Forgets the episodes in progress: the host reset its simulations between two
     *        rollouts (a curriculum stage). The agents present at the next Act are the members
     *        of new episodes, which may be other teams.
     *        The deterministic actions start new episodes too (StartEpisodes).
     * @throws std::logic_error during a rollout: the steps already collected would then join
     *         two episodes without an end between them.
     */
    void RestartEpisode()
    {
        RequireBoundary("restart an episode");
        std::fill(episodeStarts_.begin(), episodeStarts_.end(), true);
        StartEpisodes();
    }

    /** @brief Writes the training state (resumable): networks, both Adams, generator, updates. */
    void SaveTraining(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity)
    {
        RequireBoundary("save a training state");
        Write(path, identity, artifacts::ArtifactKind::Training);
    }

    /** @brief Writes the actor alone, for evaluation and inference. */
    void SavePolicy(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity)
    {
        Write(path, identity, artifacts::ArtifactKind::Policy);
    }

    /**
     * @brief Resumes from a training state of the same networks; unchanged on failure.
     * @throws artifacts::ArtifactMismatch for other networks; std::runtime_error for a
     *         policy or a damaged file.
     */
    void LoadTraining(std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected)
    {
        RequireBoundary("load a training state");
        Read(path, expected, true);
        ClearMemory();
    }

    /** @brief Loads the actor of a policy or training checkpoint. */
    void LoadPolicy(std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected)
    {
        Read(path, expected, false);
        ClearMemory();
    }

private:
    /** @brief The agent capacity of a team task whose graphs build the critic input. */
    static std::size_t RequireTeam(schema::TaskSchema const& task, schema::BlockGraphSchema const& graphs)
    {
        if (task.maximumAgents < 2 || !task.critic || !graphs.teamCritic)
        {
            throw std::invalid_argument("PPOKit team learner: a team task (agents.max above 1, a \"critic\" "
                                        "input) and a \"team_critic\" section in network.json are required");
        }
        return task.maximumAgents;
    }

    /** @brief The environments share the team steps of a rollout equally. */
    static std::size_t RequireEnvironments(std::size_t teamSteps, std::size_t environments)
    {
        if (environments == 0 || teamSteps % environments != 0)
        {
            throw std::invalid_argument("PPOKit team learner: " + std::to_string(teamSteps)
                + " team steps per update do not split equally between " + std::to_string(environments)
                + " environments");
        }
        return environments;
    }

    void RequireSingleEnvironment() const
    {
        if (environments_ != 1)
        {
            throw std::logic_error("PPOKit team learner: " + std::to_string(environments_)
                + " environments step together; give one buffer per environment");
        }
    }

    /** @brief " of environment e" when several environments step together, for error messages. */
    std::string EnvironmentName(std::size_t environment) const
    {
        return environments_ == 1 ? std::string() : " of environment " + std::to_string(environment);
    }

    /** @brief The members of an environment's episode are the agents present at its first step. */
    void BeginEpisode(std::size_t environment, std::uint8_t const* available)
    {
        std::size_t const first = environment * capacity_;
        bool anyMember = false;
        for (std::size_t agent = 0; agent < capacity_; ++agent)
        {
            members_[first + agent] = available[agent] != 0;
            anyMember = anyMember || available[agent] != 0;
        }
        if (!anyMember)
        {
            throw std::invalid_argument(
                "PPOKit team learner: an episode" + EnvironmentName(environment) + " starts without any agent");
        }
        episodeStarts_[environment] = false;
        // A new episode starts from a cleared memory (nothing to clear without one).
        std::fill_n(actorState_.data() + first * stateSize_, capacity_ * stateSize_, 0.F);
    }

    /** @brief Row pointers and the living members of one environment; an agent cannot join a running episode. */
    void ReadTeam(std::size_t environment, float const* observations, std::uint8_t const* available)
    {
        std::size_t const first = environment * capacity_;
        for (std::size_t agent = 0; agent < capacity_; ++agent)
        {
            std::size_t const row = first + agent;
            bool const present = available[agent] != 0;
            if (present && !members_[row])
            {
                throw std::invalid_argument("PPOKit team learner: agent " + std::to_string(agent)
                    + EnvironmentName(environment)
                    + " appeared during an episode (the team is fixed at the episode's first step)");
            }
            alive_[row] = present;
            observationRows_[row] = members_[row] ? observations + agent * observationSize_ : nullptr;
            criticRows_[row] = criticValues_.data() + row * criticSize_;
        }
    }

    /** @brief Actor outputs of every row read by ReadTeam, then the critic input of each environment's team. */
    void BuildCritics()
    {
        if (stateSize_ != 0)
        {
            // From the state of each agent, which stays where it is: Act moves it (AdvanceMemory),
            // Observe only looks at what the next observations give from it.
            models_.ActorMeansAndFeaturesFromStates(observationRows_.data(), stateRows_.data(), rows_, means_.data(),
                nextState_.data(), featureNode_, featureWidth_, features_.data());
        }
        else
        {
            models_.ActorMeansAndFeatures(observationRows_.data(), rows_, means_.data(), featureNode_, featureWidth_,
                features_.data());
        }
        for (std::size_t environment = 0; environment < environments_; ++environment)
        {
            std::size_t const first = environment * capacity_;
            critics_.Build(features_.data() + first * featureWidth_, members_, alive_,
                criticValues_.data() + first * criticSize_, first);
        }
    }

    /** @brief Rewards and episode end of one environment's rows, as the trainer takes them. */
    void ReadRewards(std::size_t environment, double const* rewards, runtime::StepEnd end)
    {
        std::size_t const first = environment * capacity_;
        for (std::size_t agent = 0; agent < capacity_; ++agent)
        {
            std::size_t const row = first + agent;
            float const reward = static_cast<float>(rewards[agent]);
            if (members_[row] && !std::isfinite(reward))
            {
                throw std::invalid_argument("PPOKit team learner: non-finite reward for agent "
                    + std::to_string(agent) + EnvironmentName(environment));
            }
            rewards_[row] = members_[row] ? reward : 0.F;
            ends_[row] = end;
        }
    }

    runtime::AgentPresence PresenceOf(std::size_t row) const noexcept
    {
        if (!members_[row])
        {
            return runtime::AgentPresence::Absent;
        }
        return alive_[row] ? runtime::AgentPresence::Active : runtime::AgentPresence::Destroyed;
    }

    /**
     * @brief Where the trainer writes the actions of every row: the caller's buffer of a single
     *        environment, or the learner's own rows, delivered afterwards (DeliverActions).
     */
    float* ActionStorage(float* const* actions) noexcept
    {
        return environments_ == 1 ? actions[0] : actions_.data();
    }

    /** @brief Copies each environment's rows of actions into its buffer; nothing to do for a single one. */
    void DeliverActions(float* const* actions) const noexcept
    {
        if (environments_ == 1)
        {
            return;
        }
        std::size_t const teamValues = capacity_ * actionSize_;
        for (std::size_t environment = 0; environment < environments_; ++environment)
        {
            std::copy_n(actions_.data() + environment * teamValues, teamValues, actions[environment]);
        }
    }

    /** @brief Means of the available agents, zero elsewhere; nothing recorded or drawn. */
    void ActMeans(float const* const* observations, std::uint8_t const* const* available, float* const* actions)
    {
        if (!trainer_.AtUpdateBoundary())
        {
            throw std::logic_error("PPOKit team learner: deterministic actions only between two rollouts");
        }
        for (std::size_t environment = 0; environment < environments_; ++environment)
        {
            for (std::size_t agent = 0; agent < capacity_; ++agent)
            {
                observationRows_[environment * capacity_ + agent] = available[environment][agent] != 0
                    ? observations[environment] + agent * observationSize_
                    : nullptr;
            }
        }
        if (stateSize_ != 0)
        {
            PlayWithMemory(ActionStorage(actions));
        }
        else
        {
            trainer_.ChooseDeterministicActions(observationRows_.data(), ActionStorage(actions));
        }
        DeliverActions(actions);
    }

    /** @brief Storage of an actor with memory: the states of every row, those of the rollout, the sequences. */
    void ReserveMemory(std::size_t stepsPerEnvironment, std::size_t sequenceLength)
    {
        actorState_.assign(rows_ * stateSize_, 0.F);
        nextState_.assign(rows_ * stateSize_, 0.F);
        playState_.assign(rows_ * stateSize_, 0.F);
        playing_.assign(rows_, 0);
        rolloutStates_.assign(stepsPerEnvironment * rows_ * stateSize_, 0.F);
        stateRows_.assign(rows_, nullptr);
        playRows_.assign(rows_, nullptr);
        for (std::size_t row = 0; row < rows_; ++row)
        {
            stateRows_[row] = actorState_.data() + row * stateSize_;
            playRows_[row] = playState_.data() + row * stateSize_;
        }
        models_.ReserveSequences(sequenceLength);
        trainer_.UseActorSequences(sequenceLength, rolloutStates_.data(), stateSize_);
    }

    /**
     * @brief After the actor pass of a sampled step (BuildCritics): records the states the
     *        step started from, in the rows of the rollout being filled, then moves the state
     *        of every member to the one after the step.
     */
    void AdvanceMemory() noexcept
    {
        std::size_t const stepRows = rows_ * stateSize_;
        std::copy_n(actorState_.data(), stepRows, rolloutStates_.data() + trainer_.CollectedTeamSteps() * stepRows);
        for (std::size_t row = 0; row < rows_; ++row)
        {
            if (observationRows_[row] != nullptr)
            {
                std::copy_n(nextState_.data() + row * stateSize_, stateSize_, actorState_.data() + row * stateSize_);
            }
        }
    }

    /**
     * @brief Deterministic actions of an actor with memory, from the states of the policy:
     *        an agent that was not there at the previous step starts from a cleared state.
     */
    void PlayWithMemory(float* actions)
    {
        for (std::size_t row = 0; row < rows_; ++row)
        {
            bool const present = observationRows_[row] != nullptr;
            if (present && playing_[row] == 0)
            {
                std::fill_n(playState_.data() + row * stateSize_, stateSize_, 0.F);
            }
            playing_[row] = present ? 1 : 0;
        }
        models_.ActorMeansFromStates(observationRows_.data(), playRows_.data(), rows_, means_.data(),
            nextState_.data());
        for (std::size_t row = 0; row < rows_; ++row)
        {
            if (observationRows_[row] != nullptr)
            {
                std::copy_n(nextState_.data() + row * stateSize_, stateSize_, playState_.data() + row * stateSize_);
            }
        }
        trainer_.ChooseDeterministicActionsFromMeans(observationRows_.data(), means_.data(), actions);
    }

    /** @brief Clears every memory, after a load: the host opens new episodes. */
    void ClearMemory() noexcept
    {
        std::fill(actorState_.begin(), actorState_.end(), 0.F);
        StartEpisodes();
    }

    void RequireBoundary(char const* operation) const
    {
        if (!trainer_.AtUpdateBoundary())
        {
            throw std::logic_error(std::string("PPOKit team learner: ") + operation
                + " requires an update boundary (an empty rollout)");
        }
    }

    void Write(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity,
        artifacts::ArtifactKind kind)
    {
        artifacts::ArtifactHeader header;
        header.kind = kind;
        header.identity = identity;
        header.updates = updates_;
        header.seed = seed_;
        header.created = artifacts::UtcNow();
        bool const training = kind == artifacts::ArtifactKind::Training;
        artifacts::WriteFileAtomically(
            path,
            [&](std::ostream& out) {
                out << artifacts::HeaderLine(header);
                checkpoint::WriteTensors(out, "actor", models_.Actor().Parameters());
                if (!training)
                {
                    return;
                }
                checkpoint::WriteTensors(out, "critic", models_.Critic().Parameters());
                checkpoint::WriteAdam(out, "actor_adam", models_.ActorOptimizer().Save());
                checkpoint::WriteAdam(out, "critic_adam", models_.CriticOptimizer().Save());
                checkpoint::WriteRandomState(out, random_.Engine());
            },
            artifacts::AtomicWriteOptions{}, "PPOKit team learner checkpoint");
    }

    void Read(std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected, bool training)
    {
        std::string const source = path.filename().string();
        std::ifstream in(path, std::ios::binary);
        if (!in)
        {
            throw std::runtime_error(source + ": cannot open the checkpoint");
        }
        artifacts::ArtifactHeader const header = artifacts::ReadCompatibleHeader(in, expected, source, training);
        // Everything is read before anything is applied: a damaged file leaves the learner as it was.
        std::vector<Parameter*> const actorParameters = models_.Actor().Parameters();
        checkpoint::Tensors const actor =
            checkpoint::ReadTensors(in, "actor", checkpoint::SizesOf(actorParameters), source);
        if (!training)
        {
            if (header.kind == artifacts::ArtifactKind::Policy)
            {
                artifacts::RequirePayloadEnd(in, source);
            }
            checkpoint::Apply(actor, actorParameters);
            return;
        }
        std::vector<Parameter*> const criticParameters = models_.Critic().Parameters();
        checkpoint::Tensors const critic =
            checkpoint::ReadTensors(in, "critic", checkpoint::SizesOf(criticParameters), source);
        Adam::State actorState = checkpoint::ReadAdam(in, "actor_adam", actorParameters, source);
        Adam::State criticState = checkpoint::ReadAdam(in, "critic_adam", criticParameters, source);
        std::mt19937 const engine = checkpoint::ReadRandomState(in, source);
        artifacts::RequirePayloadEnd(in, source);
        models_.ActorOptimizer().ValidateState(actorState);
        models_.CriticOptimizer().ValidateState(criticState);
        checkpoint::Apply(actor, actorParameters);
        checkpoint::Apply(critic, criticParameters);
        models_.ActorOptimizer().Restore(std::move(actorState));
        models_.CriticOptimizer().Restore(std::move(criticState));
        random_.Engine() = engine;
        seed_ = header.seed;
        updates_ = header.updates;
    }

    std::size_t capacity_;
    std::size_t environments_;
    /** @brief Rows of every buffer: environments x capacity, the rows of one environment together. */
    std::size_t rows_;
    std::size_t observationSize_;
    std::size_t criticSize_;
    std::size_t actionSize_;
    std::uint64_t seed_;
    TeamGraphModels models_;
    StandardTeamRandom random_;
    runtime::HostedTrainer<TeamGraphModels, StandardTeamRandom> trainer_;
    TeamCriticBuilder critics_;
    NodeId featureNode_;
    std::size_t featureWidth_;
    std::vector<bool> members_;
    std::vector<bool> alive_;
    std::vector<runtime::AgentPresence> presence_;
    std::vector<float const*> observationRows_;
    std::vector<float const*> criticRows_;
    std::vector<float> means_;
    std::vector<float> features_;
    std::vector<float> criticValues_;
    std::vector<float> rewards_;
    std::vector<runtime::StepEnd> ends_;
    /** @brief Actions of every row when several environments step together (empty for one). */
    std::vector<float> actions_;
    /** @brief Per environment: its next Act opens an episode. */
    std::vector<bool> episodeStarts_;
    /** @brief Values of the state of the actor (0: no memory; the buffers below are then empty). */
    std::size_t stateSize_ = 0;
    /** @brief Per row: the state its next sampled step starts from, and the one the last actor pass gave. */
    std::vector<float> actorState_;
    std::vector<float> nextState_;
    /** @brief Per row: the state of the deterministic actions (a policy), and whether the agent acted last. */
    std::vector<float> playState_;
    std::vector<std::uint8_t> playing_;
    /** @brief Per row of the rollout (team step x rows + row): the state its step started from. */
    std::vector<float> rolloutStates_;
    /** @brief Per row: where its state is in actorState_ and in playState_. */
    std::vector<float const*> stateRows_;
    std::vector<float const*> playRows_;
    std::uint64_t updates_ = 0;
};

} // namespace ppokit::graph
