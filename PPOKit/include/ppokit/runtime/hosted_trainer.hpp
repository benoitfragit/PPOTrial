/**
 * @file PPOKit/include/ppokit/runtime/hosted_trainer.hpp
 * @brief Hosted MAPPO: the client's simulation drives the loop and calls PPOKit each step.
 * @details In the Owned mode PPOKit calls the task (Reset, Step). Here the client keeps its
 * own loop (an ECS, a renderer, synchronized agents) and calls the trainer:
 *
 * @code
 * trainer.ChooseActions(observations, critics, presence, actions); // whole team
 * // ... the simulation advances one step ...
 * bool const updated = trainer.Observe(nextCritics, rewards, ends);  // update when full
 * @endcode
 *
 * The trainer owns the rollout (TeamRollout) and the PPO algorithm: critic baselines on
 * the full rollout, per-agent GAE, advantage normalization over the available agents,
 * then epochs of shuffled minibatches; each trains the actor on its available rows (mean
 * over them) and the critic on all its member rows, with one optimizer step per network.
 * Rows of agents absent from the episode (AgentPresence::Absent) are skipped. The
 * centralized critic input is the client's: it may see the whole team.
 *
 * The networks stay the client's too, behind the Models interface (rl_tools, PPOKit
 * graphs...). Models must provide, for float rows of the sizes they declare:
 *
 * @code
 * std::size_t ObservationSize() const, CriticSize() const, ActionSize() const;
 * float LogStd(std::size_t component) const;                      // of each Gaussian component
 * void ActorMeans(float const* const* observations, std::size_t rows, float* outputs);
 * void CriticValues(float const* const* inputs, std::size_t rows, float* values);
 * // Training: forward rows (null rows are padding), then backward and one optimizer step.
 * void ActorForward(float const* const* observations, std::size_t rows, float* outputs);
 * void ActorBackwardAndStep(float const* outputGradients, float const* logStdGradients);
 * void CriticForward(float const* const* inputs, std::size_t rows, float* values);
 * void CriticBackwardAndStep(float const* valueGradients);
 * @endcode
 *
 * Models may also provide `void BeginUpdate()` and `void RollbackUpdate() noexcept`
 * (TeamGraphModels does): the trainer then calls the first before an update and the second
 * when the update throws, so that a failed update changes no weight (see Observe).
 *
 * The actions follow a heads::ActionDistribution (Gaussian, Bernoulli and categorical
 * components): the trainer samples, scores and differentiates through it and holds no
 * formula of any family. By default every action is Gaussian and an actor row is one mean
 * per action, as the historical trainers. With other heads (the constructor's `heads`) an
 * actor row holds OutputSize() values: the Gaussian means, then the Bernoulli logits, then
 * the categorical logits.
 *
 * Actors with a memory (a recurrent block): Models that also provide
 *
 * @code
 * // Rows in time order: a row with a state starts from it, a row with a null state
 * // continues the row before it; padding (null observations) comes last.
 * void ActorForwardSequences(float const* const* observations, float const* const* states,
 *     std::size_t rows, float* outputs);
 * @endcode
 *
 * may be trained on sequences (UseActorSequences): an update then cuts the steps of each agent
 * into sequences of consecutive steps, shuffles the sequences and makes each minibatch of whole
 * sequences, so that the gradient of the actor goes back in time inside a sequence. Without
 * that call nothing changes: rows are shuffled one by one.
 *
 * Random must provide `void Shuffle(std::vector<std::size_t>&)` and
 * `float Normal(float mean, float deviation)`, so that a client keeps its own generator
 * (and its saved state); Bernoulli and categorical heads also need `float Uniform()`
 * (a draw in [0, 1)). Rows are passed as one pointer per agent; actions are written
 * agent after agent. Every buffer is allocated at construction: a team step never
 * allocates.
 */
#pragma once

#include "ppokit/core/ppo_surrogate.hpp"
#include "ppokit/core/kl.hpp"
#include "ppokit/heads/action_distribution.hpp"
#include "ppokit/runtime/team_rollout.hpp"
#include "ppokit/runtime/ppo_update_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ppokit::runtime {

/** @brief Whether a client generator exposes `Uniform()`, needed by non-Gaussian heads. */
template<typename Random, typename = void>
struct HasUniformDraw : std::false_type
{
};

template<typename Random>
struct HasUniformDraw<Random, std::void_t<decltype(std::declval<Random&>().Uniform())>> : std::true_type
{
};

/**
 * @brief Whether the client's models can undo an update: `BeginUpdate()` before the first
 *        minibatch and `RollbackUpdate()` when the update fails (TeamGraphModels has both).
 */
template<typename Models, typename = void>
struct HasUpdateRollback : std::false_type
{
};

template<typename Models>
struct HasUpdateRollback<Models,
    std::void_t<decltype(std::declval<Models&>().BeginUpdate()), decltype(std::declval<Models&>().RollbackUpdate())>>
    : std::true_type
{
};

/**
 * @brief Whether the client's actor can run sequences from given states:
 *        `ActorForwardSequences(observations, states, rows, outputs)` (see the file comment).
 */
template<typename Models, typename = void>
struct HasSequenceActor : std::false_type
{
};

template<typename Models>
struct HasSequenceActor<Models,
    std::void_t<decltype(std::declval<Models&>().ActorForwardSequences(std::declval<float const* const*>(),
        std::declval<float const* const*>(), std::size_t{}, std::declval<float*>()))>>
    : std::true_type
{
};

/** @brief What a row of the team holds at a step. */
enum class AgentPresence : std::uint8_t
{
    /** @brief No agent of this episode: the row takes no part in sampling or in the update. */
    Absent,
    /** @brief An agent of the episode that was destroyed: it shares the return (critic only). */
    Destroyed,
    /** @brief An agent that acts: it trains the actor and the critic. */
    Active,
};

/** @brief PPO hyper-parameters of a hosted MAPPO update, in the scalar of the rollout. */
struct TeamPpoSettings final
{
    /** @brief Discount factor: weight of future rewards. */
    float gamma = 0.99F;
    /** @brief GAE bias/variance trade-off. */
    float lambda = 0.95F;
    /** @brief PPO clipping range epsilon. */
    float clip = 0.2F;
    /** @brief Weight of the entropy bonus of the action distribution. */
    float entropyCoefficient = 0.F;
    /** @brief Sampled KL target; zero disables the actor-step guard. */
    float targetKl = 0.F;
    /** @brief Passes over each rollout. */
    std::size_t epochs = 4;
    /** @brief Rows per minibatch (the models' batch size). */
    std::size_t minibatch = 64;
};

/** @brief Diagnostics of one hosted update; means over the optimized samples. */
struct TeamUpdateStatistics final
{
    std::uint64_t update = 0;
    float policyLoss = 0.F;
    float valueLoss = 0.F;
    float entropy = 0.F;
    float approximateKl = 0.F;
    float clipFraction = 0.F;
    /** @brief Critic quality before the update (1 is perfect). */
    float explainedVariance = 0.F;
    /** @brief Mean |advantage| of the available rows, before normalization. */
    float advantageAbsMean = 0.F;
    /** @brief Sums of |gradient| sent to the networks (scale of the updates). */
    float actorDerivativeL1 = 0.F;
    float criticDerivativeL1 = 0.F;
    float logStdGradientL1 = 0.F;
    /** @brief Mean standard deviation of the Gaussian actions after the update. */
    float actionStdMean = 0.F;
    std::size_t learnableRows = 0;
    std::size_t criticRows = 0;
    /** @brief Minibatches whose actor step was skipped by the KL guard. */
    std::size_t actorKlSkips = 0;
};

/**
 * @brief Optional notifications of the phases of an update (progress logs, timings).
 * @details Called synchronously from Observe; an empty function is skipped.
 */
struct HostedUpdateHooks final
{
    /** @brief Before the critic baselines; `update` counts from 1, `rows` = member rows of the rollout. */
    std::function<void(std::uint64_t update, std::size_t rows)> began;
    /** @brief After V and V' of every row. */
    std::function<void()> baselinesDone;
    /** @brief After the GAE and the normalization, before the first epoch. */
    std::function<void()> advantagesDone;
    /** @brief After each epoch; `epoch` counts from 1. */
    std::function<void(std::size_t epoch)> epochDone;
    /** @brief After the last epoch, with the update statistics. */
    std::function<void(TeamUpdateStatistics const& statistics)> finished;
};

/**
 * @brief Team-synchronized PPO driven by the client's loop.
 * @tparam Models Actor and critic of the client (see the file comment).
 * @tparam Random Random generator of the client (see the file comment).
 */
template<typename Models, typename Random>
class HostedTrainer final
{
public:
    using Rollout = TeamRollout<float>;

    /**
     * @param models Actor and critic; must outlive the trainer.
     * @param random Generator for sampling and shuffling; must outlive the trainer.
     * @param agents Team size, fixed for the trainer's life.
     * @param teamSteps Team steps collected per update.
     * @throws std::invalid_argument for zero sizes or inconsistent settings.
     */
    HostedTrainer(Models& models, Random& random, std::size_t agents, std::size_t teamSteps,
        TeamPpoSettings const& settings)
        : HostedTrainer(models, random, agents, teamSteps, settings, heads::GaussianActionHeads(models.ActionSize()))
    {
    }

    /**
     * @param heads Component of each actor output, for actions that are not all Gaussian.
     * @throws std::invalid_argument also when the heads do not cover the models' actions, or
     *         need a `Uniform()` draw the generator does not provide.
     */
    HostedTrainer(Models& models, Random& random, std::size_t agents, std::size_t teamSteps,
        TeamPpoSettings const& settings, heads::ActionHeads heads)
        : models_(models), random_(random), settings_(Checked(settings)), observationSize_(models.ObservationSize()),
          actionSize_(models.ActionSize()), distribution_(std::move(heads), actionSize_, observationSize_),
          outputSize_(distribution_.OutputSize()),
          rollout_(agents, teamSteps, observationSize_, models.CriticSize(), actionSize_),
          updateEngine_(rollout_.Size()), batchInputs_(settings.minibatch, nullptr),
          batchCritics_(settings.minibatch, nullptr), batchRows_(settings.minibatch, nullptr),
          batchOutputs_(settings.minibatch * outputSize_), outputGradients_(settings.minibatch * outputSize_),
          logStd_(distribution_.GaussianSize()), logStdGradients_(distribution_.GaussianSize()),
          batchValues_(settings.minibatch), valueGradients_(settings.minibatch), teamOutputs_(agents * outputSize_)
    {
        bool const drawsUniform = distribution_.BernoulliSize() != 0 || distribution_.CategoricalLogits() != 0;
        if (drawsUniform && !HasUniformDraw<Random>::value)
        {
            throw std::invalid_argument("PPOKit hosted trainer: Bernoulli and categorical actions need a "
                                        "generator with Uniform()");
        }
    }

    std::size_t ObservationSize() const noexcept { return observationSize_; }
    std::size_t ActionSize() const noexcept { return actionSize_; }
    /** @brief Values of one actor row: means, Bernoulli logits and categorical logits. */
    std::size_t OutputSize() const noexcept { return outputSize_; }

    std::size_t Agents() const noexcept { return rollout_.Agents(); }
    std::size_t TeamSteps() const noexcept { return rollout_.TeamSteps(); }
    std::size_t CollectedTeamSteps() const noexcept { return rollout_.Collected(); }
    bool HasPendingAction() const noexcept { return pending_; }
    /** @brief True between updates: no team step collected, none pending (safe to save or evaluate). */
    bool AtUpdateBoundary() const noexcept { return !pending_ && rollout_.Collected() == 0; }
    std::uint64_t CompletedUpdates() const noexcept { return updates_; }
    TeamUpdateStatistics const& LastUpdate() const noexcept { return statistics_; }
    TeamPpoSettings const& Settings() const noexcept { return settings_; }
    /** @brief Phase notifications of the following updates. */
    void SetHooks(HostedUpdateHooks hooks) { hooks_ = std::move(hooks); }

    /**
     * @brief Actors with a memory: the following updates train on sequences of `length`
     *        consecutive steps of each agent instead of rows shuffled one by one.
     * @details A minibatch then holds whole sequences (`minibatch / length` of them, about
     * `minibatch` rows) in time order. The first member row of a sequence, and the first row
     * of an episode inside it, start from the state recorded for them; the others continue
     * the row before them. The critic trains on the same rows.
     * @param length Steps of a sequence, from 1 to the minibatch.
     * @param states The actor state each row of the rollout started from, `stateSize` values
     *        per row in rollout order (team step x Agents() + agent); the client fills the rows
     *        of a step before its ChooseActions and keeps the storage alive.
     * @throws std::logic_error when the models have no ActorForwardSequences.
     * @throws std::invalid_argument for a length of zero or above the minibatch, or no states.
     */
    void UseActorSequences(std::size_t length, float const* states, std::size_t stateSize)
    {
        if (!HasSequenceActor<Models>::value)
        {
            throw std::logic_error("PPOKit hosted trainer: these models cannot run sequences of an actor with memory");
        }
        if (length == 0 || length > settings_.minibatch)
        {
            throw std::invalid_argument("PPOKit hosted trainer: a sequence of " + std::to_string(length)
                + " steps does not fit a minibatch of " + std::to_string(settings_.minibatch)
                + " rows (sequence_length must be from 1 to minibatch)");
        }
        if (states == nullptr || stateSize == 0)
        {
            throw std::invalid_argument("PPOKit hosted trainer: sequences need the recorded actor states");
        }
        sequenceLength_ = length;
        actorStates_ = states;
        actorStateSize_ = stateSize;
        batchStates_.assign(settings_.minibatch, nullptr);
        sequences_.clear();
        sequences_.reserve(Agents() * ((TeamSteps() + length - 1) / length));
    }

    /**
     * @brief Samples one action per agent from actor outputs the client already computed.
     * @param observations One row per agent (stored for training); may be null for an absent row.
     * @param means Actor outputs of those observations, `Agents() * OutputSize()` values (one
     *        mean per action when every action is Gaussian).
     * @param critics Centralized critic input of each agent at this step; may be null for an absent row.
     * @param presence Of each row. A destroyed agent still acts (its action is ignored by the
     *        simulation) and shares the return, but does not train the actor. An absent row
     *        draws no action (its actions are zero) and is left out of the update.
     * @param actions Receives one sampled action per agent, `Agents() * ActionSize()` values.
     * @throws std::logic_error when the previous step has no feedback yet.
     * @throws std::runtime_error for a non-finite actor output, deviation or sample (agent named).
     */
    void ChooseActionsFromMeans(float const* const* observations, float const* means, float const* const* critics,
        AgentPresence const* presence, float* actions)
    {
        if (pending_)
        {
            throw std::logic_error("PPOKit hosted trainer: ChooseActions needs the previous Observe");
        }
        ReadLogStd();
        DistributionRandom draws{random_};
        for (std::size_t agent = 0; agent < Agents(); ++agent)
        {
            auto& row = rollout_.Current(agent);
            row.member = presence[agent] != AgentPresence::Absent;
            row.learnable = presence[agent] == AgentPresence::Active;
            row.logProbability = 0.F;
            float* const agentActions = actions + agent * actionSize_;
            if (!row.member)
            {
                std::fill_n(agentActions, actionSize_, 0.F);
                continue;
            }
            std::copy_n(observations[agent], observationSize_, row.observation.begin());
            std::copy_n(critics[agent], row.critic.size(), row.critic.begin());
            float const* const outputs = means + agent * outputSize_;
            RequireValidOutputs(outputs, agent);
            distribution_.Bind(distribution_.RowOutputs(outputs, logStd_.data()), row.observation.data());
            row.logProbability = distribution_.Sample(draws, row.action.data());
            for (std::size_t component = 0; component < actionSize_; ++component)
            {
                if (!std::isfinite(row.action[component]))
                {
                    throw std::runtime_error(
                        "PPOKit hosted trainer: non-finite action for agent " + std::to_string(agent));
                }
                agentActions[component] = row.action[component];
            }
        }
        pending_ = true;
    }

    /** @brief Same as ChooseActionsFromMeans, the actor outputs computed by the models. */
    void ChooseActions(float const* const* observations, float const* const* critics,
        AgentPresence const* presence, float* actions)
    {
        models_.ActorMeans(observations, Agents(), teamOutputs_.data());
        ChooseActionsFromMeans(observations, teamOutputs_.data(), critics, presence, actions);
    }

    /**
     * @brief Deterministic action of each agent (evaluation, inference): Gaussian means, the
     *        likelier Bernoulli decision, the most likely category.
     * @param observations One row per agent; a null row gives a zero action.
     * @param actions Receives `Agents() * ActionSize()` values. Nothing is recorded.
     */
    void ChooseDeterministicActions(float const* const* observations, float* actions)
    {
        models_.ActorMeans(observations, Agents(), teamOutputs_.data());
        ChooseDeterministicActionsFromMeans(observations, teamOutputs_.data(), actions);
    }

    /**
     * @brief Same as ChooseDeterministicActions, from actor outputs the client already
     *        computed (`Agents() * OutputSize()` values), e.g. those of an actor with memory.
     */
    void ChooseDeterministicActionsFromMeans(float const* const* observations, float const* means, float* actions)
    {
        ReadLogStd();
        for (std::size_t agent = 0; agent < Agents(); ++agent)
        {
            float* const agentActions = actions + agent * actionSize_;
            if (observations[agent] == nullptr)
            {
                std::fill_n(agentActions, actionSize_, 0.F);
                continue;
            }
            float const* const outputs = means + agent * outputSize_;
            distribution_.Bind(distribution_.RowOutputs(outputs, logStd_.data()), observations[agent]);
            distribution_.Mode(agentActions);
        }
    }

    /**
     * @brief Feedback of the step: next critic inputs, rewards and episode ends. Absent rows'
     *        critic inputs (may be null) and rewards are ignored.
     * @return True when this step filled the rollout and an update ran (see LastUpdate).
     * @throws std::logic_error without a pending ChooseActions.
     * @throws std::runtime_error when the update meets a non-finite objective, actor gradient
     *         or value error; the minibatch that met it sends nothing to the models.
     * @details An update that throws (a non-finite value, a hook) is not counted and its
     * statistics are cleared. With models that can undo an update (HasUpdateRollback), the
     * minibatches already applied are undone too: weights and optimizers are those of before
     * the update, so the host may still save or serve the last good policy. Other models keep
     * the steps already applied. Either way the rollout stays full and the client's random
     * generator has advanced: the trainer is not meant to resume after such a failure.
     */
    bool Observe(float const* const* nextCritics, float const* rewards, StepEnd const* ends)
    {
        if (!pending_)
        {
            throw std::logic_error("PPOKit hosted trainer: Observe needs ChooseActions first");
        }
        for (std::size_t agent = 0; agent < Agents(); ++agent)
        {
            auto& row = rollout_.Current(agent);
            row.end = ends[agent];
            if (!row.member)
            {
                row.reward = 0.F;
                continue;
            }
            std::copy_n(nextCritics[agent], row.nextCritic.size(), row.nextCritic.begin());
            row.reward = rewards[agent];
        }
        rollout_.EndTeamStep();
        pending_ = false;
        if (!rollout_.Full())
        {
            return false;
        }
        Update();
        rollout_.Clear();
        return true;
    }

    /** @brief Forgets an action without feedback (the simulation was reset mid-step). */
    void AbortPendingStep() noexcept { pending_ = false; }

    /** @brief Rows of the rollout, for a client's diagnostics or tests. */
    Rollout const& RolloutRows() const noexcept { return rollout_; }

private:
    static TeamPpoSettings Checked(TeamPpoSettings const& settings)
    {
        // Comparisons are written so that a NaN fails them.
        bool const valid = settings.gamma >= 0.F && settings.gamma <= 1.F && settings.lambda >= 0.F
            && settings.lambda <= 1.F && settings.clip > 0.F && std::isfinite(settings.clip)
            && settings.entropyCoefficient >= 0.F && std::isfinite(settings.entropyCoefficient)
            && std::isfinite(settings.targetKl) && settings.targetKl >= 0.F && settings.epochs > 0
            && settings.minibatch > 0;
        if (!valid)
        {
            throw std::invalid_argument("PPOKit hosted trainer: invalid PPO settings");
        }
        return settings;
    }

    /** @brief Runs one update; a failure leaves no counted update, no statistics and, when the models allow it, no weight change. */
    void Update()
    {
        if constexpr (HasUpdateRollback<Models>::value)
        {
            models_.BeginUpdate();
        }
        try
        {
            RunUpdate();
        }
        catch (...)
        {
            if constexpr (HasUpdateRollback<Models>::value)
            {
                models_.RollbackUpdate();
            }
            statistics_ = {};
            throw;
        }
    }

    /** @brief Critic baselines, advantages, then the PPO epochs. */
    void RunUpdate()
    {
        statistics_ = {};
        approximateKlSum_ = 0.0;
        std::size_t const members = rollout_.CollectMembers();
        if (members == 0)
        {
            throw std::logic_error("PPOKit hosted trainer: a rollout without any agent of an episode");
        }
        Notify(hooks_.began, updates_ + 1, members);
        EvaluateBaselines();
        Notify(hooks_.baselinesDone);
        statistics_.explainedVariance = PpoUpdateEngine::Prepare(rollout_, settings_.gamma, settings_.lambda,
            [this](std::size_t learnable) {
                statistics_.advantageAbsMean = rollout_.MeanAbsoluteLearnableAdvantage();
                statistics_.learnableRows = learnable;
                statistics_.criticRows = rollout_.MemberCount();
            });
        Notify(hooks_.advantagesDone);
        PpoSampleCounts const counts = sequenceLength_ != 0
            ? RunSequenceEpochs()
            : updateEngine_.RunEpochs(settings_.epochs, settings_.minibatch,
                  [this](auto& order) { random_.Shuffle(order); },
                  [](std::size_t) {},
                  [this](std::size_t start, std::size_t end) { return TrainMinibatch(start, end); },
                  [this](std::size_t epoch) { Notify(hooks_.epochDone, epoch); });
        PpoUpdateEngine::Finalize(statistics_, counts);
        ReportApproximateKl(counts.actor);
        MeasureActionStd();
        statistics_.update = ++updates_;
        Notify(hooks_.finished, statistics_);
    }

    /**
     * @brief The client's generator as the action distribution draws from it.
     * @details A Bernoulli decision compares one uniform draw with its probability. Uniform is
     * only reached with Bernoulli or categorical heads, which the constructor accepts only
     * when the generator provides it.
     */
    struct DistributionRandom final
    {
        Random& random;

        float Normal(float mean, float deviation) { return random.Normal(mean, deviation); }
        bool Bernoulli(float probability) { return Uniform() < probability; }
        float Uniform()
        {
            if constexpr (HasUniformDraw<Random>::value)
            {
                return random.Uniform();
            }
            else
            {
                throw std::logic_error("PPOKit hosted trainer: the generator has no Uniform()");
            }
        }
    };

    /** @brief Log standard deviations of the Gaussian components, as the models hold them now. */
    void ReadLogStd()
    {
        for (std::size_t component = 0; component < logStd_.size(); ++component)
        {
            logStd_[component] = models_.LogStd(component);
        }
    }

    /** @brief Refuses a row of actor outputs that cannot define a distribution (agent named). */
    void RequireValidOutputs(float const* outputs, std::size_t agent) const
    {
        for (std::size_t component = 0; component < logStd_.size(); ++component)
        {
            float const deviation = std::exp(logStd_[component]);
            if (!std::isfinite(outputs[component]) || !std::isfinite(deviation) || deviation <= 0.F)
            {
                throw std::runtime_error(
                    "PPOKit hosted trainer: invalid Gaussian distribution for agent " + std::to_string(agent));
            }
        }
        for (std::size_t output = logStd_.size(); output < outputSize_; ++output)
        {
            if (!std::isfinite(outputs[output]))
            {
                throw std::runtime_error(
                    "PPOKit hosted trainer: non-finite actor logit for agent " + std::to_string(agent));
            }
        }
    }

    template<typename Hook, typename... Arguments>
    static void Notify(Hook const& hook, Arguments const&... arguments)
    {
        if (hook)
        {
            hook(arguments...);
        }
    }

    /** @brief Train available actor rows and all critic rows, preserving the fixed padded model batch. */
    std::size_t TrainMinibatch(std::size_t start, std::size_t end)
    {
        SelectBatch(start);
        std::size_t const learnable = CountLearnable();
        if (learnable != 0)
        {
            TrainActor(learnable);
        }
        TrainCritic(end - start);
        return learnable;
    }

    /**
     * @brief The epochs of an actor with memory: shuffled sequences instead of shuffled rows,
     *        minibatches of whole sequences (UseActorSequences).
     */
    PpoSampleCounts RunSequenceEpochs()
    {
        ListSequences();
        updateEngine_.ResetOrder(sequences_.size());
        sequenceRowsTrained_ = 0;
        PpoSampleCounts counts = updateEngine_.RunEpochs(settings_.epochs, settings_.minibatch / sequenceLength_,
            [this](auto& order) { random_.Shuffle(order); },
            [](std::size_t) {},
            [this](std::size_t start, std::size_t end) { return TrainSequenceMinibatch(start, end); },
            [this](std::size_t epoch) { Notify(hooks_.epochDone, epoch); });
        // The engine counted sequences: the value loss is a mean over rows.
        counts.critic = sequenceRowsTrained_;
        return counts;
    }

    /**
     * @brief Lists the sequences of the full rollout that hold a member row: sequence
     *        `chunk * Agents() + agent` is the steps `chunk * length ..` of that agent.
     */
    void ListSequences()
    {
        sequences_.clear();
        std::size_t const chunks = (TeamSteps() + sequenceLength_ - 1) / sequenceLength_;
        for (std::size_t sequence = 0; sequence < chunks * Agents(); ++sequence)
        {
            std::size_t const agent = sequence % Agents();
            std::size_t const first = (sequence / Agents()) * sequenceLength_;
            std::size_t const last = std::min(first + sequenceLength_, TeamSteps());
            bool member = false;
            for (std::size_t step = first; step < last && !member; ++step)
            {
                member = rollout_[step * Agents() + agent].member;
            }
            if (member)
            {
                sequences_.push_back(sequence);
            }
        }
    }

    /**
     * @brief One actor step and one critic step on the sequences at positions `start .. end`
     *        of the shuffled order; returns the number of actor samples.
     */
    std::size_t TrainSequenceMinibatch(std::size_t start, std::size_t end)
    {
        std::size_t const rows = SelectSequences(start, end);
        std::size_t const learnable = CountLearnable();
        if (learnable != 0)
        {
            TrainActorSequences(learnable);
        }
        TrainCritic(rows);
        sequenceRowsTrained_ += rows;
        return learnable;
    }

    /**
     * @brief Gathers the member rows of the sequences at positions `start .. end`, one
     *        sequence after the other, each in time order, with the state each row starts from
     *        (null: it continues the row before it); pads the minibatch with null rows.
     * @return The rows gathered, at least one per sequence and at most the minibatch.
     */
    std::size_t SelectSequences(std::size_t start, std::size_t end)
    {
        std::size_t rows = 0;
        for (std::size_t position = start; position < end; ++position)
        {
            std::size_t const sequence = sequences_[updateEngine_.IndexAt(position)];
            std::size_t const agent = sequence % Agents();
            std::size_t const first = (sequence / Agents()) * sequenceLength_;
            std::size_t const last = std::min(first + sequenceLength_, TeamSteps());
            bool continues = false;
            for (std::size_t step = first; step < last; ++step)
            {
                std::size_t const index = step * Agents() + agent;
                auto* const transition = &rollout_[index];
                if (!transition->member)
                {
                    // The agent is not of this episode: the memory of the next one starts afresh.
                    continues = false;
                    continue;
                }
                // `continues` holds only after an earlier step of the sequence: `index - Agents()` exists.
                bool const starts = !continues || EndsEpisode(rollout_[index - Agents()].end);
                batchRows_[rows] = transition;
                batchInputs_[rows] = transition->observation.data();
                batchCritics_[rows] = transition->critic.data();
                batchStates_[rows] = starts ? actorStates_ + index * actorStateSize_ : nullptr;
                continues = true;
                ++rows;
            }
        }
        for (std::size_t row = rows; row < settings_.minibatch; ++row)
        {
            batchRows_[row] = nullptr;
            batchInputs_[row] = nullptr;
            batchCritics_[row] = nullptr;
            batchStates_[row] = nullptr;
        }
        return rows;
    }

    /** @brief TrainActor on the sequences gathered by SelectSequences: the actor runs them in time order. */
    void TrainActorSequences(std::size_t batchLearnable)
    {
        if constexpr (HasSequenceActor<Models>::value)
        {
            models_.ActorForwardSequences(batchInputs_.data(), batchStates_.data(), settings_.minibatch,
                batchOutputs_.data());
        }
        StepActor(batchLearnable);
    }

    /** @brief V(critic) and V(nextCritic) of every member row, with this update's critic. */
    void EvaluateBaselines()
    {
        updateEngine_.ResetOrder(rollout_.MemberCount());
        for (std::size_t offset = 0; offset < updateEngine_.Size(); offset += settings_.minibatch)
        {
            SelectBatch(offset);
            for (bool const next : {false, true})
            {
                for (std::size_t row = 0; row < settings_.minibatch; ++row)
                {
                    auto const* const transition = batchRows_[row];
                    batchCritics_[row] = transition == nullptr
                        ? nullptr
                        : (next ? transition->nextCritic.data() : transition->critic.data());
                }
                models_.CriticValues(batchCritics_.data(), settings_.minibatch, batchValues_.data());
                for (std::size_t row = 0; row < settings_.minibatch; ++row)
                {
                    auto* const transition = batchRows_[row];
                    if (transition != nullptr)
                    {
                        (next ? transition->nextValue : transition->value) = batchValues_[row];
                    }
                }
            }
        }
    }

    /** @brief Member rows `offset .. offset + minibatch` of the current order; null past the end. */
    void SelectBatch(std::size_t offset)
    {
        for (std::size_t row = 0; row < settings_.minibatch; ++row)
        {
            std::size_t const position = offset + row;
            auto* const transition =
                position < updateEngine_.Size() ? &rollout_[rollout_.Member(updateEngine_.IndexAt(position))] : nullptr;
            batchRows_[row] = transition;
            batchInputs_[row] = transition == nullptr ? nullptr : transition->observation.data();
            batchCritics_[row] = transition == nullptr ? nullptr : transition->critic.data();
        }
    }

    std::size_t CountLearnable() const noexcept
    {
        std::size_t count = 0;
        for (auto const* const transition : batchRows_)
        {
            count += transition != nullptr && transition->learnable ? 1 : 0;
        }
        return count;
    }

    /** @brief Clipped surrogate on the available rows, mean over them, then one actor step. */
    void TrainActor(std::size_t batchLearnable)
    {
        models_.ActorForward(batchInputs_.data(), settings_.minibatch, batchOutputs_.data());
        StepActor(batchLearnable);
    }

    /**
     * @brief The clipped surrogate of the learnable rows of the batch whose actor outputs were
     *        just computed (batchOutputs_), mean over them, then one actor step.
     */
    void StepActor(std::size_t batchLearnable)
    {
        std::fill(outputGradients_.begin(), outputGradients_.end(), 0.F);
        std::fill(logStdGradients_.begin(), logStdGradients_.end(), 0.F);
        ReadLogStd();
        // Mean over the learnable samples of the minibatch, for the surrogate and the entropy bonus.
        float const entropyWeight = settings_.entropyCoefficient / static_cast<float>(batchLearnable);
        float sampledKl = 0.F;
        for (std::size_t row = 0; row < settings_.minibatch; ++row)
        {
            auto const* const transition = batchRows_[row];
            if (transition == nullptr || !transition->learnable)
            {
                continue;
            }
            distribution_.Bind(distribution_.RowOutputs(&batchOutputs_[row * outputSize_], logStd_.data()),
                transition->observation.data());
            float const logProbability = distribution_.LogProbability(transition->action.data());
            auto const surrogate = core::EvaluateClippedSurrogate(
                logProbability, transition->logProbability, transition->advantage, settings_.clip);
            if (!std::isfinite(surrogate.objective))
            {
                // Refused before any gradient reaches the models: a NaN would corrupt their weights.
                throw std::runtime_error("PPOKit hosted trainer: non-finite PPO objective");
            }
            statistics_.policyLoss -= surrogate.objective;
            // The objective is finite, so the log-ratio is a number within its bound: the term
            // is finite and its sum cannot overflow a double.
            approximateKlSum_ += core::ApproximateKl(static_cast<double>(surrogate.logRatio));
            if (settings_.targetKl > 0.F)
            {
                sampledKl += core::SampledKl(surrogate.logRatio) / static_cast<float>(batchLearnable);
            }
            statistics_.clipFraction += surrogate.outsideClipRange ? 1.F : 0.F;
            float const logProbabilityGradient =
                surrogate.logProbabilityGradient / static_cast<float>(batchLearnable);
            distribution_.Differentiate(transition->action.data(), logProbabilityGradient, entropyWeight, 1.F,
                statistics_.entropy);
            CollectActorGradients(row);
        }
        // The sums of |gradient| are finite only when every gradient is: a head output the
        // objective did not catch (an infinite mean, whose bounded ratio is finite) stops here.
        if (!std::isfinite(statistics_.actorDerivativeL1) || !std::isfinite(statistics_.logStdGradientL1))
        {
            throw std::runtime_error("PPOKit hosted trainer: non-finite actor gradient");
        }
        // The critic still learns when the policy has moved beyond the target KL.
        if (!core::ActorStepAllowed(sampledKl, settings_.targetKl))
        {
            ++statistics_.actorKlSkips;
            return;
        }
        models_.ActorBackwardAndStep(outputGradients_.data(), logStdGradients_.data());
    }

    /**
     * @brief Stores the gradients the action distribution just computed for batch row `row`.
     * @details The actor outputs take the row's gradients (means, then logits); the learned
     * log standard deviations are shared by every row, so theirs accumulate.
     */
    void CollectActorGradients(std::size_t row)
    {
        float* const rowGradients = &outputGradients_[row * outputSize_];
        std::size_t const gaussian = distribution_.GaussianSize();
        std::size_t const bernoulli = distribution_.BernoulliSize();
        for (std::size_t component = 0; component < gaussian; ++component)
        {
            float const meanGradient = distribution_.MeanGradients()[component];
            rowGradients[component] = meanGradient;
            statistics_.actorDerivativeL1 += std::abs(meanGradient);
            float const logStdGradient = distribution_.LogStdGradients()[component];
            logStdGradients_[component] += logStdGradient;
            statistics_.logStdGradientL1 += std::abs(logStdGradient);
        }
        for (std::size_t component = 0; component < bernoulli; ++component)
        {
            float const logitGradient = distribution_.BernoulliGradients()[component];
            rowGradients[gaussian + component] = logitGradient;
            statistics_.actorDerivativeL1 += std::abs(logitGradient);
        }
        for (std::size_t logit = 0; logit < distribution_.CategoricalLogits(); ++logit)
        {
            float const logitGradient = distribution_.CategoricalGradients()[logit];
            rowGradients[gaussian + bernoulli + logit] = logitGradient;
            statistics_.actorDerivativeL1 += std::abs(logitGradient);
        }
    }

    /** @brief Squared error to the value target on every row, mean over them, one critic step. */
    void TrainCritic(std::size_t criticRows)
    {
        models_.CriticForward(batchCritics_.data(), settings_.minibatch, batchValues_.data());
        std::fill(valueGradients_.begin(), valueGradients_.end(), 0.F);
        for (std::size_t row = 0; row < settings_.minibatch; ++row)
        {
            auto const* const transition = batchRows_[row];
            if (transition == nullptr)
            {
                continue;
            }
            float const difference = batchValues_[row] - transition->valueTarget;
            if (!std::isfinite(difference))
            {
                throw std::runtime_error("PPOKit hosted trainer: non-finite value error");
            }
            statistics_.valueLoss += difference * difference;
            float const gradient = 2.F * difference / static_cast<float>(criticRows);
            valueGradients_[row] = gradient;
            statistics_.criticDerivativeL1 += std::abs(gradient);
        }
        models_.CriticBackwardAndStep(valueGradients_.data());
    }

    /**
     * @brief Reports the approximate KL of the update: the mean of its terms over the actor samples.
     * @details Each term is the common estimate r - 1 - log r (core::ApproximateKl), computed
     * and summed in double: in float, r - 1 - log r loses every digit near r = 1, where a
     * healthy update lives. Only the reported statistic uses it; the KL guard compares the
     * sampled KL, which is unchanged.
     * @param actorSamples Learnable rows the update trained the actor on (0: nothing to report).
     */
    void ReportApproximateKl(std::size_t actorSamples) noexcept
    {
        if (actorSamples != 0)
        {
            statistics_.approximateKl = static_cast<float>(approximateKlSum_ / static_cast<double>(actorSamples));
        }
    }

    /** @brief Mean deviation of the Gaussian actions after the common update has finished (0 without any). */
    void MeasureActionStd()
    {
        std::size_t const gaussian = distribution_.GaussianSize();
        if (gaussian == 0)
        {
            return;
        }
        float deviation = 0.F;
        for (std::size_t component = 0; component < gaussian; ++component)
        {
            deviation += std::exp(models_.LogStd(component));
        }
        statistics_.actionStdMean = deviation / static_cast<float>(gaussian);
    }

    Models& models_;
    Random& random_;
    TeamPpoSettings settings_;
    std::size_t observationSize_;
    std::size_t actionSize_;
    /** @brief Joint distribution of one agent's action, bound row by row. */
    heads::ActionDistribution<float> distribution_;
    std::size_t outputSize_;
    Rollout rollout_;
    PpoUpdateEngine updateEngine_;
    std::vector<float const*> batchInputs_;
    std::vector<float const*> batchCritics_;
    std::vector<typename Rollout::Row*> batchRows_;
    std::vector<float> batchOutputs_;
    std::vector<float> outputGradients_;
    /** @brief Log standard deviation of each Gaussian component, read from the models before use. */
    std::vector<float> logStd_;
    std::vector<float> logStdGradients_;
    std::vector<float> batchValues_;
    std::vector<float> valueGradients_;
    std::vector<float> teamOutputs_;
    TeamUpdateStatistics statistics_;
    /** @brief Sum of the approximate KL terms of the update in progress (ReportApproximateKl). */
    double approximateKlSum_ = 0.0;
    HostedUpdateHooks hooks_;
    std::uint64_t updates_ = 0;
    bool pending_ = false;
    /** @brief Steps of a sequence of an actor with memory; 0: rows are shuffled one by one. */
    std::size_t sequenceLength_ = 0;
    /** @brief The client's recorded actor states, `actorStateSize_` values per row of the rollout. */
    float const* actorStates_ = nullptr;
    std::size_t actorStateSize_ = 0;
    /** @brief Per row of the minibatch: the state it starts from, or null when it continues the row before. */
    std::vector<float const*> batchStates_;
    /** @brief The sequences of the rollout that hold a member row (ListSequences). */
    std::vector<std::size_t> sequences_;
    /** @brief Rows of the sequence minibatches trained by the update in progress. */
    std::size_t sequenceRowsTrained_ = 0;
};

} // namespace ppokit::runtime
