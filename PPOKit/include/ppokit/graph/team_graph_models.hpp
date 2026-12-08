/**
 * @file PPOKit/include/ppokit/graph/team_graph_models.hpp
 * @brief Actor and critic block graphs for the hosted MAPPO trainer.
 * @details Implements the Models interface of ppokit::runtime::HostedTrainer with PPOKit
 * graphs (ppokit.graph/2): the actor reads the observation and ends in its action heads
 * (a Gaussian head by default; Bernoulli and categorical heads with heads::ActionHeads),
 * the critic reads the centralized critic input of task.json and ends in a value. Each
 * network has its own Adam; the log-std of the Gaussian head is clamped after each step.
 *
 * @code
 * auto const task = ppokit::schema::LoadTaskSchema("task.json");
 * auto const graphs = ppokit::schema::LoadBlockGraph("graph.json", task);
 * ppokit::graph::TeamGraphModels models(ppokit::schema::BuildGraph(graphs.actor),
 *     ppokit::schema::BuildGraph(graphs.critic), ppokit::schema::MakeInputSlices(graphs.actor, "actor", task),
 *     ppokit::schema::MakeCriticInputSlices(graphs.critic, task), settings, observationSize, criticSize,
 *     actionSize);
 * @endcode
 *
 * The rows the trainer passes go through the graphs in batches of at most BatchRows rows,
 * the padding rows left out. A batch computes what its rows compute one by one, bit for bit
 * (ppokit/graph/graph.hpp), so the batches change the speed and nothing else. The graphs
 * keep the state of one batch: a training backward runs each batch forward again before
 * differentiating it. Not thread-safe.
 *
 * An actor with a memory (a gru block, ActorStateSize() above zero) is run from states the
 * caller holds, one per row: ActorMeansFromStates and ActorMeansAndFeaturesFromStates for the
 * steps of a collection or of a policy (every row starts from its state and the states after
 * the step are returned), ActorForwardSequences for training (the rows of a sequence continue
 * one another and the gradient goes back in time inside it; a batch then holds whole
 * sequences, see ReserveSequences). An actor without memory takes none of these paths.
 */
#pragma once

#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/graph/probes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::graph {

class TeamGraphModels final
{
public:
    /**
     * @param settings Learning rates, Adam arithmetic, initial log-std and its bounds, and the
     *        seed of the weights.
     * @param observationSize, criticSize, actionSize Values of one agent's observation,
     *        centralized critic input and action (task.json).
     * @throws std::invalid_argument when the graphs do not fit the sizes.
     */
    TeamGraphModels(Graph actor, Graph critic, std::vector<InputSlice> actorInputs,
        std::vector<InputSlice> criticInputs, core::PpoSettings const& settings, std::size_t observationSize,
        std::size_t criticSize, std::size_t actionSize)
        : TeamGraphModels(std::move(actor), std::move(critic), std::move(actorInputs), std::move(criticInputs),
              settings, observationSize, criticSize, actionSize, heads::GaussianActionHeads(actionSize))
    {
    }

    /**
     * @param heads Action component of each actor head output, for actions that are not all
     *        Gaussian: the actor then has one head per family used, in the order Gaussian,
     *        Bernoulli, categorical.
     */
    TeamGraphModels(Graph actor, Graph critic, std::vector<InputSlice> actorInputs,
        std::vector<InputSlice> criticInputs, core::PpoSettings const& settings, std::size_t observationSize,
        std::size_t criticSize, std::size_t actionSize, heads::ActionHeads heads)
        : settings_(core::ValidatePpoSettings(settings)), observationSize_(observationSize),
          criticSize_(criticSize), actionSize_(actionSize), heads_(std::move(heads)), actor_(std::move(actor)),
          critic_(std::move(critic)), actorInputs_(std::move(actorInputs), observationSize),
          criticInputs_(std::move(criticInputs), criticSize)
    {
        RequireHeads();
        if (critic_.OutputCount() != 1 || critic_.OutputShape() != Shape::Vector(1))
        {
            throw std::invalid_argument("PPOKit team models: the critic outputs one value");
        }
        ReserveBatches();
        std::mt19937 rng(settings_.seed);
        actor_.Initialize(rng);
        critic_.Initialize(rng);
        if (head_ != nullptr)
        {
            std::fill(head_->LogStd().value.begin(), head_->LogStd().value.end(),
                static_cast<float>(settings_.initialLogStd));
        }
        actorOptimizer_ = std::make_unique<Adam>(actor_.Parameters(), AdamFor(settings_, settings_.actorLearningRate));
        criticOptimizer_ =
            std::make_unique<Adam>(critic_.Parameters(), AdamFor(settings_, settings_.criticLearningRate));
    }

    /** @brief Rows the graphs run at once: enough to share the per-pass work, small enough for the cache. */
    static constexpr std::size_t BatchRows = 64;

    std::size_t ObservationSize() const noexcept { return observationSize_; }
    std::size_t CriticSize() const noexcept { return criticSize_; }
    std::size_t ActionSize() const noexcept { return actionSize_; }
    /** @brief Values of one actor row: the outputs of every head, one head after the other. */
    std::size_t OutputSize() const noexcept { return outputSize_; }
    /** @brief Action component of each actor head output. */
    heads::ActionHeads const& Heads() const noexcept { return heads_; }

    /** @brief Learned log standard deviation of a Gaussian component (head order). */
    float LogStd(std::size_t component) const { return head_->LogStd().value.at(component); }

    /** @brief Actor outputs of each row (the means when every action is Gaussian); a null row gives zeros. */
    void ActorMeans(float const* const* observations, std::size_t rows, float* means)
    {
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t const batch = ForwardBatch(actor_, actorInputs_, observations, rows, next);
            for (std::size_t row = 0; row < batch; ++row)
            {
                CopyActorOutputs(row, means + batchSlots_[row] * outputSize_);
            }
        }
        ZeroNullRows(observations, rows, means, outputSize_);
    }

    /**
     * @brief ActorMeans, also copying the output of actor node `node` (a vector of `width`
     *        values) of each row into `features`, row after row; a null row gives zeros.
     */
    void ActorMeansAndFeatures(float const* const* observations, std::size_t rows, float* means, NodeId node,
        std::size_t width, float* features)
    {
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t const batch = ForwardBatch(actor_, actorInputs_, observations, rows, next);
            float const* const captured = actor_.OutputOf(node).values;
            for (std::size_t row = 0; row < batch; ++row)
            {
                CopyActorOutputs(row, means + batchSlots_[row] * outputSize_);
                std::copy(captured + row * width, captured + (row + 1) * width, features + batchSlots_[row] * width);
            }
        }
        ZeroNullRows(observations, rows, means, outputSize_);
        ZeroNullRows(observations, rows, features, width);
    }

    void CriticValues(float const* const* inputs, std::size_t rows, float* values)
    {
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t const batch = ForwardBatch(critic_, criticInputs_, inputs, rows, next);
            float const* const result = critic_.Output(0).values;
            for (std::size_t row = 0; row < batch; ++row)
            {
                values[batchSlots_[row]] = result[row];
            }
        }
        ZeroNullRows(inputs, rows, values, 1);
    }

    void ActorForward(float const* const* observations, std::size_t rows, float* means)
    {
        Remember(actorRows_, observations, rows);
        ActorMeans(observations, rows, means);
    }

    /** @brief Values of the state an actor with memory carries from a step to the next (0: no memory). */
    std::size_t ActorStateSize() const noexcept { return actor_.StateSize(); }

    /**
     * @brief Actors with memory: storage for training batches of whole sequences of up to
     *        `length` rows (ActorForwardSequences). Call it once, before the first pass.
     * @throws std::invalid_argument for an empty sequence.
     */
    void ReserveSequences(std::size_t length)
    {
        if (length == 0)
        {
            throw std::invalid_argument("PPOKit team models: a sequence holds at least one step");
        }
        sequenceRows_ = std::max(BatchRows, length);
        actor_.Reserve(sequenceRows_);
        actorInputs_.Reserve(sequenceRows_);
        batchRows_.assign(sequenceRows_, nullptr);
        batchSlots_.assign(sequenceRows_, 0);
        batchStates_.assign(sequenceRows_, nullptr);
        for (std::size_t head = 0; head < headWidths_.size(); ++head)
        {
            batchHeadGradients_[head].assign(sequenceRows_ * headWidths_[head], 0.F);
            headGradients_[head] = batchHeadGradients_[head].data();
        }
    }

    /**
     * @brief ActorMeans of an actor with memory: each non-null row starts from its state.
     * @param states One pointer per row: the ActorStateSize() values the row starts from
     *        (ignored for a null row).
     * @param nextStates Receives the state after the step of each non-null row, row after row
     *        (`rows * ActorStateSize()` values; the rows of null observations are left as they are).
     */
    void ActorMeansFromStates(float const* const* observations, float const* const* states, std::size_t rows,
        float* means, float* nextStates)
    {
        RunActorFromStates(observations, states, rows, means, nextStates, nullptr, 0, nullptr);
    }

    /**
     * @brief ActorMeansFromStates, also copying the output of actor node `node` (a vector of
     *        `width` values) of each row into `features`, row after row; a null row gives zeros.
     */
    void ActorMeansAndFeaturesFromStates(float const* const* observations, float const* const* states,
        std::size_t rows, float* means, float* nextStates, NodeId node, std::size_t width, float* features)
    {
        RunActorFromStates(observations, states, rows, means, nextStates, &node, width, features);
        ZeroNullRows(observations, rows, features, width);
    }

    /**
     * @brief Training forward of an actor with memory on sequences: the rows in time order,
     *        one sequence after the other, then the padding (null observations).
     * @param states One pointer per row: a row with a state starts a sequence from it (taken
     *        as a constant), a row with a null state continues the row before it.
     * @throws std::invalid_argument when the first row has no state, a sequence is longer
     *         than ReserveSequences allowed, or a row follows the padding.
     */
    void ActorForwardSequences(float const* const* observations, float const* const* states, std::size_t rows,
        float* means)
    {
        RequireSequences(observations, states, rows);
        Remember(actorRows_, observations, rows);
        Remember(actorStates_, states, rows);
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t const batch = ForwardSequenceBatch(next);
            for (std::size_t row = 0; row < batch; ++row)
            {
                CopyActorOutputs(row, means + batchSlots_[row] * outputSize_);
            }
        }
        ZeroNullRows(observations, rows, means, outputSize_);
    }

    /**
     * @brief Backpropagates d loss / d output of every remembered row, adds d loss / d log-std
     *        of the Gaussian head, one Adam step.
     */
    void ActorBackwardAndStep(float const* meanGradients, float const* logStdGradients)
    {
        actor_.ZeroGradients();
        BackpropagateActor(meanGradients);
        if (head_ != nullptr)
        {
            std::vector<float>& logStd = head_->LogStd().gradient;
            for (std::size_t component = 0; component < logStd.size(); ++component)
            {
                logStd[component] += logStdGradients[component];
            }
        }
        if (actorProbes_ != nullptr)
        {
            actorProbes_->ObserveGradients();
        }
        if (settings_.maxGradientNorm > 0.0)
        {
            actorOptimizer_->ClipGradientNorm(settings_.maxGradientNorm);
        }
        actorOptimizer_->Step();
        if (head_ == nullptr)
        {
            return;
        }
        for (float& value : head_->LogStd().value)
        {
            value = std::clamp(value, static_cast<float>(settings_.minimumLogStd),
                static_cast<float>(settings_.maximumLogStd));
        }
    }

    void CriticForward(float const* const* inputs, std::size_t rows, float* values)
    {
        Remember(criticRows_, inputs, rows);
        CriticValues(inputs, rows, values);
    }

    void CriticBackwardAndStep(float const* valueGradients)
    {
        critic_.ZeroGradients();
        BackpropagateCritic(valueGradients);
        if (criticProbes_ != nullptr)
        {
            criticProbes_->ObserveGradients();
        }
        if (settings_.maxGradientNorm > 0.0)
        {
            criticOptimizer_->ClipGradientNorm(settings_.maxGradientNorm);
        }
        criticOptimizer_->Step();
    }

    /**
     * @brief Remembers the weights and the optimizer states of both networks, before the first
     *        minibatch of an update. The buffers are reused: no allocation after the first call.
     */
    void BeginUpdate()
    {
        actorBackup_.Capture(*actorOptimizer_);
        criticBackup_.Capture(*criticOptimizer_);
    }

    /**
     * @brief Puts back what BeginUpdate remembered: an update interrupted by an exception then
     *        leaves the actor, the critic, the log standard deviations and both optimizers as
     *        they were. Does nothing without a BeginUpdate since the last call.
     */
    void RollbackUpdate() noexcept
    {
        actorBackup_.Restore();
        criticBackup_.Restore();
    }

    /**
     * @brief Probes fed by every training row and step (null: off, the default).
     * @details The trainer does not tell the models about epochs, so the probes see every
     * epoch of an update; reset them before the update to probe.
     */
    void SetProbes(GraphProbes* actor, GraphProbes* critic) noexcept
    {
        actorProbes_ = actor;
        criticProbes_ = critic;
    }

    Graph& Actor() noexcept { return actor_; }
    Graph& Critic() noexcept { return critic_; }
    /** @brief Optimizers, for checkpoints. */
    Adam& ActorOptimizer() noexcept { return *actorOptimizer_; }
    Adam& CriticOptimizer() noexcept { return *criticOptimizer_; }

private:
    /**
     * @brief Checks that the actor ends in one head per action family, in the order Gaussian,
     *        Bernoulli, categorical, each with the outputs its components need.
     */
    void RequireHeads()
    {
        heads::ActionDistribution<float> const distribution(heads_, actionSize_, observationSize_);
        struct Family final
        {
            HeadKind kind;
            std::size_t outputs;
            char const* name;
        };
        Family const families[] = {{HeadKind::Gaussian, distribution.GaussianSize(), "Gaussian"},
            {HeadKind::Bernoulli, distribution.BernoulliSize(), "Bernoulli"},
            {HeadKind::Categorical, distribution.CategoricalLogits(), "categorical"}};
        std::size_t output = 0;
        for (Family const& family : families)
        {
            if (family.outputs == 0)
            {
                continue;
            }
            HeadNode* const head =
                output < actor_.OutputCount() ? dynamic_cast<HeadNode*>(&actor_.At(actor_.OutputId(output))) : nullptr;
            if (head == nullptr || head->Kind() != family.kind || head->OutputShape() != Shape::Vector(family.outputs))
            {
                throw std::invalid_argument(std::string("PPOKit team models: the actor must end in one ")
                    + family.name + " head of " + std::to_string(family.outputs) + " outputs");
            }
            if (family.kind == HeadKind::Gaussian)
            {
                head_ = head;
            }
            headWidths_.push_back(family.outputs);
            ++output;
        }
        if (output != actor_.OutputCount())
        {
            throw std::invalid_argument("PPOKit team models: the actor has a head without any action");
        }
        if (head_ != nullptr && head_->StateDependentLogStd())
        {
            throw std::invalid_argument("PPOKit team models: the log-std of the Gaussian head is learned "
                                        "(\"log_std\": \"state\" is for single-agent learners)");
        }
        outputSize_ = distribution.OutputSize();
    }

    /** @brief Storage of the batches, once: the graphs, their inputs and the gathered gradients. */
    void ReserveBatches()
    {
        actor_.Reserve(BatchRows);
        critic_.Reserve(BatchRows);
        actorInputs_.Reserve(BatchRows);
        criticInputs_.Reserve(BatchRows);
        batchRows_.assign(BatchRows, nullptr);
        batchSlots_.assign(BatchRows, 0);
        batchStates_.assign(BatchRows, nullptr);
        batchValueGradients_.assign(BatchRows, 0.F);
        batchHeadGradients_.resize(headWidths_.size());
        headGradients_.assign(headWidths_.size(), nullptr);
        for (std::size_t head = 0; head < headWidths_.size(); ++head)
        {
            batchHeadGradients_[head].assign(BatchRows * headWidths_[head], 0.F);
            headGradients_[head] = batchHeadGradients_[head].data();
        }
    }

    /**
     * @brief Forward pass of the next batch of `rows`: its non-null rows from `next` on, at
     *        most BatchRows of them.
     * @param next First row to read; moved past the rows this batch read, null ones included.
     * @return The rows of the batch (none when only null rows were left); batchSlots_ tells
     *         which of `rows` each one is.
     */
    std::size_t ForwardBatch(Graph& network, InputBinder& inputs, float const* const* rows, std::size_t count,
        std::size_t& next)
    {
        std::size_t batch = 0;
        for (; next < count && batch < BatchRows; ++next)
        {
            if (rows[next] != nullptr)
            {
                batchRows_[batch] = rows[next];
                batchSlots_[batch] = next;
                ++batch;
            }
        }
        if (batch != 0)
        {
            network.Forward(inputs.BindRows(batchRows_.data(), batch), batch);
        }
        return batch;
    }

    /** @brief A null row (padding) gives zeros. */
    static void ZeroNullRows(float const* const* rows, std::size_t count, float* outputs, std::size_t width) noexcept
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            if (rows[row] == nullptr)
            {
                std::fill(outputs + row * width, outputs + (row + 1) * width, 0.F);
            }
        }
    }

    /** @brief Copies the outputs of every actor head for row `row` of the last batch, one head after the other. */
    void CopyActorOutputs(std::size_t row, float* outputs) const
    {
        for (std::size_t head = 0; head < headWidths_.size(); ++head)
        {
            float const* const values = actor_.Output(head).values + row * headWidths_[head];
            outputs = std::copy(values, values + headWidths_[head], outputs);
        }
    }

    /** @brief Runs each batch of the remembered actor rows again, then backward with the gradients of its heads. */
    void BackpropagateActor(float const* gradients)
    {
        // The rows remembered by ActorForwardSequences run again as whole sequences.
        bool const sequences = !actorStates_.empty();
        std::size_t next = 0;
        while (next < actorRows_.size())
        {
            std::size_t const batch = sequences
                ? ForwardSequenceBatch(next)
                : ForwardBatch(actor_, actorInputs_, actorRows_.data(), actorRows_.size(), next);
            if (batch == 0)
            {
                continue;
            }
            if (actorProbes_ != nullptr)
            {
                actorProbes_->ObserveForward();
            }
            for (std::size_t row = 0; row < batch; ++row)
            {
                float const* headGradient = gradients + batchSlots_[row] * outputSize_;
                for (std::size_t head = 0; head < headWidths_.size(); ++head)
                {
                    std::copy(headGradient, headGradient + headWidths_[head],
                        &batchHeadGradients_[head][row * headWidths_[head]]);
                    headGradient += headWidths_[head];
                }
            }
            actor_.Backward(headGradients_.data(), headGradients_.size());
        }
    }

    /**
     * @brief The steps of an actor with memory: batches of non-null rows, each row from its
     *        state; means, states after the step and, with `node`, the output of that node.
     */
    void RunActorFromStates(float const* const* observations, float const* const* states, std::size_t rows,
        float* means, float* nextStates, NodeId const* node, std::size_t width, float* features)
    {
        std::size_t const stateSize = actor_.StateSize();
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t batch = 0;
            for (; next < rows && batch < BatchRows; ++next)
            {
                if (observations[next] != nullptr)
                {
                    batchRows_[batch] = observations[next];
                    batchStates_[batch] = states[next];
                    batchSlots_[batch] = next;
                    ++batch;
                }
            }
            if (batch == 0)
            {
                continue;
            }
            actor_.BindStates(batchStates_.data());
            actor_.Forward(actorInputs_.BindRows(batchRows_.data(), batch), batch);
            float const* const captured = node == nullptr ? nullptr : actor_.OutputOf(*node).values;
            for (std::size_t row = 0; row < batch; ++row)
            {
                std::size_t const slot = batchSlots_[row];
                CopyActorOutputs(row, means + slot * outputSize_);
                actor_.ReadStates(row, nextStates + slot * stateSize);
                if (captured != nullptr)
                {
                    std::copy(captured + row * width, captured + (row + 1) * width, features + slot * width);
                }
            }
        }
        ZeroNullRows(observations, rows, means, outputSize_);
    }

    /** @brief Checks the rows of ActorForwardSequences: sequences that fit a batch, then only padding. */
    void RequireSequences(float const* const* observations, float const* const* states, std::size_t rows) const
    {
        if (sequenceRows_ == 0)
        {
            throw std::invalid_argument("PPOKit team models: sequences need ReserveSequences first");
        }
        std::size_t length = 0;
        bool padding = false;
        for (std::size_t row = 0; row < rows; ++row)
        {
            if (observations[row] == nullptr)
            {
                padding = true;
                continue;
            }
            length = states[row] != nullptr ? 1 : length + 1;
            if (padding || (row == 0 && states[row] == nullptr) || length > sequenceRows_)
            {
                throw std::invalid_argument("PPOKit team models: the rows of an actor with memory are whole "
                                            "sequences of at most " + std::to_string(sequenceRows_)
                    + " steps, each starting from a state, followed by the padding");
            }
        }
    }

    /**
     * @brief Forward pass of the next batch of the remembered sequences: whole sequences from
     *        row `next` on, as many as fit; the padding ends the rows.
     * @param next First row to read; moved past the rows of this batch (past the padding when
     *        no sequence is left).
     * @return The rows of the batch; batchSlots_ tells which remembered row each one is.
     */
    std::size_t ForwardSequenceBatch(std::size_t& next)
    {
        std::size_t const count = actorRows_.size();
        std::size_t batch = 0;
        while (next < count && actorRows_[next] != nullptr)
        {
            std::size_t last = next + 1;
            while (last < count && actorRows_[last] != nullptr && actorStates_[last] == nullptr)
            {
                ++last;
            }
            if (batch + (last - next) > sequenceRows_)
            {
                break;
            }
            for (; next < last; ++next)
            {
                batchRows_[batch] = actorRows_[next];
                batchStates_[batch] = actorStates_[next];
                batchSlots_[batch] = next;
                ++batch;
            }
        }
        if (batch == 0)
        {
            // Only the padding is left (RequireSequences checked that every sequence fits).
            next = count;
            return 0;
        }
        actor_.BindStates(batchStates_.data());
        actor_.Forward(actorInputs_.BindRows(batchRows_.data(), batch), batch);
        return batch;
    }

    /** @brief Runs each batch of the remembered critic rows again, then backward with its value gradients. */
    void BackpropagateCritic(float const* gradients)
    {
        std::size_t next = 0;
        while (next < criticRows_.size())
        {
            std::size_t const batch =
                ForwardBatch(critic_, criticInputs_, criticRows_.data(), criticRows_.size(), next);
            if (batch == 0)
            {
                continue;
            }
            if (criticProbes_ != nullptr)
            {
                criticProbes_->ObserveForward();
            }
            for (std::size_t row = 0; row < batch; ++row)
            {
                batchValueGradients_[row] = gradients[batchSlots_[row]];
            }
            critic_.Backward(batchValueGradients_.data());
        }
    }

    static void Remember(std::vector<float const*>& remembered, float const* const* rows, std::size_t count)
    {
        remembered.assign(rows, rows + count);
    }

    core::PpoSettings settings_;
    std::size_t observationSize_;
    std::size_t criticSize_;
    std::size_t actionSize_;
    heads::ActionHeads heads_;
    Graph actor_;
    Graph critic_;
    InputBinder actorInputs_;
    InputBinder criticInputs_;
    /** @brief The Gaussian head, which owns the learned log standard deviations (null without one). */
    HeadNode* head_ = nullptr;
    /** @brief Number of outputs of each actor head, in graph output order, and their total. */
    std::vector<std::size_t> headWidths_;
    std::size_t outputSize_ = 0;
    /** @brief Rows of the batch in the graphs, and which row of the caller each one is. */
    std::vector<float const*> batchRows_;
    std::vector<std::size_t> batchSlots_;
    /** @brief Gradients of the batch being backpropagated: per actor head, and of the value. */
    std::vector<std::vector<float>> batchHeadGradients_;
    std::vector<float> batchValueGradients_;
    /** @brief The batch gradient of each head, as Graph::Backward takes them. */
    std::vector<float const*> headGradients_;
    std::unique_ptr<Adam> actorOptimizer_;
    std::unique_ptr<Adam> criticOptimizer_;
    /** @brief Weights and optimizer states before the update in progress (BeginUpdate). */
    Adam::UpdateBackup actorBackup_;
    Adam::UpdateBackup criticBackup_;
    std::vector<float const*> actorRows_;
    std::vector<float const*> criticRows_;
    /** @brief Actor with memory: the state each remembered row starts from (null: it continues the row before). */
    std::vector<float const*> actorStates_;
    /** @brief Actor with memory: the state of each row of the batch in the graph. */
    std::vector<float const*> batchStates_;
    /** @brief Rows of a batch of sequences (ReserveSequences); 0 without sequences. */
    std::size_t sequenceRows_ = 0;
    GraphProbes* actorProbes_ = nullptr;
    GraphProbes* criticProbes_ = nullptr;
};

/** @brief Random interface of HostedTrainer on std::mt19937. */
class StandardTeamRandom final
{
public:
    explicit StandardTeamRandom(std::uint32_t seed) : engine_(seed) {}

    /** @brief The generator, for checkpoints. */
    std::mt19937& Engine() noexcept { return engine_; }

    void Shuffle(std::vector<std::size_t>& order) { std::shuffle(order.begin(), order.end(), engine_); }

    float Normal(float mean, float deviation)
    {
        std::normal_distribution<float> distribution(mean, deviation);
        return distribution(engine_);
    }

    /** @brief A draw in [0, 1), for Bernoulli and categorical actions. */
    float Uniform() noexcept { return heads::UnitUniform<float>(engine_); }

private:
    std::mt19937 engine_;
};

} // namespace ppokit::graph
