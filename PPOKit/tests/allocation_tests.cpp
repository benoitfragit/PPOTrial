/**
 * @file PPOKit/tests/allocation_tests.cpp
 * @brief The hot paths of the common engine do not allocate: collection and update of a
 *        PPO policy with every head family, of a policy with convolutions, and of a hosted
 *        MAPPO team.
 * @details AGENTS.md: no allocation in per-step actor, critic, observation and reward
 * loops. The global operator new of this program counts its calls; each path runs once to
 * let buffers reach their size, then must not allocate at all.
 */
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_models.hpp"
#include "ppokit/runtime/hosted_trainer.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <new>
#include <vector>

namespace {

std::atomic<long> allocations{0};

} // namespace

void* operator new(std::size_t size)
{
    ++allocations;
    if (void* const memory = std::malloc(size == 0 ? 1 : size))
    {
        return memory;
    }
    throw std::bad_alloc();
}

void operator delete(void* memory) noexcept
{
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept
{
    std::free(memory);
}

namespace {

using ppokit::graph::Activation;
using ppokit::graph::Conv1dNode;
using ppokit::graph::Conv2dNode;
using ppokit::graph::ConvPadding;
using ppokit::graph::Graph;
using ppokit::graph::GridPadding;
using ppokit::graph::GruNode;
using ppokit::graph::HeadKind;
using ppokit::graph::HeadNode;
using ppokit::graph::MlpNode;
using ppokit::graph::Shape;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

constexpr std::size_t ObservationSize = 6;
constexpr std::size_t ActionSize = 4;
using Learner = ppokit::graph::GraphLearner<ObservationSize, ActionSize>;

/** @brief An actor trunk of two layers followed by the given heads, each an output. */
Graph Actor(std::vector<std::pair<HeadKind, std::size_t>> const& heads)
{
    Graph actor;
    auto const input = actor.AddInput("state", Shape::Vector(ObservationSize));
    auto const trunk =
        actor.AddNode("trunk", std::make_unique<MlpNode>(ObservationSize, 2, 16, Activation::Tanh), {input});
    for (std::size_t head = 0; head < heads.size(); ++head)
    {
        actor.AddOutput(actor.AddNode("head" + std::to_string(head),
            std::make_unique<HeadNode>(heads[head].first, 16, heads[head].second), {trunk}));
    }
    return actor;
}

Graph Critic(std::size_t inputs)
{
    Graph critic;
    auto const input = critic.AddInput("state", Shape::Vector(inputs));
    auto const trunk = critic.AddNode("trunk", std::make_unique<MlpNode>(inputs, 2, 16, Activation::Tanh), {input});
    critic.AddOutput(critic.AddNode("value", std::make_unique<HeadNode>(HeadKind::Value, 16, 1), {trunk}));
    return critic;
}

/** @brief One Gaussian, one Bernoulli, a 3-way choice and a masked 2-way choice. */
Learner MakeMixedLearner()
{
    ppokit::graph::PolicyLayout layout;
    layout.actorInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.criticInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.heads.gaussianAxes = {0};
    layout.heads.bernoulliAxes = {1};
    ppokit::heads::CategoricalComponent choice;
    choice.axis = 2;
    choice.categories = 3;
    layout.heads.categorical.push_back(choice);
    choice.axis = 3;
    choice.categories = 2;
    choice.maskOffset = 4;
    layout.heads.categorical.push_back(choice);
    ppokit::core::PpoSettings settings;
    settings.minibatch = 32;
    settings.epochs = 2;
    settings.entropyCoefficient = 0.01;
    settings.maxGradientNorm = 0.5;
    settings.targetKl = 0.05;
    return Learner(Actor({{HeadKind::Gaussian, 1}, {HeadKind::Bernoulli, 1}, {HeadKind::Categorical, 5}}),
        Critic(ObservationSize), std::move(layout), settings);
}

void Collect(Learner& learner, Learner::Buffer& buffer, Learner::Observation& observation)
{
    while (!buffer.Full())
    {
        auto const decision = learner.Decide(observation);
        ppokit::runtime::Transition<double, ObservationSize, ActionSize> row;
        row.observation = observation;
        row.action = decision.action;
        row.logProbability = decision.logProbability;
        row.value = decision.value;
        row.reward = static_cast<double>(decision.action[0]);
        observation[0] = 0.5F * decision.action[0];
        row.nextValue = learner.Value(observation);
        buffer.Append(row);
    }
}

void SingleAgentPathsDoNotAllocate()
{
    Learner learner = MakeMixedLearner();
    Learner::Buffer buffer(128);
    Learner::Observation observation{0.1F, 0.2F, -0.3F, 0.4F, 1.F, 1.F};
    Collect(learner, buffer, observation);
    learner.Update(buffer);
    long before = allocations;
    Collect(learner, buffer, observation);
    Check(allocations == before, "PPO collection (Decide, Value, Append) does not allocate");
    before = allocations;
    learner.Update(buffer);
    Check(allocations == before, "a PPO update (every head family, KL guard, gradient clipping) does not allocate");
    before = allocations;
    Learner::Action const action = learner.Mean(observation);
    Check(allocations == before && action[2] >= 0.F, "deterministic inference does not allocate");
}

/**
 * @brief The observation read as a grid of 2 rows x 3 columns by a grid convolution, then
 *        as a ring by two stacked line convolutions (the second with a stride), then the
 *        given head.
 */
Graph ConvolutionNetwork(HeadKind head, std::size_t outputs)
{
    constexpr std::size_t Filters = 4;
    Graph network;
    auto const input = network.AddInput("state", Shape::Vector(ObservationSize));
    auto const grid = network.AddNode("grid",
        std::make_unique<Conv2dNode>(ObservationSize, 1, 2, 3, Filters, 2, 1, GridPadding::CircularWidth,
            Activation::Tanh),
        {input});
    std::size_t const gridded = network.At(grid).OutputShape().width;
    auto const scan = network.AddNode("scan",
        std::make_unique<Conv1dNode>(gridded, Filters, Filters, 3, 1, ConvPadding::Circular, Activation::Tanh),
        {grid});
    std::size_t const scanned = network.At(scan).OutputShape().width;
    auto const deeper = network.AddNode("deeper",
        std::make_unique<Conv1dNode>(scanned, Filters, Filters, 2, 2, ConvPadding::Zero, Activation::Relu), {scan});
    std::size_t const features = network.At(deeper).OutputShape().width;
    network.AddOutput(network.AddNode("head", std::make_unique<HeadNode>(head, features, outputs), {deeper}));
    return network;
}

void ConvolutionPathsDoNotAllocate()
{
    ppokit::graph::PolicyLayout layout;
    layout.actorInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.criticInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.heads.gaussianAxes = {0, 1, 2, 3};
    ppokit::core::PpoSettings settings;
    settings.minibatch = 32;
    settings.epochs = 2;
    Learner learner(ConvolutionNetwork(HeadKind::Gaussian, ActionSize), ConvolutionNetwork(HeadKind::Value, 1),
        std::move(layout), settings);
    Learner::Buffer buffer(128);
    Learner::Observation observation{0.1F, 0.2F, -0.3F, 0.4F, 1.F, 1.F};
    Collect(learner, buffer, observation);
    learner.Update(buffer);
    long before = allocations;
    Collect(learner, buffer, observation);
    Check(allocations == before, "PPO collection through convolutions does not allocate");
    before = allocations;
    learner.Update(buffer);
    Check(allocations == before, "a PPO update through convolutions (batches of rows) does not allocate");
}

/** @brief The observation through a layer, then a memory of 12 values, then the given head. */
Graph MemoryNetwork(HeadKind head, std::size_t outputs)
{
    constexpr std::size_t Memory = 12;
    Graph network;
    auto const input = network.AddInput("state", Shape::Vector(ObservationSize));
    auto const seen =
        network.AddNode("seen", std::make_unique<MlpNode>(ObservationSize, 1, 8, Activation::Tanh), {input});
    auto const memory = network.AddNode("memory", std::make_unique<GruNode>(8, Memory), {seen});
    network.AddOutput(network.AddNode("head", std::make_unique<HeadNode>(head, Memory, outputs), {memory}));
    return network;
}

/**
 * @brief Networks with memory, driven as ppokit-run drives them: decide, value the next
 *        observation, append, report the step; episodes of 7 steps cut the sequences of 5.
 */
void MemoryPathsDoNotAllocate()
{
    constexpr std::size_t Rows = 128;
    ppokit::graph::PolicyLayout layout;
    layout.actorInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.criticInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.heads.gaussianAxes = {0, 1, 2, 3};
    ppokit::core::PpoSettings settings;
    settings.minibatch = 32;
    settings.epochs = 2;
    ppokit::graph::GraphLearnerCore learner(MemoryNetwork(HeadKind::Gaussian, ActionSize),
        MemoryNetwork(HeadKind::Value, 1), std::move(layout), settings, ObservationSize, ActionSize);
    learner.SetSequenceLength(5);
    learner.ReserveRollout(Rows);
    ppokit::runtime::DynamicRolloutBuffer buffer(Rows, ObservationSize, ActionSize);
    ppokit::runtime::DynamicTransition row;
    row.observation = {0.1F, 0.2F, -0.3F, 0.4F, 1.F, 1.F};
    row.action.resize(ActionSize);
    std::vector<float> next = row.observation;
    auto const collect = [&]() {
        while (!buffer.Full())
        {
            learner.Decide(row.observation.data(), row.action.data(), row.logProbability, row.value);
            row.reward = static_cast<double>(row.action[0]);
            next[0] = 0.5F * row.action[0];
            row.end = buffer.Size() % 7 == 6 ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running;
            row.nextValue = learner.Value(next.data());
            buffer.Append(row);
            learner.RecordStep(buffer.Size() - 1, 0, row.end);
            std::copy(next.begin(), next.end(), row.observation.begin());
        }
    };
    collect();
    learner.Update(buffer);
    long before = allocations;
    collect();
    Check(allocations == before, "PPO collection with memories (states kept and recorded) does not allocate");
    before = allocations;
    learner.Update(buffer);
    Check(allocations == before, "a PPO update through sequences (memories, back through time) does not allocate");
    before = allocations;
    learner.StartEpisodes();
    learner.Mean(row.observation.data(), row.action.data());
    Check(allocations == before, "deterministic inference with a memory does not allocate");
}

void TeamPathsDoNotAllocate()
{
    ppokit::core::PpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 2;
    ppokit::graph::TeamGraphModels models(Actor({{HeadKind::Gaussian, 2}}), Critic(5),
        {{0, Shape::Vector(ObservationSize), std::nullopt}}, {{0, Shape::Vector(5), std::nullopt}}, settings,
        ObservationSize, 5, 2);
    ppokit::graph::StandardTeamRandom random(11);
    ppokit::runtime::TeamPpoSettings teamSettings;
    teamSettings.minibatch = 16;
    teamSettings.epochs = 2;
    teamSettings.entropyCoefficient = 0.01F;
    ppokit::runtime::HostedTrainer<ppokit::graph::TeamGraphModels, ppokit::graph::StandardTeamRandom> trainer(
        models, random, 3, 16, teamSettings);
    std::array<float, 18> observations{};
    std::array<float, 15> critics{};
    std::array<float const*, 3> const observationRows{observations.data(), observations.data() + 6, nullptr};
    std::array<float const*, 3> const criticRows{critics.data(), critics.data() + 5, nullptr};
    std::array<ppokit::runtime::AgentPresence, 3> const presence{ppokit::runtime::AgentPresence::Active,
        ppokit::runtime::AgentPresence::Destroyed, ppokit::runtime::AgentPresence::Absent};
    std::array<ppokit::runtime::StepEnd, 3> ends{};
    std::array<float, 6> actions{};
    std::array<float, 3> rewards{};
    auto const runUntilUpdate = [&] {
        bool updated = false;
        for (std::size_t step = 0; !updated; ++step)
        {
            observations[0] = 0.01F * static_cast<float>(step);
            critics[0] = observations[0];
            trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
            rewards[0] = actions[0];
            ends.fill(step % 8 == 7 ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running);
            updated = trainer.Observe(criticRows.data(), rewards.data(), ends.data());
        }
    };
    runUntilUpdate();
    long const before = allocations;
    runUntilUpdate();
    Check(allocations == before && trainer.CompletedUpdates() == 2,
        "a MAPPO rollout and its update (absent and destroyed agents) do not allocate");
}

/**
 * @brief A team whose actor remembers, driven as the team learner drives it: the actor runs
 *        from the state of each agent, the states a step started from are recorded, and the
 *        update trains on sequences of 4 steps cut by episodes of 6.
 */
void TeamMemoryPathsDoNotAllocate()
{
    constexpr std::size_t Agents = 3;
    constexpr std::size_t TeamSteps = 16;
    constexpr std::size_t SequenceLength = 4;
    ppokit::core::PpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 2;
    ppokit::graph::TeamGraphModels models(MemoryNetwork(HeadKind::Gaussian, 2), Critic(5),
        {{0, Shape::Vector(ObservationSize), std::nullopt}}, {{0, Shape::Vector(5), std::nullopt}}, settings,
        ObservationSize, 5, 2);
    models.ReserveSequences(SequenceLength);
    ppokit::graph::StandardTeamRandom random(11);
    ppokit::runtime::TeamPpoSettings teamSettings;
    teamSettings.minibatch = 16;
    teamSettings.epochs = 2;
    ppokit::runtime::HostedTrainer<ppokit::graph::TeamGraphModels, ppokit::graph::StandardTeamRandom> trainer(
        models, random, Agents, TeamSteps, teamSettings);
    std::size_t const stateSize = models.ActorStateSize();
    std::vector<float> states(Agents * stateSize, 0.F);
    std::vector<float> nextStates(Agents * stateSize, 0.F);
    std::vector<float> recorded(TeamSteps * Agents * stateSize, 0.F);
    trainer.UseActorSequences(SequenceLength, recorded.data(), stateSize);
    std::array<float const*, Agents> const stateRows{states.data(), states.data() + stateSize,
        states.data() + 2 * stateSize};
    std::array<float, 18> observations{};
    std::array<float, 15> critics{};
    std::array<float, 6> means{};
    std::array<float const*, Agents> const observationRows{observations.data(), observations.data() + 6, nullptr};
    std::array<float const*, Agents> const criticRows{critics.data(), critics.data() + 5, nullptr};
    std::array<ppokit::runtime::AgentPresence, Agents> const presence{ppokit::runtime::AgentPresence::Active,
        ppokit::runtime::AgentPresence::Destroyed, ppokit::runtime::AgentPresence::Absent};
    std::array<ppokit::runtime::StepEnd, Agents> ends{};
    std::array<float, 6> actions{};
    std::array<float, Agents> rewards{};
    auto const runUntilUpdate = [&] {
        bool updated = false;
        for (std::size_t step = 0; !updated; ++step)
        {
            observations[0] = 0.01F * static_cast<float>(step);
            critics[0] = observations[0];
            models.ActorMeansFromStates(observationRows.data(), stateRows.data(), Agents, means.data(),
                nextStates.data());
            std::copy(states.begin(), states.end(),
                recorded.begin() + static_cast<std::ptrdiff_t>(trainer.CollectedTeamSteps() * Agents * stateSize));
            std::copy_n(nextStates.begin(), 2 * stateSize, states.begin());
            trainer.ChooseActionsFromMeans(observationRows.data(), means.data(), criticRows.data(), presence.data(),
                actions.data());
            rewards[0] = actions[0];
            bool const ended = step % 6 == 5;
            ends.fill(ended ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running);
            updated = trainer.Observe(criticRows.data(), rewards.data(), ends.data());
            if (ended)
            {
                std::fill(states.begin(), states.end(), 0.F);
            }
        }
    };
    runUntilUpdate();
    long const before = allocations;
    runUntilUpdate();
    Check(allocations == before && trainer.CompletedUpdates() == 2,
        "a MAPPO rollout and its update through the sequences of an actor with memory do not allocate");
}

} // namespace

int main()
{
    SingleAgentPathsDoNotAllocate();
    ConvolutionPathsDoNotAllocate();
    MemoryPathsDoNotAllocate();
    TeamPathsDoNotAllocate();
    TeamMemoryPathsDoNotAllocate();
    if (failures != 0)
    {
        std::cerr << failures << " allocation check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit allocation tests passed\n";
    return EXIT_SUCCESS;
}
