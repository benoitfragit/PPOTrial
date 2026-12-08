/**
 * @file PPOKit/tests/graph_memory_tests.cpp
 * @brief Networks with a memory (gru block): the states a graph carries, the graph learner
 *        that holds them during collection and learns through sequences, checkpoints and
 *        inference.
 *
 * The learner is driven as ppokit-run drives it: every environment decides, then every
 * environment steps, values its next observation, appends its transition and reports the
 * step (RecordStep).
 *
 * A team (MAPPO): the shared actor keeps one memory per agent of each environment; the team
 * learner is driven by scripted teams whose members change from an episode to the next and
 * whose agents may be destroyed.
 *
 * Exact replay: an update whose only minibatch holds the whole rollout recomputes, with the
 * weights of the collection, the log-probability of every action and the value of every
 * state from the recorded states. Its sampled KL and clip fraction are then exactly zero,
 * and its value loss is the one of the collected values.
 */
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ppokit::core::PpoSettings;
using ppokit::graph::GraphLearnerCore;
using ppokit::runtime::DynamicRolloutBuffer;
using ppokit::runtime::DynamicTransition;
using ppokit::runtime::StepEnd;
namespace schema = ppokit::schema;
namespace graph = ppokit::graph;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief Sizes of the switch task: two observed values, a Gaussian and a Bernoulli action. */
constexpr std::size_t ObservationSize = 2;
constexpr std::size_t ActionSize = 2;

/** @brief Which networks of GraphText remember. */
struct Memories final
{
    bool actor = true;
    bool critic = true;
};

/**
 * @brief Networks of the switch task: a dense layer, then a gru block or a dense layer of
 *        the same width, in the actor (6 values) and in the critic (5 values).
 */
std::string GraphText(Memories memories)
{
    std::string const actorMiddle = memories.actor ? R"({ "type": "gru", "width": 6 })"
                                                   : R"({ "type": "dense", "width": 6, "activation": "tanh" })";
    std::string const criticMiddle = memories.critic ? R"({ "type": "gru", "width": 5 })"
                                                     : R"({ "type": "dense", "width": 5, "activation": "tanh" })";
    return R"({
      "schema": "ppokit.graph/2",
      "actor": {
        "nodes": {
          "state":  { "type": "input", "from": "observation.state" },
          "seen":   { "type": "dense", "width": 8, "activation": "tanh" },
          "middle": )" + actorMiddle + R"(,
          "move":   { "type": "gaussian_head" },
          "press":  { "type": "bernoulli_head" }
        },
        "edges": [ ["state", "seen"], ["seen", "middle"], ["middle", "move"], ["middle", "press"] ]
      },
      "critic": {
        "nodes": {
          "state":  { "type": "input", "from": "observation.state" },
          "middle": )" + criticMiddle + R"(,
          "value":  { "type": "value" }
        },
        "edges": [ ["state", "middle"], ["middle", "value"] ]
      }
    })";
}

/** @brief The switch task and networks read from `graphText`. */
struct Networks final
{
    explicit Networks(std::string const& graphText)
        : task(schema::LoadTaskSchema(PPOKIT_SWITCH_TASK)), graphs(schema::ParseBlockGraph(graphText, "graph.json", task))
    {
    }

    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
};

/** @brief How a learner collects: environments, steps of each per rollout, steps of a sequence. */
struct Plan final
{
    std::size_t environments = 2;
    std::size_t steps = 24;
    std::size_t sequenceLength = 4;

    std::size_t Rows() const noexcept { return environments * steps; }
};

GraphLearnerCore MakeLearner(Networks const& networks, PpoSettings const& settings, Plan const& plan)
{
    GraphLearnerCore learner(schema::BuildGraph(networks.graphs.actor), schema::BuildGraph(networks.graphs.critic),
        schema::MakePolicyLayout(networks.graphs, networks.task), settings, ObservationSize, ActionSize);
    learner.SetSequenceLength(plan.sequenceLength);
    learner.ReserveEnvironments(plan.environments);
    learner.ReserveRollout(plan.Rows());
    return learner;
}

PpoSettings Settings()
{
    PpoSettings settings;
    settings.actorLearningRate = 3e-3;
    settings.criticLearningRate = 3e-3;
    settings.minibatch = 16;
    settings.epochs = 3;
    settings.seed = 21;
    return settings;
}

/** @brief Settings of an update with a single minibatch of the whole rollout: the exact replay. */
PpoSettings ReplaySettings()
{
    PpoSettings settings = Settings();
    settings.minibatch = 4096;
    settings.epochs = 1;
    return settings;
}

/**
 * @brief Episodes of a fixed length on random observations; the reward follows the action,
 *        so that the advantages differ from row to row.
 */
class DriftTask final
{
public:
    DriftTask(std::uint32_t seed, std::size_t length, StepEnd end) : rng_(seed), length_(length), end_(end) {}

    void Reset(float* observation)
    {
        elapsed_ = 0;
        Observe(observation);
    }

    StepEnd Step(float const* action, float* nextObservation, double& reward)
    {
        reward = std::clamp(static_cast<double>(action[0]), -1.0, 1.0) + (action[1] > 0.5F ? 0.25 : -0.25);
        ++elapsed_;
        Observe(nextObservation);
        return elapsed_ == length_ ? end_ : StepEnd::Running;
    }

private:
    void Observe(float* observation)
    {
        std::uniform_real_distribution<float> uniform(-1.F, 1.F);
        observation[0] = uniform(rng_);
        observation[1] = uniform(rng_);
    }

    std::mt19937 rng_;
    std::size_t length_;
    StepEnd end_;
    std::size_t elapsed_ = 0;
};

/**
 * @brief A cue (+1 or -1) shown at the first step only, an answer rewarded at the last:
 *        press when the cue was positive. Nothing in the later observations tells the cue.
 */
class RecallTask final
{
public:
    /** @brief Steps of an episode: the cue, one blank step, then the answer. */
    static constexpr std::size_t Length = 3;

    explicit RecallTask(std::uint32_t seed) : rng_(seed) {}

    void Reset(float* observation)
    {
        elapsed_ = 0;
        positive_ = rng_() % 2 == 0;
        observation[0] = positive_ ? 1.F : -1.F;
        observation[1] = 1.F;
    }

    StepEnd Step(float const* action, float* nextObservation, double& reward)
    {
        ++elapsed_;
        nextObservation[0] = 0.F;
        nextObservation[1] = 0.F;
        bool const last = elapsed_ == Length;
        reward = 0.0;
        if (last)
        {
            reward = (action[1] > 0.5F) == positive_ ? 1.0 : -1.0;
        }
        return last ? StepEnd::Terminated : StepEnd::Running;
    }

    bool Positive() const noexcept { return positive_; }

private:
    std::mt19937 rng_;
    bool positive_ = false;
    std::size_t elapsed_ = 0;
};

/** @brief Collects rollouts from several tasks stepped together, as ppokit-run does. */
template<typename Task>
class Collector final
{
public:
    explicit Collector(std::vector<Task> tasks)
        : tasks_(std::move(tasks)), current_(tasks_.size() * ObservationSize), next_(tasks_.size() * ObservationSize),
          actions_(tasks_.size() * ActionSize), logProbabilities_(tasks_.size()), values_(tasks_.size())
    {
        row_.observation.resize(ObservationSize);
        row_.action.resize(ActionSize);
        for (std::size_t environment = 0; environment < tasks_.size(); ++environment)
        {
            tasks_[environment].Reset(&current_[environment * ObservationSize]);
        }
    }

    /** @brief Steps every task until `buffer` is full. `record` false leaves out RecordStep (a host that forgets it). */
    void Fill(GraphLearnerCore& learner, DynamicRolloutBuffer& buffer, bool record = true)
    {
        while (!buffer.Full())
        {
            for (std::size_t environment = 0; environment < tasks_.size(); ++environment)
            {
                learner.Decide(&current_[environment * ObservationSize], &actions_[environment * ActionSize],
                    logProbabilities_[environment], values_[environment], environment);
            }
            for (std::size_t environment = 0; environment < tasks_.size(); ++environment)
            {
                StepOne(learner, buffer, environment, record);
            }
        }
    }

private:
    void StepOne(GraphLearnerCore& learner, DynamicRolloutBuffer& buffer, std::size_t environment, bool record)
    {
        float* const current = &current_[environment * ObservationSize];
        float* const next = &next_[environment * ObservationSize];
        float const* const action = &actions_[environment * ActionSize];
        row_.end = tasks_[environment].Step(action, next, row_.reward);
        std::copy_n(current, ObservationSize, row_.observation.begin());
        std::copy_n(action, ActionSize, row_.action.begin());
        row_.logProbability = logProbabilities_[environment];
        row_.value = values_[environment];
        // A terminated episode has no future: the critic is not even queried.
        row_.nextValue = row_.end == StepEnd::Terminated ? 0.0 : learner.Value(next, environment);
        buffer.Append(row_, environment);
        if (record)
        {
            learner.RecordStep(buffer.Size() - 1, environment, row_.end);
        }
        if (ppokit::runtime::EndsEpisode(row_.end))
        {
            tasks_[environment].Reset(current);
        }
        else
        {
            std::copy_n(next, ObservationSize, current);
        }
    }

    std::vector<Task> tasks_;
    std::vector<float> current_;
    std::vector<float> next_;
    std::vector<float> actions_;
    std::vector<double> logProbabilities_;
    std::vector<double> values_;
    DynamicTransition row_;
};

/** @brief Two tasks whose episodes cut the sequences and the rollouts: 3 steps then an end, 5 steps then a time limit. */
std::vector<DriftTask> DriftTasks()
{
    return {DriftTask(31, 3, StepEnd::Terminated), DriftTask(32, 5, StepEnd::Truncated)};
}

std::vector<std::vector<float>> TensorsOf(graph::Graph& network)
{
    std::vector<std::vector<float>> tensors;
    for (graph::Parameter* parameter : network.Parameters())
    {
        tensors.push_back(parameter->value);
    }
    return tensors;
}

/** @brief Mean squared error of the collected values to their targets: the value loss of an exact replay. */
double CollectedValueLoss(DynamicRolloutBuffer rollout, PpoSettings const& settings)
{
    ppokit::runtime::PpoUpdateEngine::Prepare(rollout, settings.gamma, settings.lambda, [](std::size_t) {});
    double loss = 0.0;
    for (std::size_t index = 0; index < rollout.Size(); ++index)
    {
        double const error = rollout[index].value - rollout[index].valueTarget;
        loss += error * error;
    }
    return loss / static_cast<double>(rollout.Size());
}

/** @brief Two memories in a graph: their states follow one another, a step continues the step before it. */
void GraphCarriesStates()
{
    graph::Graph network;
    graph::NodeId const input = network.AddInput("input", graph::Shape::Vector(3));
    graph::NodeId const first = network.AddNode("first", std::make_unique<graph::GruNode>(3, 4), {input});
    graph::NodeId const second = network.AddNode("second", std::make_unique<graph::GruNode>(4, 2), {first});
    network.AddOutput(second);
    std::mt19937 rng(3);
    network.Initialize(rng);
    network.Reserve(2);
    graph::Graph plain;
    plain.AddOutput(plain.AddNode("dense", std::make_unique<graph::DenseNode>(3, 2, graph::Activation::Tanh),
        {plain.AddInput("input", graph::Shape::Vector(3))}));
    Check(network.StateSize() == 6 && plain.StateSize() == 0,
        "a graph carries the states of its memories, a graph without memory carries none");

    std::array<float, 6> const steps = {0.3F, -0.2F, 0.9F, -0.7F, 0.1F, 0.4F};
    std::array<float, 6> const start = {0.5F, -0.5F, 0.25F, -0.25F, 0.75F, -0.75F};
    // One step at a time, each from the states the step before it left.
    std::array<float, 6> states = start;
    float const* const from[] = {states.data()};
    network.BindStates(from);
    std::array<float, 4> stepwise{};
    for (std::size_t step = 0; step < 2; ++step)
    {
        graph::Signal const output = network.Forward({{steps.data() + step * 3, nullptr}});
        std::copy_n(output.values, 2, stepwise.data() + step * 2);
        network.ReadStates(0, states.data());
    }
    Check(std::memcmp(states.data() + 4, stepwise.data() + 2, 2 * sizeof(float)) == 0,
        "the states read after a step end with the state of the last memory, its output");
    // The two steps as one sequence: the second row continues the first.
    float const* const sequence[] = {start.data(), nullptr};
    network.BindStates(sequence);
    graph::Signal const together = network.Forward({{steps.data(), nullptr}}, 2);
    std::array<float, 6> after{};
    network.ReadStates(1, after.data());
    Check(std::memcmp(together.values, stepwise.data(), 4 * sizeof(float)) == 0 && after == states,
        "a sequence in one pass gives the outputs and the states of its steps taken one at a time");
}

/**
 * @brief The update of networks with memory replays the collection exactly, rollout after
 *        rollout: episodes cut by the sequences and by the rollouts, two environments, an
 *        end and a time limit, memory in the actor, in the critic or in both.
 */
void ReplayIsExact()
{
    for (Memories const memories : {Memories{true, true}, Memories{true, false}, Memories{false, true}})
    {
        Networks const networks(GraphText(memories));
        Plan const plan;
        PpoSettings const settings = ReplaySettings();
        GraphLearnerCore learner = MakeLearner(networks, settings, plan);
        DynamicRolloutBuffer buffer(plan.Rows(), ObservationSize, ActionSize, plan.environments);
        Collector<DriftTask> collector(DriftTasks());
        bool exact = true;
        bool sameValueLoss = true;
        for (int update = 0; update < 3; ++update)
        {
            collector.Fill(learner, buffer);
            double const expectedValueLoss = CollectedValueLoss(buffer, settings);
            auto const statistics = learner.Update(buffer);
            exact = exact && statistics.approximateKl == 0.0 && statistics.clipFraction == 0.0;
            sameValueLoss = sameValueLoss
                && std::abs(statistics.valueLoss - expectedValueLoss) <= 1e-12 * (1.0 + expectedValueLoss);
        }
        std::string const where = std::string(memories.actor ? "actor" : "") + (memories.critic ? "+critic" : "");
        Check(learner.Recurrent() && exact,
            "memory in " + where + ": the first pass recomputes the collected log-probabilities exactly");
        Check(sameValueLoss, "memory in " + where + ": the first pass recomputes the collected values");
    }
}

/** @brief What two updates leave: their statistics and every weight. */
struct TrainingTrace final
{
    std::vector<double> statistics;
    std::vector<std::vector<float>> actor;
    std::vector<std::vector<float>> critic;

    bool operator==(TrainingTrace const& other) const
    {
        return statistics == other.statistics && actor == other.actor && critic == other.critic;
    }
};

/** @brief Two updates of the drift tasks with sequences of `plan.sequenceLength`, `batchRows` rows per pass. */
TrainingTrace Train(Plan const& plan, std::size_t batchRows)
{
    Networks const networks(GraphText({}));
    GraphLearnerCore learner = MakeLearner(networks, Settings(), plan);
    learner.ReserveBatch(batchRows);
    DynamicRolloutBuffer buffer(plan.Rows(), ObservationSize, ActionSize, plan.environments);
    Collector<DriftTask> collector(DriftTasks());
    TrainingTrace trace;
    for (int update = 0; update < 2; ++update)
    {
        collector.Fill(learner, buffer);
        auto const statistics = learner.Update(buffer);
        trace.statistics.insert(trace.statistics.end(), {statistics.policyLoss, statistics.valueLoss,
            statistics.entropy, statistics.approximateKl, statistics.clipFraction, statistics.explainedVariance});
    }
    trace.actor = TensorsOf(learner.Actor());
    trace.critic = TensorsOf(learner.Critic());
    return trace;
}

/**
 * @brief The rows of a pass change the speed of an update and nothing else: a pass holds
 *        whole sequences, as many as fit. The length of the sequences does change what is
 *        learned, from one step to a whole rollout.
 */
void PassesDoNotChangeTraining()
{
    Plan const plan;
    TrainingTrace const reference = Train(plan, plan.sequenceLength);
    bool same = true;
    for (std::size_t const batchRows : {std::size_t{1}, std::size_t{7}, std::size_t{16}, std::size_t{64}})
    {
        same = same && Train(plan, batchRows) == reference;
    }
    Check(same, "one sequence per pass, several, or a whole minibatch: the same training bit for bit");

    bool finite = true;
    bool differs = true;
    for (std::size_t const length : {std::size_t{1}, std::size_t{5}, std::size_t{24}, std::size_t{100}})
    {
        Plan other = plan;
        other.sequenceLength = length;
        TrainingTrace const trace = Train(other, 64);
        for (double const statistic : trace.statistics)
        {
            finite = finite && std::isfinite(statistic);
        }
        differs = differs && !(trace == reference);
    }
    Check(finite && differs,
        "sequences of one step, cut unevenly, of a whole rollout or longer all train, each its own way");
}

/**
 * @brief A critic with memory: valuing the next observation does not move its state, the
 *        decision that follows takes the kept value, and an episode end clears the memory.
 */
void CriticPeeksWithoutMoving()
{
    Networks const networks(GraphText({}));
    Plan const plan;
    std::array<float, 2> const first = {0.2F, -0.4F};
    std::array<float, 2> const second = {-0.6F, 0.8F};
    std::array<float, 2> const third = {0.1F, 0.1F};
    std::array<float, ActionSize> action{};
    double logProbability = 0.0;

    GraphLearnerCore peeking = MakeLearner(networks, Settings(), plan);
    GraphLearnerCore direct = MakeLearner(networks, Settings(), plan);
    std::array<double, 3> peeked{};
    std::array<double, 3> decided{};
    peeking.Decide(first.data(), action.data(), logProbability, peeked[0]);
    double const next = peeking.Value(second.data());
    double const again = peeking.Value(second.data());
    std::uint64_t const evaluations = peeking.CriticEvaluations();
    peeking.Decide(second.data(), action.data(), logProbability, peeked[1]);
    Check(next == again && peeked[1] == next && evaluations == 2 && peeking.CriticEvaluations() == 2,
        "the value of the next observation is computed once and is the value of the decision that follows");
    // A next observation the environment rewrites before the decision: the kept value is not taken.
    (void)peeking.Value(second.data());
    peeking.Decide(third.data(), action.data(), logProbability, peeked[2]);

    direct.Decide(first.data(), action.data(), logProbability, decided[0]);
    direct.Decide(second.data(), action.data(), logProbability, decided[1]);
    direct.Decide(third.data(), action.data(), logProbability, decided[2]);
    Check(peeked == decided, "valuing next observations leaves the memory of the critic where the decisions put it");

    // The other environment has its own memory: its first decision is a first decision.
    double other = 0.0;
    peeking.Decide(first.data(), action.data(), logProbability, other, 1);
    Check(other == decided[0] && other != peeked[2], "each environment has its own memory");

    // After an episode end the next decision starts from a cleared memory; a time limit too.
    DynamicRolloutBuffer buffer(plan.Rows(), ObservationSize, ActionSize, plan.environments);
    for (StepEnd const end : {StepEnd::Terminated, StepEnd::Truncated})
    {
        double warmUp = 0.0;
        double continued = 0.0;
        double fresh = 0.0;
        direct.Decide(first.data(), action.data(), logProbability, warmUp);
        direct.RecordStep(0, 0, StepEnd::Running);
        direct.Decide(second.data(), action.data(), logProbability, continued);
        direct.RecordStep(1, 0, end);
        direct.Decide(second.data(), action.data(), logProbability, fresh);
        direct.RecordStep(2, 0, StepEnd::Running);
        GraphLearnerCore blank = MakeLearner(networks, Settings(), plan);
        double expected = 0.0;
        blank.Decide(second.data(), action.data(), logProbability, expected);
        Check(fresh == expected && fresh != continued,
            "after an episode end or a time limit a decision starts from a cleared memory");
        direct.StartEpisode(0);
    }
}

/**
 * @brief A training saved between two rollouts that end with their episodes and resumed by
 *        another learner continues bit for bit: the weights of the memories and both Adam
 *        states are saved; the memory itself is not, and starts cleared on both sides.
 */
void ResumeIsExact()
{
    Networks const networks(GraphText({}));
    Plan const plan;
    PpoSettings const settings = Settings();
    auto const identity = schema::ArtifactIdentityOf(networks.task, networks.graphs);
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_memory_training";
    std::filesystem::create_directories(folder);
    std::filesystem::path const file = folder / "training.ppokit";

    // Episodes of 4 steps: every rollout of 24 steps ends with an episode.
    std::vector<DriftTask> const tasks = {DriftTask(41, 4, StepEnd::Terminated), DriftTask(42, 4, StepEnd::Truncated)};
    GraphLearnerCore continuous = MakeLearner(networks, settings, plan);
    DynamicRolloutBuffer buffer(plan.Rows(), ObservationSize, ActionSize, plan.environments);
    Collector<DriftTask> collector(tasks);
    for (int update = 0; update < 2; ++update)
    {
        collector.Fill(continuous, buffer);
        continuous.Update(buffer);
    }
    continuous.SaveTraining(file, identity);
    Collector<DriftTask> resumedCollector = collector;
    collector.Fill(continuous, buffer);
    auto const expected = continuous.Update(buffer);

    PpoSettings other = settings;
    other.seed = settings.seed + 1;
    GraphLearnerCore resumed = MakeLearner(networks, other, plan);
    resumed.LoadTraining(file, identity);
    DynamicRolloutBuffer resumedBuffer(plan.Rows(), ObservationSize, ActionSize, plan.environments);
    resumedCollector.Fill(resumed, resumedBuffer);
    auto const got = resumed.Update(resumedBuffer);
    Check(got.policyLoss == expected.policyLoss && got.valueLoss == expected.valueLoss && got.updates == 3
            && TensorsOf(resumed.Actor()) == TensorsOf(continuous.Actor())
            && TensorsOf(resumed.Critic()) == TensorsOf(continuous.Critic()),
        "a training with memories saved at an episode boundary resumes bit for bit");
    std::filesystem::remove_all(folder);
}

/**
 * @brief A saved policy with memory plays as the learner that saved it: the same actions
 *        step after step, a memory cleared by StartEpisode and kept otherwise.
 */
void PolicyRemembersAndForgets()
{
    Networks const networks(GraphText({}));
    Plan const plan;
    auto const identity = schema::ArtifactIdentityOf(networks.task, networks.graphs);
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_memory_policy";
    std::filesystem::create_directories(folder);
    std::filesystem::path const file = folder / "policy.ppokit";
    GraphLearnerCore learner = MakeLearner(networks, Settings(), plan);
    DynamicRolloutBuffer buffer(plan.Rows(), ObservationSize, ActionSize, plan.environments);
    Collector<DriftTask> collector(DriftTasks());
    collector.Fill(learner, buffer);
    learner.Update(buffer);
    learner.SavePolicy(file, identity);

    Plan single;
    single.environments = 1;
    GraphLearnerCore policy = MakeLearner(networks, ppokit::core::InferenceSettings(Settings()), single);
    policy.LoadPolicy(file, identity);
    static constexpr std::size_t Steps = 4;
    std::array<float, Steps * ObservationSize> const observations = {0.9F, -0.3F, 0.1F, 0.5F, -0.8F, 0.2F, 0.4F, -0.6F};
    auto const play = [&observations](GraphLearnerCore& player) {
        std::array<float, Steps * ActionSize> actions{};
        for (std::size_t step = 0; step < Steps; ++step)
        {
            player.Mean(&observations[step * ObservationSize], &actions[step * ActionSize]);
        }
        return actions;
    };
    learner.StartEpisodes();
    auto const expected = play(learner);
    auto const episode = play(policy);
    auto const continued = play(policy);
    policy.StartEpisodes();
    auto const restarted = play(policy);
    Check(episode == expected, "a loaded policy with memory plays the actions of the learner that saved it");
    Check(continued != episode && restarted == episode,
        "the memory of a policy lasts until an episode starts, and starts cleared at each one");
    std::filesystem::remove_all(folder);
}

template<typename Exception, typename Action>
bool Throws(Action const& action, std::string const& expected)
{
    try
    {
        action();
    }
    catch (Exception const& error)
    {
        return std::string(error.what()).find(expected) != std::string::npos;
    }
    return false;
}

/** @brief What cannot work is refused with its reason. */
void Refusals()
{
    Networks const networks(GraphText({}));
    Plan const plan;
    Check(Throws<std::invalid_argument>([&networks]() {
              graph::GraphLearner<ObservationSize, ActionSize> fixed(schema::BuildGraph(networks.graphs.actor),
                  schema::BuildGraph(networks.graphs.critic), schema::MakePolicyLayout(networks.graphs, networks.task),
                  Settings());
          }, "networks with memory (gru)"),
        "the fixed-size learner, whose collector reports no step, refuses networks with memory");

    GraphLearnerCore learner = MakeLearner(networks, Settings(), plan);
    DynamicRolloutBuffer buffer(plan.Rows(), ObservationSize, ActionSize, plan.environments);
    Collector<DriftTask> collector(DriftTasks());
    collector.Fill(learner, buffer, false);
    Check(Throws<std::logic_error>([&]() { learner.Update(buffer); }, "RecordStep") && buffer.Full(),
        "an update of networks with memory whose steps were not reported is refused, the rollout kept");
    Check(Throws<std::out_of_range>([&]() { learner.RecordStep(plan.Rows(), 0, StepEnd::Running); }, "rollout")
            && Throws<std::out_of_range>([&]() { learner.RecordStep(0, plan.environments, StepEnd::Running); },
                "environment")
            && Throws<std::invalid_argument>([&]() { learner.SetSequenceLength(0); }, "at least one step"),
        "a step beyond the rollout, an unknown environment and an empty sequence are refused");
}

/** @brief Share of right answers of the deterministic policy over `episodes` recall episodes. */
double RecallScore(GraphLearnerCore& learner, std::size_t episodes)
{
    RecallTask task(977);
    std::array<float, ObservationSize> observation{};
    std::array<float, ObservationSize> next{};
    std::array<float, ActionSize> action{};
    std::size_t right = 0;
    for (std::size_t episode = 0; episode < episodes; ++episode)
    {
        learner.StartEpisode(0);
        task.Reset(observation.data());
        double reward = 0.0;
        StepEnd end = StepEnd::Running;
        while (end == StepEnd::Running)
        {
            learner.Mean(observation.data(), action.data());
            end = task.Step(action.data(), next.data(), reward);
            observation = next;
        }
        right += reward > 0.0 ? 1 : 0;
    }
    return static_cast<double>(right) / static_cast<double>(episodes);
}

/** @brief Trains on the recall task for a fixed budget and returns the score of the deterministic policy. */
double TrainRecall(Memories memories)
{
    Networks const networks(GraphText(memories));
    Plan plan;
    plan.environments = 2;
    plan.steps = 96;
    plan.sequenceLength = RecallTask::Length;
    PpoSettings settings = Settings();
    settings.gamma = 0.99;
    settings.minibatch = 48;
    settings.epochs = 4;
    GraphLearnerCore learner = MakeLearner(networks, settings, plan);
    DynamicRolloutBuffer buffer(plan.Rows(), ObservationSize, ActionSize, plan.environments);
    Collector<RecallTask> collector({RecallTask(51), RecallTask(52)});
    constexpr int Updates = 120;
    for (int update = 0; update < Updates; ++update)
    {
        collector.Fill(learner, buffer);
        learner.Update(buffer);
    }
    learner.StartEpisodes();
    return RecallScore(learner, 200);
}

/**
 * @brief The gradient crosses time: a cue seen two steps before the answer is remembered by
 *        networks with memory, and cannot be by the same networks without it (the answer is
 *        then a coin toss). One seed and one budget: not a claim of convergence.
 */
void MemoryIsLearned()
{
    double const remembered = TrainRecall({true, true});
    double const forgotten = TrainRecall({false, false});
    Check(remembered >= 0.9, "networks with memory answer from a cue seen earlier (score "
        + std::to_string(remembered) + ")");
    Check(forgotten <= 0.7, "the same networks without memory cannot (score " + std::to_string(forgotten) + ")");
}

} // namespace

/** @brief Sizes of the team_line fixture: three agents at most, two observed values, one action each. */
constexpr std::size_t TeamCapacity = 3;
constexpr std::size_t TeamObservationSize = 2;

/**
 * @brief The team_line fixture whose actor block "embed", the one the centralized critic is
 *        built from, is a memory; with `criticMemory`, the trunk of the critic is one too.
 */
struct TeamNetworks final
{
    explicit TeamNetworks(bool criticMemory = false)
        : task(schema::LoadTaskSchema(std::string(PPOKIT_TEAM_LINE_GRAPH_PROJECT) + "/task.json")),
          graphs(schema::ParseBlockGraph(Text(criticMemory), "network.json", task))
    {
    }

    static void Replace(std::string& text, std::string const& from, std::string const& to)
    {
        std::size_t const at = text.find(from);
        if (at == std::string::npos)
        {
            throw std::runtime_error("the team fixture no longer has: " + from);
        }
        text.replace(at, from.size(), to);
    }

    static std::string Text(bool criticMemory)
    {
        std::ifstream file(std::string(PPOKIT_TEAM_LINE_GRAPH_PROJECT) + "/network.json");
        std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        Replace(text, R"("embed": { "type": "dense", "width": 4, "activation": "tanh" })",
            R"("embed": { "type": "gru", "width": 4 })");
        if (criticMemory)
        {
            Replace(text, R"("trunk": { "type": "mlp", "layers": 1, "width": 16, "activation": "relu" })",
                R"("trunk": { "type": "gru", "width": 16 })");
        }
        return text;
    }

    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
};

/**
 * @brief One environment's scripted team. Episode k lasts 3 to 9 steps and ends by an end
 *        (k even) or a time limit (k odd); agent a is a member unless (k + a) is a multiple
 *        of 4, so the team changes between episodes; every third episode the first member is
 *        destroyed after two steps. Observations are drawn from the seed.
 */
class TeamScript final
{
public:
    explicit TeamScript(std::uint32_t seed) : random_(seed) { StartEpisode(); }

    std::array<float, TeamCapacity * TeamObservationSize> observations{};
    std::array<std::uint8_t, TeamCapacity> available{};
    std::array<double, TeamCapacity> rewards{};
    StepEnd end = StepEnd::Running;

    /** @brief The step that follows the actions: next observations, agents present, rewards and episode end. */
    void Step(float const* actions)
    {
        ++step_;
        std::size_t const length = 3 + (episode_ * 5) % 7;
        bool const ended = step_ == length;
        end = !ended ? StepEnd::Running : (episode_ % 2 == 0 ? StepEnd::Terminated : StepEnd::Truncated);
        bool destroyed = false;
        for (std::size_t agent = 0; agent < TeamCapacity; ++agent)
        {
            rewards[agent] = 0.1 * static_cast<double>(actions[agent]) + 0.05 * static_cast<double>(step_);
            bool const member = (episode_ + agent) % 4 != 0;
            // The first member of every third episode is destroyed after two steps.
            bool const dies = member && !destroyed && episode_ % 3 == 1 && step_ >= 2;
            destroyed = destroyed || (member && episode_ % 3 == 1);
            available[agent] = member && !dies ? 1 : 0;
        }
        Observe();
    }

    /** @brief After an episode end: the first observations of the next episode and its members. */
    void StartEpisode()
    {
        episode_ = started_ ? episode_ + 1 : 0;
        started_ = true;
        step_ = 0;
        end = StepEnd::Running;
        for (std::size_t agent = 0; agent < TeamCapacity; ++agent)
        {
            available[agent] = (episode_ + agent) % 4 != 0 ? 1 : 0;
        }
        Observe();
    }

private:
    void Observe()
    {
        std::uniform_real_distribution<float> uniform(-1.F, 1.F);
        for (float& value : observations)
        {
            value = uniform(random_);
        }
    }

    std::mt19937 random_;
    std::size_t episode_ = 0;
    std::size_t step_ = 0;
    bool started_ = false;
};

/** @brief Drives a team learner on its scripted environments until an update; returns its statistics. */
ppokit::runtime::TeamUpdateStatistics CollectTeamRollout(graph::TeamGraphLearner& learner,
    std::vector<TeamScript>& scripts)
{
    std::size_t const environments = scripts.size();
    std::vector<float const*> observations(environments);
    std::vector<std::uint8_t const*> available(environments);
    std::vector<double const*> rewards(environments);
    std::vector<std::array<float, TeamCapacity>> chosen(environments);
    std::vector<float*> actions(environments);
    std::vector<StepEnd> ends(environments);
    for (std::size_t environment = 0; environment < environments; ++environment)
    {
        observations[environment] = scripts[environment].observations.data();
        available[environment] = scripts[environment].available.data();
        rewards[environment] = scripts[environment].rewards.data();
        actions[environment] = chosen[environment].data();
    }
    bool updated = false;
    while (!updated)
    {
        learner.Act(observations.data(), available.data(), actions.data(), false);
        for (std::size_t environment = 0; environment < environments; ++environment)
        {
            scripts[environment].Step(chosen[environment].data());
            ends[environment] = scripts[environment].end;
        }
        updated = learner.Observe(observations.data(), available.data(), rewards.data(), ends.data());
        for (TeamScript& script : scripts)
        {
            if (script.end != StepEnd::Running)
            {
                script.StartEpisode();
            }
        }
    }
    return learner.LastUpdate();
}

/** @brief Every weight of the actor of a team learner, tensor after tensor. */
std::vector<std::vector<float>> ActorWeights(graph::TeamGraphLearner& learner)
{
    std::vector<std::vector<float>> weights;
    for (graph::Parameter const* const parameter : learner.Models().Actor().Parameters())
    {
        weights.push_back(parameter->value);
    }
    return weights;
}

/**
 * @brief A team whose actor remembers: the update replays the collection exactly, rollout
 *        after rollout, over two environments, teams that change between episodes, destroyed
 *        agents, ends and time limits, sequences cut by the episodes, the rollouts and the
 *        batches of the models; the memory learns (its state weights move).
 */
void TeamReplayIsExact()
{
    TeamNetworks const networks;
    PpoSettings settings = Settings();
    settings.minibatch = 256;
    settings.epochs = 1;
    constexpr std::size_t TeamSteps = 80;
    constexpr std::size_t Environments = 2;
    constexpr std::size_t SequenceLength = 8;
    graph::TeamGraphLearner learner(networks.task, networks.graphs, settings, TeamSteps, Environments, SequenceLength);
    std::vector<TeamScript> scripts{TeamScript(5), TeamScript(6)};
    Check(learner.Recurrent(), "a team whose actor has a gru block has a memory");
    bool exact = true;
    bool learned = true;
    for (int update = 0; update < 3; ++update)
    {
        auto const before = ActorWeights(learner);
        auto const statistics = CollectTeamRollout(learner, scripts);
        exact = exact && statistics.approximateKl == 0.F && statistics.clipFraction == 0.F
            && statistics.learnableRows > 64 && std::isfinite(statistics.policyLoss)
            && std::isfinite(statistics.valueLoss);
        auto const after = ActorWeights(learner);
        // Tensor 1 of the actor: the state weights of the memory, which only a gradient through its state moves.
        learned = learned && after.at(1) != before.at(1) && after.at(0) != before.at(0);
    }
    Check(exact, "a team with memory: the first pass recomputes the collected log-probabilities exactly");
    Check(learned, "a team with memory: the update moves the weights of the memory");

    // Several minibatches of whole sequences, two epochs: the same collection trains, twice the same.
    settings.minibatch = 32;
    settings.epochs = 2;
    std::vector<ppokit::runtime::TeamUpdateStatistics> runs;
    for (int run = 0; run < 2; ++run)
    {
        graph::TeamGraphLearner other(networks.task, networks.graphs, settings, TeamSteps, Environments,
            SequenceLength);
        std::vector<TeamScript> again{TeamScript(5), TeamScript(6)};
        CollectTeamRollout(other, again);
        runs.push_back(CollectTeamRollout(other, again));
    }
    Check(std::isfinite(runs[0].policyLoss) && runs[0].criticRows > 0 && runs[0].policyLoss == runs[1].policyLoss
            && runs[0].valueLoss == runs[1].valueLoss && runs[0].approximateKl == runs[1].approximateKl,
        "a team with memory trains on minibatches of whole sequences, the same from the same seed");
}

/** @brief Deterministic actions of `learner` over a short scripted episode whose third agent arrives late. */
std::vector<float> PlayTeam(graph::TeamGraphLearner& learner)
{
    constexpr std::size_t Steps = 6;
    constexpr std::size_t ArrivalStep = 3;
    std::vector<float> played;
    std::array<float, TeamCapacity * TeamObservationSize> observations{};
    std::array<float, TeamCapacity> actions{};
    for (std::size_t step = 0; step < Steps; ++step)
    {
        for (std::size_t value = 0; value < observations.size(); ++value)
        {
            observations[value] = 0.2F * static_cast<float>(step) - 0.1F * static_cast<float>(value);
        }
        std::uint8_t const arrived = step >= ArrivalStep ? 1 : 0;
        std::array<std::uint8_t, TeamCapacity> const available{1, 1, arrived};
        learner.Act(observations.data(), available.data(), actions.data(), true);
        played.insert(played.end(), actions.begin(), actions.end());
    }
    return played;
}

/**
 * @brief A saved team policy with memory plays as the learner that saved it; StartEpisodes
 *        clears its memory, and an agent that arrives starts from a cleared one.
 */
void TeamPolicyRemembersAndForgets()
{
    TeamNetworks const networks;
    PpoSettings settings = Settings();
    settings.minibatch = 64;
    constexpr std::size_t SequenceLength = 4;
    graph::TeamGraphLearner learner(networks.task, networks.graphs, settings, 40, 1, SequenceLength);
    std::vector<TeamScript> scripts{TeamScript(9)};
    CollectTeamRollout(learner, scripts);
    auto const identity = schema::ArtifactIdentityOf(networks.task, networks.graphs);
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_team_memory_policy";
    std::filesystem::create_directories(folder);
    std::filesystem::path const file = folder / "policy.ppokit";
    learner.SavePolicy(file, identity);
    graph::TeamGraphLearner policy(networks.task, networks.graphs, settings, 1, 1, SequenceLength);
    policy.LoadPolicy(file, identity);
    std::filesystem::remove_all(folder);

    learner.StartEpisodes();
    std::vector<float> const expected = PlayTeam(learner);
    std::vector<float> const episode = PlayTeam(policy);
    std::vector<float> const continued = PlayTeam(policy);
    policy.StartEpisodes();
    std::vector<float> const restarted = PlayTeam(policy);
    Check(episode == expected, "a loaded team policy with memory plays the actions of the learner that saved it");
    Check(continued != episode && restarted == episode,
        "a team policy remembers from a step to the next until StartEpisodes clears its memory");
    PlayTeam(policy);
    policy.RestartEpisode();
    Check(PlayTeam(policy) == episode,
        "restarting the episodes of a team learner also clears the memory of its deterministic actions");

    // The agent that arrives at step 3 decides as on the first step of an episode: same observation, cleared memory.
    constexpr std::size_t ArrivalStep = 3;
    std::array<float, TeamCapacity * TeamObservationSize> observations{};
    for (std::size_t value = 0; value < observations.size(); ++value)
    {
        observations[value] = 0.2F * static_cast<float>(ArrivalStep) - 0.1F * static_cast<float>(value);
    }
    std::array<std::uint8_t, TeamCapacity> const alone{0, 0, 1};
    std::array<float, TeamCapacity> actions{};
    policy.StartEpisodes();
    policy.Act(observations.data(), alone.data(), actions.data(), true);
    Check(actions[2] == episode[ArrivalStep * TeamCapacity + 2] && actions[0] == 0.F,
        "an agent that arrives during an episode starts from a cleared memory");
}

/** @brief What a team cannot do with a memory is refused with its reason. */
void TeamRefusals()
{
    Check(Throws<schema::SchemaError>([]() { TeamNetworks const criticMemory(true); },
              "critic.nodes.trunk: the critic of a team keeps no memory"),
        "network.json of a team refuses a gru block in its critic, names it and says where to put the memory");
    TeamNetworks const networks;
    PpoSettings settings = Settings();
    settings.minibatch = 8;
    Check(Throws<std::invalid_argument>([&]() { graph::TeamGraphLearner team(networks.task, networks.graphs, settings,
                  32, 1, 9); }, "sequence_length must be from 1 to minibatch"),
        "a team learner refuses sequences longer than a minibatch");
}


int main()
{
    try
    {
        GraphCarriesStates();
        ReplayIsExact();
        PassesDoNotChangeTraining();
        CriticPeeksWithoutMoving();
        ResumeIsExact();
        PolicyRemembersAndForgets();
        Refusals();
        MemoryIsLearned();
        TeamReplayIsExact();
        TeamPolicyRemembersAndForgets();
        TeamRefusals();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " graph memory check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit graph memory tests passed\n";
    return EXIT_SUCCESS;
}
