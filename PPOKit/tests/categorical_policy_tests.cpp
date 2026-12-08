/**
 * @file PPOKit/tests/categorical_policy_tests.cpp
 * @brief Categorical heads end to end: task.json and graph.json validation, a mixed
 *        Gaussian + Bernoulli + categorical policy learned by PPO, masks, checkpoints and
 *        resume, and a categorical team policy learned by the hosted MAPPO trainer.
 */
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_models.hpp"
#include "ppokit/runtime/hosted_trainer.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief True when `call` throws an exception whose message contains `fragment`. */
template<typename Call>
bool ThrowsWith(Call const& call, std::string const& fragment)
{
    try
    {
        call();
    }
    catch (std::exception const& error)
    {
        if (std::string(error.what()).find(fragment) != std::string::npos)
        {
            return true;
        }
        std::cerr << "unexpected message: " << error.what() << '\n';
    }
    return false;
}

/**
 * @brief A three-way choice with a mask, next to a Gaussian and a Bernoulli action.
 * @param categories Number of choices written in the task ("categories").
 */
std::string ChoiceTask(std::string const& categories = "3", std::string const& choiceExtra = R"(, "mask": "allowed")")
{
    return R"({
  "schema": "ppokit.task/1",
  "name": "choice",
  "namespace": "ppokit::tests::choice",
  "observation": {
    "context": { "fields": ["target_0", "target_1", "target_2"] },
    "allowed": { "fields": ["allowed_0", "allowed_1", "allowed_2"] }
  },
  "actions": {
    "aim": { "head": "gaussian", "names": ["aim"], "bounds": [-1, 1], "map": "clip" },
    "choice": { "head": "categorical", "names": ["choice"], "categories": )"
        + categories + choiceExtra + R"( },
    "fire": { "head": "bernoulli", "names": ["fire"] }
  },
  "rewards": { "Score": { "label": "Right choice" } }
})";
}

std::string ChoiceGraph(bool categoricalHead = true)
{
    std::string const head = categoricalHead ? R"(      "choice": { "type": "categorical_head" },
)" : "";
    std::string const edge = categoricalHead ? R"(, ["trunk", "choice"])" : "";
    return R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "context": { "type": "input", "from": "observation.context" },
      "trunk": { "type": "mlp", "layers": 1, "width": 16, "activation": "tanh" },
      "aim": { "type": "gaussian_head" },
)" + head + R"(      "fire": { "type": "bernoulli_head" }
    },
    "edges": [ ["context", "trunk"], ["trunk", "aim"], ["trunk", "fire"])" + edge + R"( ]
  },
  "critic": {
    "nodes": {
      "context": { "type": "input", "from": "observation.context" },
      "trunk": { "type": "mlp", "layers": 1, "width": 16, "activation": "tanh" },
      "value": { "type": "value" }
    },
    "edges": [ ["context", "trunk"], ["trunk", "value"] ]
  }
})";
}

void TaskSchemaReadsCategoricalGroups()
{
    auto const task = ppokit::schema::ParseTaskSchema(ChoiceTask(), "task.json");
    Check(task.actionSize == 3 && task.actions.size() == 3, "three action components, one per group");
    ppokit::schema::ActionGroup const& choice = task.actions[1];
    Check(choice.head == ppokit::schema::ActionHead::Categorical && choice.categories == 3 && choice.offset == 1,
        "the categorical group keeps its category count and offset");
    Check(choice.maskOffset && *choice.maskOffset == 3, "the mask points at the allowed flags of the observation");
    Check(task.actions[0].categories == 0 && !task.actions[0].maskOffset, "other heads have no categories");

    auto const four = ppokit::schema::ParseTaskSchema(ChoiceTask("4", ""), "task.json");
    Check(ppokit::schema::ShapeHash(task) != ppokit::schema::ShapeHash(four),
        "the category count is part of the shape hash");
    auto const unmasked = ppokit::schema::ParseTaskSchema(ChoiceTask("3", ""), "task.json");
    Check(ppokit::schema::ShapeHash(task) == ppokit::schema::ShapeHash(unmasked)
            && ppokit::schema::SemanticHash(task) != ppokit::schema::SemanticHash(unmasked),
        "a mask changes the decision contract, not the shapes");

    auto const parse = [](std::string const& categories, std::string const& extra) {
        return [categories, extra] { ppokit::schema::ParseTaskSchema(ChoiceTask(categories, extra), "task.json"); };
    };
    Check(ThrowsWith(parse("1", ""), "at least 2 categories"), "a one-category choice is refused");
    Check(ThrowsWith(parse("0", ""), "categories"), "zero categories are refused");
    Check(ThrowsWith(parse("3", R"(, "mask": "context", "bounds": [0, 1])"), "bounds"),
        "bounds do not apply to a categorical action");
    Check(ThrowsWith(parse("4", R"(, "mask": "allowed")"), "expected 4"), "a mask of the wrong size is refused");
    Check(ThrowsWith(parse("3", R"(, "mask": "nowhere")"), "not a plain observation group"),
        "a mask naming no observation group is refused");
    std::string missing = ChoiceTask();
    missing.replace(missing.find(R"("categories": 3, )"), std::strlen(R"("categories": 3, )"), "");
    Check(ThrowsWith([&missing] { ppokit::schema::ParseTaskSchema(missing, "task.json"); }, "categories"),
        "a categorical action without categories is refused");
}

void GraphSchemaRequiresTheCategoricalHead()
{
    auto const task = ppokit::schema::ParseTaskSchema(ChoiceTask(), "task.json");
    auto const graphs = ppokit::schema::ParseBlockGraph(ChoiceGraph(), "graph.json", task);
    Check(graphs.actor.outputs == std::vector<std::string>{"aim", "fire", "choice"},
        "actor outputs follow the order Gaussian, Bernoulli, categorical");
    ppokit::graph::Graph actor = ppokit::schema::BuildGraph(graphs.actor);
    Check(actor.OutputCount() == 3 && actor.OutputShape(2) == ppokit::graph::Shape::Vector(3),
        "the categorical head outputs one logit per category");
    Check(ThrowsWith([&task] { ppokit::schema::ParseBlockGraph(ChoiceGraph(false), "graph.json", task); },
              "categorical_head"),
        "a task with a categorical action needs a categorical head");

    // A task without categorical action: the head is refused, and nothing is added on its own.
    std::string legacyTask = ChoiceTask();
    std::size_t const begin = legacyTask.find(R"(    "choice":)");
    std::size_t const end = legacyTask.find(R"(    "fire":)");
    legacyTask.erase(begin, end - begin);
    auto const legacy = ppokit::schema::ParseTaskSchema(legacyTask, "task.json");
    Check(ThrowsWith([&legacy] { ppokit::schema::ParseBlockGraph(ChoiceGraph(), "graph.json", legacy); },
              "no categorical action"),
        "a categorical head without categorical action is refused");
    auto const legacyGraphs = ppokit::schema::ParseBlockGraph(ChoiceGraph(false), "graph.json", legacy);
    Check(legacyGraphs.actor.outputs == std::vector<std::string>{"aim", "fire"},
        "a graph without categorical head keeps its two outputs");
    Check(ppokit::schema::MakePolicyLayout(legacyGraphs, legacy).heads.categorical.empty(),
        "no categorical component appears in a layout that declares none");
}

constexpr std::size_t ObservationSize = 6;
constexpr std::size_t ActionSize = 3;
using Learner = ppokit::graph::GraphLearner<ObservationSize, ActionSize>;

/** @brief One-step episodes: the context names the right choice; one wrong choice may be forbidden. */
class ChoiceBandit final
{
public:
    explicit ChoiceBandit(std::uint32_t seed) : engine_(seed) {}

    Learner::Observation Next()
    {
        target_ = engine_() % 3;
        Learner::Observation observation{};
        observation[target_] = 1.F;
        observation[3] = observation[4] = observation[5] = 1.F;
        std::size_t const forbidden = engine_() % 3;
        if (forbidden != target_)
        {
            observation[3 + forbidden] = 0.F;
        }
        return observation;
    }

    /** @brief 1 for the right choice, plus terms teaching the aim (0.5) and the fire decision (target 0). */
    double Reward(Learner::Action const& action) const
    {
        double const aimError = static_cast<double>(action[0]) - 0.5;
        bool const fired = action[2] > 0.5F;
        return (static_cast<std::size_t>(action[1]) == target_ ? 1.0 : 0.0) - aimError * aimError
            + (fired == (target_ == 0) ? 0.3 : 0.0);
    }

private:
    std::mt19937 engine_;
    std::size_t target_ = 0;
};

/**
 * @brief Settings of the learning checks below.
 * @details Random draws and libm differ between platforms, so a learning check must not
 * depend on one trajectory: with this rate and the KL guard the checks hold for 40
 * different seeds, the Gaussian action ending within 0.08 of its target (0.2 is asserted).
 * A rate of 0.01 without guard let the Gaussian mean diverge on some seeds.
 */
ppokit::core::PpoSettings FastSettings()
{
    ppokit::core::PpoSettings settings;
    settings.actorLearningRate = 0.003;
    settings.criticLearningRate = 0.01;
    settings.targetKl = 0.02;
    settings.minibatch = 32;
    settings.epochs = 4;
    settings.seed = 5;
    return settings;
}

/** @brief Fills one rollout and updates; returns false if a forbidden category was ever chosen. */
bool TrainOneUpdate(Learner& learner, Learner::Buffer& buffer, ChoiceBandit& bandit)
{
    bool maskRespected = true;
    while (!buffer.Full())
    {
        Learner::Observation const observation = bandit.Next();
        auto const decision = learner.Decide(observation);
        std::size_t const choice = static_cast<std::size_t>(decision.action[1]);
        maskRespected = maskRespected && choice < 3 && observation[3 + choice] > 0.5F;
        ppokit::runtime::Transition<double, ObservationSize, ActionSize> row;
        row.observation = observation;
        row.action = decision.action;
        row.logProbability = decision.logProbability;
        row.value = decision.value;
        row.reward = bandit.Reward(decision.action);
        row.end = ppokit::runtime::StepEnd::Terminated;
        buffer.Append(row);
    }
    learner.Update(buffer);
    return maskRespected;
}

std::uint64_t ParameterHash(ppokit::graph::Graph& network, std::uint64_t hash = 14695981039346656037ULL)
{
    for (ppokit::graph::Parameter* const parameter : network.Parameters())
    {
        for (float const value : parameter->value)
        {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            hash = (hash ^ bits) * 1099511628211ULL;
        }
    }
    return hash;
}

Learner MakeLearner(ppokit::schema::TaskSchema const& task, ppokit::schema::BlockGraphSchema const& graphs)
{
    return Learner(ppokit::schema::BuildGraph(graphs.actor), ppokit::schema::BuildGraph(graphs.critic),
        ppokit::schema::MakePolicyLayout(graphs, task), FastSettings());
}

void MixedPolicyLearnsAndResumes()
{
    auto const task = ppokit::schema::ParseTaskSchema(ChoiceTask(), "task.json");
    auto const graphs = ppokit::schema::ParseBlockGraph(ChoiceGraph(), "graph.json", task);
    auto const identity = ppokit::schema::ArtifactIdentityOf(task, graphs);
    Learner learner = MakeLearner(task, graphs);
    Learner::Buffer buffer(128);
    ChoiceBandit bandit(17);
    bool maskRespected = true;
    for (std::size_t update = 0; update < 100; ++update)
    {
        maskRespected = TrainOneUpdate(learner, buffer, bandit) && maskRespected;
    }
    Check(maskRespected, "a forbidden category is never sampled during collection");
    for (std::size_t target = 0; target < 3; ++target)
    {
        Learner::Observation observation{};
        observation[target] = 1.F;
        observation[3] = observation[4] = observation[5] = 1.F;
        Learner::Action const action = learner.Mean(observation);
        Check(static_cast<std::size_t>(action[1]) == target, "PPO learned the right category of each context");
        Check((action[2] > 0.5F) == (target == 0), "PPO learned the Bernoulli decision next to it");
        Check(std::abs(action[0] - 0.5F) < 0.2F, "PPO learned the Gaussian action next to it");
        // The mask overrides what was learned: the right category forbidden, another one is taken.
        observation[3 + target] = 0.F;
        Learner::Action const masked = learner.Mean(observation);
        Check(static_cast<std::size_t>(masked[1]) != target, "the deterministic action respects the mask");
    }

    // Resume: a reloaded training state gives the same next update, bit for bit.
    std::filesystem::path const directory = std::filesystem::temp_directory_path() / "ppokit_categorical_tests";
    std::filesystem::create_directories(directory);
    std::filesystem::path const training = directory / "training.ckpt";
    std::filesystem::path const policy = directory / "policy.ckpt";
    learner.SaveTraining(training, identity);
    learner.SavePolicy(policy, identity);
    Learner resumed = MakeLearner(task, graphs);
    resumed.LoadTraining(training, identity);
    ChoiceBandit straightBandit(31);
    ChoiceBandit resumedBandit(31);
    Learner::Buffer resumedBuffer(128);
    TrainOneUpdate(learner, buffer, straightBandit);
    TrainOneUpdate(resumed, resumedBuffer, resumedBandit);
    Check(ParameterHash(learner.Actor()) == ParameterHash(resumed.Actor())
            && ParameterHash(learner.Critic()) == ParameterHash(resumed.Critic()),
        "a resumed categorical policy continues bit for bit");

    Learner inference = MakeLearner(task, graphs);
    inference.LoadPolicy(policy, identity);
    resumed.LoadPolicy(policy, identity);
    Learner::Observation probe{0.F, 1.F, 0.F, 1.F, 1.F, 1.F};
    Check(inference.Mean(probe) == resumed.Mean(probe), "a saved policy gives the same deterministic action");

    // Another category count is another network: its checkpoint is refused, not reinterpreted.
    auto const fourTask = ppokit::schema::ParseTaskSchema(ChoiceTask("4", ""), "task.json");
    auto const fourGraphs = ppokit::schema::ParseBlockGraph(ChoiceGraph(), "graph.json", fourTask);
    Learner four = MakeLearner(fourTask, fourGraphs);
    bool refused = false;
    try
    {
        four.LoadPolicy(policy, ppokit::schema::ArtifactIdentityOf(fourTask, fourGraphs));
    }
    catch (std::exception const&)
    {
        refused = true;
    }
    Check(refused, "a checkpoint of another category count is refused");
    std::filesystem::remove_all(directory);
}

/** @brief Team models with a single categorical head of three choices per agent. */
ppokit::graph::Graph TeamActor()
{
    ppokit::graph::Graph actor;
    auto const input = actor.AddInput("agent", ppokit::graph::Shape::Vector(3));
    auto const trunk = actor.AddNode("trunk",
        std::make_unique<ppokit::graph::MlpNode>(3, 1, 16, ppokit::graph::Activation::Tanh), {input});
    auto const head = actor.AddNode("choice",
        std::make_unique<ppokit::graph::HeadNode>(ppokit::graph::HeadKind::Categorical, 16, 3), {trunk});
    actor.AddOutput(head);
    return actor;
}

ppokit::graph::Graph TeamCritic()
{
    ppokit::graph::Graph critic;
    auto const input = critic.AddInput("team", ppokit::graph::Shape::Vector(6));
    auto const trunk = critic.AddNode("trunk",
        std::make_unique<ppokit::graph::MlpNode>(6, 1, 16, ppokit::graph::Activation::Tanh), {input});
    auto const head = critic.AddNode("value",
        std::make_unique<ppokit::graph::HeadNode>(ppokit::graph::HeadKind::Value, 16, 1), {trunk});
    critic.AddOutput(head);
    return critic;
}

ppokit::heads::ActionHeads TeamHeads()
{
    ppokit::heads::ActionHeads heads;
    ppokit::heads::CategoricalComponent choice;
    choice.axis = 0;
    choice.categories = 3;
    heads.categorical.push_back(choice);
    return heads;
}

ppokit::graph::TeamGraphModels MakeTeamModels()
{
    return ppokit::graph::TeamGraphModels(TeamActor(), TeamCritic(),
        {{0, ppokit::graph::Shape::Vector(3), std::nullopt}}, {{0, ppokit::graph::Shape::Vector(6), std::nullopt}},
        FastSettings(), 3, 6, 1, TeamHeads());
}

/** @brief A generator of Gaussian actions only, as historical clients of the hosted trainer. */
struct GaussianOnlyRandom final
{
    std::mt19937 engine{1};

    void Shuffle(std::vector<std::size_t>& order) { std::shuffle(order.begin(), order.end(), engine); }
    float Normal(float mean, float deviation)
    {
        std::normal_distribution<float> distribution(mean, deviation);
        return distribution(engine);
    }
};

void TeamPolicyLearnsCategoricalActions()
{
    using Trainer = ppokit::runtime::HostedTrainer<ppokit::graph::TeamGraphModels, ppokit::graph::StandardTeamRandom>;
    ppokit::graph::TeamGraphModels models = MakeTeamModels();
    ppokit::graph::StandardTeamRandom random(3);
    ppokit::runtime::TeamPpoSettings settings;
    settings.minibatch = 32;
    settings.epochs = 4;
    Trainer trainer(models, random, 2, 64, settings, models.Heads());
    Check(trainer.OutputSize() == 3 && trainer.ActionSize() == 1, "a team actor row holds the three logits");

    std::mt19937 environment(23);
    std::array<float, 6> observations{};
    std::array<float, 6> nextCritic{};
    std::array<float const*, 2> const observationRows{observations.data(), observations.data() + 3};
    std::array<float const*, 2> const criticRows{observations.data(), observations.data()};
    std::array<float const*, 2> const nextRows{nextCritic.data(), nextCritic.data()};
    std::array<ppokit::runtime::AgentPresence, 2> const presence{
        ppokit::runtime::AgentPresence::Active, ppokit::runtime::AgentPresence::Active};
    std::array<ppokit::runtime::StepEnd, 2> const ends{
        ppokit::runtime::StepEnd::Terminated, ppokit::runtime::StepEnd::Terminated};
    std::array<float, 2> actions{};
    std::array<float, 2> rewards{};
    while (trainer.CompletedUpdates() < 60)
    {
        std::array<std::size_t, 2> const targets{environment() % 3, environment() % 3};
        observations.fill(0.F);
        observations[targets[0]] = 1.F;
        observations[3 + targets[1]] = 1.F;
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        for (std::size_t agent = 0; agent < 2; ++agent)
        {
            Check(actions[agent] == 0.F || actions[agent] == 1.F || actions[agent] == 2.F,
                "a team categorical action is a category number");
            rewards[agent] = static_cast<std::size_t>(actions[agent]) == targets[agent] ? 1.F : 0.F;
        }
        trainer.Observe(nextRows.data(), rewards.data(), ends.data());
    }
    Check(trainer.LastUpdate().actionStdMean == 0.F && trainer.LastUpdate().entropy >= 0.F,
        "a policy without Gaussian action reports no deviation and a non-negative entropy");
    for (std::size_t first = 0; first < 3; ++first)
    {
        std::size_t const second = (first + 1) % 3;
        observations.fill(0.F);
        observations[first] = 1.F;
        observations[3 + second] = 1.F;
        trainer.ChooseDeterministicActions(observationRows.data(), actions.data());
        Check(static_cast<std::size_t>(actions[0]) == first && static_cast<std::size_t>(actions[1]) == second,
            "MAPPO learned the right category of each agent");
    }

    ppokit::graph::TeamGraphModels gaussianClientModels = MakeTeamModels();
    GaussianOnlyRandom gaussianOnly;
    Check(ThrowsWith(
              [&] {
                  ppokit::runtime::HostedTrainer<ppokit::graph::TeamGraphModels, GaussianOnlyRandom> refused(
                      gaussianClientModels, gaussianOnly, 2, 8, settings, gaussianClientModels.Heads());
              },
              "Uniform()"),
        "categorical team actions need a generator with Uniform()");
    Check(ThrowsWith(
              [] {
                  ppokit::graph::TeamGraphModels(TeamActor(), TeamCritic(),
                      {{0, ppokit::graph::Shape::Vector(3), std::nullopt}},
                      {{0, ppokit::graph::Shape::Vector(6), std::nullopt}}, FastSettings(), 3, 6, 1);
              },
              "Gaussian head"),
        "team models of Gaussian actions refuse an actor without Gaussian head");
}

} // namespace

int main()
{
    TaskSchemaReadsCategoricalGroups();
    GraphSchemaRequiresTheCategoricalHead();
    MixedPolicyLearnsAndResumes();
    TeamPolicyLearnsCategoricalActions();
    if (failures != 0)
    {
        std::cerr << failures << " categorical policy check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit categorical policy tests passed\n";
    return EXIT_SUCCESS;
}
