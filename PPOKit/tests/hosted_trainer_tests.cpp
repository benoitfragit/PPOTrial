/**
 * @file PPOKit/tests/hosted_trainer_tests.cpp
 * @brief Hosted MAPPO: the test's own loop drives a team of three agents and calls the
 *        trainer each step, as a client simulation would.
 *
 * Team reach: each agent moves on a line towards its own target; the team shares one
 * reward, minus the mean distance to the targets. The third agent is destroyed halfway
 * through every episode: it stops moving, still counts in the team reward, and must not
 * train the actor. The centralized critic sees the whole team.
 *
 * Plus the mechanics with instrumented models: call order, padding rows, masked rows, and
 * the batches of the graph models against their rows one by one.
 * Smoke tests of the trainer, not convergence claims.
 */
#include "ppokit/graph/team_graph_models.hpp"
#include "ppokit/runtime/hosted_trainer.hpp"
#include "ppokit/schema/block_graph_schema.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ppokit::runtime::AgentPresence;
using ppokit::runtime::HostedTrainer;
using ppokit::runtime::StepEnd;
using ppokit::runtime::TeamPpoSettings;

constexpr std::size_t Agents = 3;
using Models = ppokit::graph::TeamGraphModels;
using Trainer = HostedTrainer<Models, ppokit::graph::StandardTeamRandom>;
/** @brief One agent's rows in the team reach task. */
using Observation = std::array<float, 2>;
using CriticInput = std::array<float, 2 * Agents>;
using Actions = std::array<float, Agents>;

int failures = 0;

/** @brief One pointer per agent row, as the trainer takes them. */
template<typename Row, std::size_t Count>
std::array<float const*, Count> RowsOf(std::array<Row, Count> const& rows) noexcept
{
    std::array<float const*, Count> pointers{};
    for (std::size_t agent = 0; agent < Count; ++agent)
    {
        pointers[agent] = rows[agent].data();
    }
    return pointers;
}

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief The client's simulation: it owns its loop and its episode logic. */
class TeamReach final
{
public:
    static constexpr int EpisodeSteps = 12;
    static constexpr int DestroyedAt = 6;
    static constexpr float Speed = 0.25F;

    explicit TeamReach(std::uint32_t seed) : rng_(seed) { Reset(); }

    void Reset()
    {
        std::uniform_real_distribution<float> uniform(-1.F, 1.F);
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            position_[agent] = uniform(rng_);
            target_[agent] = uniform(rng_);
        }
        step_ = 0;
    }

    bool Available(std::size_t agent) const noexcept { return agent != Agents - 1 || step_ < DestroyedAt; }

    std::array<Observation, Agents> Observations() const
    {
        std::array<Observation, Agents> observations{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            observations[agent] = {position_[agent], target_[agent]};
        }
        return observations;
    }

    /** @brief Every agent's critic input is the whole team. */
    std::array<CriticInput, Agents> Critics() const
    {
        CriticInput team{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            team[2 * agent] = position_[agent];
            team[2 * agent + 1] = target_[agent];
        }
        std::array<CriticInput, Agents> critics{};
        critics.fill(team);
        return critics;
    }

    /** @brief Applies the actions of the available agents; returns the shared reward. */
    float Step(Actions const& actions)
    {
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            if (Available(agent))
            {
                float const velocity = std::clamp(actions[agent], -1.F, 1.F);
                position_[agent] = std::clamp(position_[agent] + Speed * velocity, -1.5F, 1.5F);
            }
        }
        ++step_;
        return -MeanDistance();
    }

    bool TimeUp() const noexcept { return step_ >= EpisodeSteps; }

    float MeanDistance() const noexcept
    {
        float distance = 0.F;
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            distance += std::abs(position_[agent] - target_[agent]);
        }
        return distance / static_cast<float>(Agents);
    }

private:
    std::mt19937 rng_;
    std::array<float, Agents> position_{};
    std::array<float, Agents> target_{};
    int step_ = 0;
};

/** @brief Mean final distance of the deterministic policy on fresh episodes. */
float EvaluatePolicy(Models& models, std::uint32_t seed)
{
    constexpr int Episodes = 100;
    TeamReach simulation(seed);
    float total = 0.F;
    for (int episode = 0; episode < Episodes; ++episode)
    {
        simulation.Reset();
        while (!simulation.TimeUp())
        {
            auto const observations = simulation.Observations();
            auto const rows = RowsOf(observations);
            Actions means{};
            models.ActorMeans(rows.data(), Agents, means.data());
            simulation.Step(means);
        }
        total += simulation.MeanDistance();
    }
    return total / Episodes;
}

/** @brief Graph models of the team reach task, the same for the same seed. */
Models MakeModels(std::uint32_t seed, double maximumGradientNorm = 0.0)
{
    auto const task = ppokit::schema::LoadTaskSchema(PPOKIT_TEAM_REACH_TASK);
    auto const graphs = ppokit::schema::LoadBlockGraph(PPOKIT_TEAM_REACH_GRAPH, task);
    ppokit::core::PpoSettings modelSettings;
    modelSettings.actorLearningRate = 3e-3;
    modelSettings.criticLearningRate = 3e-3;
    modelSettings.maxGradientNorm = maximumGradientNorm;
    modelSettings.seed = seed;
    return Models(ppokit::schema::BuildGraph(graphs.actor), ppokit::schema::BuildGraph(graphs.critic),
        ppokit::schema::MakeInputSlices(graphs.actor, "actor", task),
        ppokit::schema::MakeCriticInputSlices(graphs.critic, task), modelSettings, task.observation.size,
        task.critic->size, task.actionSize);
}

/** @brief The configured norm limit applies independently to actor and critic gradients. */
void TeamGradientClipping()
{
    constexpr double limit = 0.25;
    Models models = MakeModels(5, limit);
    std::array<float, 2> const observation{1.F, -1.F};
    std::array<float, 2 * Agents> const critic{1.F, -1.F, 2.F, -2.F, 3.F, -3.F};
    float const* observationRow[] = {observation.data()};
    float const* criticRow[] = {critic.data()};
    float output = 0.F;
    float const gradient = 100.F;
    models.ActorForward(observationRow, 1, &output);
    models.ActorBackwardAndStep(&gradient, &gradient);
    models.CriticForward(criticRow, 1, &output);
    models.CriticBackwardAndStep(&gradient);
    for (auto* graph : {&models.Actor(), &models.Critic()})
    {
        double squares = 0.0;
        for (auto const* parameter : graph->Parameters())
            for (float const value : parameter->gradient) squares += static_cast<double>(value) * value;
        double const norm = std::sqrt(squares);
        Check(norm > limit * 0.99 && norm <= limit * 1.00001,
            "team models: each optimizer clips its global gradient norm");
    }
}

/** @brief Whether two graphs hold the same parameter values, bit for bit. */
bool SameParameters(ppokit::graph::Graph& left, ppokit::graph::Graph& right)
{
    auto const leftParameters = left.Parameters();
    auto const rightParameters = right.Parameters();
    if (leftParameters.size() != rightParameters.size())
    {
        return false;
    }
    for (std::size_t tensor = 0; tensor < leftParameters.size(); ++tensor)
    {
        auto const& a = leftParameters[tensor]->value;
        auto const& b = rightParameters[tensor]->value;
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0)
        {
            return false;
        }
    }
    return true;
}

/** @brief Whether two graphs hold the same accumulated parameter gradients, bit for bit. */
bool SameGradients(ppokit::graph::Graph& left, ppokit::graph::Graph& right)
{
    auto const leftParameters = left.Parameters();
    auto const rightParameters = right.Parameters();
    if (leftParameters.size() != rightParameters.size())
    {
        return false;
    }
    for (std::size_t tensor = 0; tensor < leftParameters.size(); ++tensor)
    {
        auto const& a = leftParameters[tensor]->gradient;
        auto const& b = rightParameters[tensor]->gradient;
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0)
        {
            return false;
        }
    }
    return true;
}

/**
 * @brief More rows than the models run at once, padding rows among them: the outputs and
 *        the accumulated gradients are those of the same rows passed one by one through
 *        the graphs, bit for bit.
 */
void TeamBatchesAreRowsOneByOne()
{
    constexpr std::size_t Rows = 2 * Models::BatchRows + 7;
    Models batched = MakeModels(11);
    Models reference = MakeModels(11);
    auto const task = ppokit::schema::LoadTaskSchema(PPOKIT_TEAM_REACH_TASK);
    auto const graphs = ppokit::schema::LoadBlockGraph(PPOKIT_TEAM_REACH_GRAPH, task);
    ppokit::graph::InputBinder actorInputs(ppokit::schema::MakeInputSlices(graphs.actor, "actor", task),
        task.observation.size);
    ppokit::graph::InputBinder criticInputs(ppokit::schema::MakeCriticInputSlices(graphs.critic, task),
        task.critic->size);

    std::mt19937 rng(13);
    std::uniform_real_distribution<float> uniform(-1.F, 1.F);
    std::vector<Observation> observations(Rows);
    std::vector<CriticInput> critics(Rows);
    std::vector<float const*> observationRows(Rows, nullptr);
    std::vector<float const*> criticRows(Rows, nullptr);
    std::vector<float> meanGradients(Rows);
    std::vector<float> valueGradients(Rows);
    for (std::size_t row = 0; row < Rows; ++row)
    {
        for (float& value : observations[row]) value = uniform(rng);
        for (float& value : critics[row]) value = uniform(rng);
        meanGradients[row] = uniform(rng);
        valueGradients[row] = uniform(rng);
        // One row in five is padding, as past the end of the last minibatch of an update.
        if (row % 5 != 3)
        {
            observationRows[row] = observations[row].data();
            criticRows[row] = critics[row].data();
        }
    }

    std::vector<float> means(Rows, 9.F);
    std::vector<float> values(Rows, 9.F);
    float const logStdGradient = 0.F;
    batched.ActorForward(observationRows.data(), Rows, means.data());
    batched.ActorBackwardAndStep(meanGradients.data(), &logStdGradient);
    batched.CriticForward(criticRows.data(), Rows, values.data());
    batched.CriticBackwardAndStep(valueGradients.data());

    // The twin still has the initial weights: its graphs run the same rows one by one.
    ppokit::graph::Graph& actor = reference.Actor();
    ppokit::graph::Graph& critic = reference.Critic();
    actor.ZeroGradients();
    critic.ZeroGradients();
    bool same = batched.OutputSize() == 1;
    for (std::size_t row = 0; row < Rows; ++row)
    {
        if (observationRows[row] == nullptr)
        {
            same = same && means[row] == 0.F && values[row] == 0.F;
            continue;
        }
        same = same && actor.Forward(actorInputs.Bind(observationRows[row])).values[0] == means[row];
        actor.Backward(&meanGradients[row]);
        same = same && critic.Forward(criticInputs.Bind(criticRows[row])).values[0] == values[row];
        critic.Backward(&valueGradients[row]);
    }
    Check(same, "team models: batches give the outputs of their rows one by one, zeros for padding rows");
    Check(SameGradients(batched.Actor(), actor) && SameGradients(batched.Critic(), critic),
        "team models: batches accumulate the gradients of their rows one by one, bit for bit");
}

/**
 * @brief A team of 3 in rows 0, 2 and 4 of 5 (rows 1 and 3 absent) trains exactly as the
 *        same team in 3 rows: same actions, statistics and weights, bit for bit.
 */
void AbsentRowsTrainAsASmallerTeam()
{
    constexpr std::size_t Rows = 5;
    constexpr std::array<std::size_t, Agents> RowOf{0, 2, 4};
    Models compact = MakeModels(5);
    Models spread = MakeModels(5);
    ppokit::graph::StandardTeamRandom compactRandom(11);
    ppokit::graph::StandardTeamRandom spreadRandom(11);
    TeamPpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 3;
    Trainer compactTrainer(compact, compactRandom, Agents, 24, settings);
    Trainer spreadTrainer(spread, spreadRandom, Rows, 24, settings);
    TeamReach simulation(3);
    bool same = true;
    int updates = 0;
    while (updates < 3)
    {
        auto const observations = simulation.Observations();
        auto const critics = simulation.Critics();
        auto const observationRows = RowsOf(observations);
        auto const criticRows = RowsOf(critics);
        std::array<AgentPresence, Agents> compactPresence{};
        std::array<float const*, Rows> spreadObservations{};
        std::array<float const*, Rows> spreadCritics{};
        std::array<AgentPresence, Rows> spreadPresence{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            AgentPresence const presence =
                simulation.Available(agent) ? AgentPresence::Active : AgentPresence::Destroyed;
            compactPresence[agent] = presence;
            spreadPresence[RowOf[agent]] = presence;
            spreadObservations[RowOf[agent]] = observationRows[agent];
            spreadCritics[RowOf[agent]] = criticRows[agent];
        }
        Actions compactActions{};
        std::array<float, Rows> spreadActions{};
        spreadActions.fill(7.F);
        compactTrainer.ChooseActions(observationRows.data(), criticRows.data(), compactPresence.data(),
            compactActions.data());
        spreadTrainer.ChooseActions(spreadObservations.data(), spreadCritics.data(), spreadPresence.data(),
            spreadActions.data());
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            same = same && compactActions[agent] == spreadActions[RowOf[agent]];
        }
        same = same && spreadActions[1] == 0.F && spreadActions[3] == 0.F;
        float const reward = simulation.Step(compactActions);
        StepEnd const end = simulation.TimeUp() ? StepEnd::Truncated : StepEnd::Running;
        auto const nextCriticValues = simulation.Critics();
        auto const nextCritics = RowsOf(nextCriticValues);
        std::array<float const*, Rows> spreadNextCritics{};
        std::array<float, Agents> compactRewards{};
        compactRewards.fill(reward);
        // Rewards of absent rows are ignored: give them noise.
        std::array<float, Rows> spreadRewards{reward, 99.F, reward, -99.F, reward};
        std::array<StepEnd, Agents> compactEnds{};
        compactEnds.fill(end);
        std::array<StepEnd, Rows> spreadEnds{};
        spreadEnds.fill(end);
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            spreadNextCritics[RowOf[agent]] = nextCritics[agent];
        }
        bool const compactUpdated =
            compactTrainer.Observe(nextCritics.data(), compactRewards.data(), compactEnds.data());
        bool const spreadUpdated =
            spreadTrainer.Observe(spreadNextCritics.data(), spreadRewards.data(), spreadEnds.data());
        same = same && compactUpdated == spreadUpdated;
        if (compactUpdated)
        {
            ++updates;
            auto const& a = compactTrainer.LastUpdate();
            auto const& b = spreadTrainer.LastUpdate();
            same = same && a.policyLoss == b.policyLoss && a.valueLoss == b.valueLoss
                && a.approximateKl == b.approximateKl && a.explainedVariance == b.explainedVariance
                && a.learnableRows == b.learnableRows && a.criticRows == b.criticRows
                && b.criticRows == Agents * 24;
        }
        if (simulation.TimeUp())
        {
            simulation.Reset();
        }
    }
    Check(same && SameParameters(compact.Actor(), spread.Actor()) && SameParameters(compact.Critic(), spread.Critic()),
        "absent rows: a team spread over larger rows trains bit for bit as the compact team");
}

void TeamLearnsToReach()
{
    Models models = MakeModels(5);
    ppokit::graph::StandardTeamRandom random(11);
    TeamPpoSettings settings;
    settings.minibatch = 64;
    settings.epochs = 4;
    Trainer trainer(models, random, Agents, 96, settings);
    // Probes stay attached the whole run: they only read, so the team must learn as without them.
    ppokit::graph::GraphProbes actorProbes(models.Actor());
    ppokit::graph::GraphProbes criticProbes(models.Critic());
    models.SetProbes(&actorProbes, &criticProbes);

    float const before = EvaluatePolicy(models, 777);
    TeamReach simulation(3);
    int updates = 0;
    bool availableRowsLearnable = true;
    while (updates < 60)
    {
        // The client's loop: observe, ask the trainer, advance, report.
        auto const observations = simulation.Observations();
        auto const critics = simulation.Critics();
        std::array<AgentPresence, Agents> presence{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            presence[agent] = simulation.Available(agent) ? AgentPresence::Active : AgentPresence::Destroyed;
        }
        Actions actions{};
        auto const observationRows = RowsOf(observations);
        auto const criticRows = RowsOf(critics);
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        float const reward = simulation.Step(actions);
        StepEnd const end = simulation.TimeUp() ? StepEnd::Truncated : StepEnd::Running;
        auto const nextCriticValues = simulation.Critics();
        auto const nextCritics = RowsOf(nextCriticValues);
        std::array<float, Agents> rewards{};
        rewards.fill(reward);
        std::array<StepEnd, Agents> ends{};
        ends.fill(end);
        if (trainer.CollectedTeamSteps() + 1 == trainer.TeamSteps())
        {
            // Last step before the update: the always available agent 0 is learnable on every row.
            auto const& rows = trainer.RolloutRows();
            for (std::size_t step = 0; step + 1 < trainer.TeamSteps(); ++step)
            {
                availableRowsLearnable = availableRowsLearnable && rows[step * Agents].learnable;
            }
        }
        bool const lastUpdate = updates + 1 == 60;
        if (lastUpdate && trainer.CollectedTeamSteps() + 1 == trainer.TeamSteps())
        {
            // The update starts inside the next Observe: probe only that one.
            actorProbes.Reset();
            criticProbes.Reset();
        }
        if (trainer.Observe(nextCritics.data(), rewards.data(), ends.data()))
        {
            ++updates;
            auto const& statistics = trainer.LastUpdate();
            Check(std::isfinite(statistics.policyLoss) && std::isfinite(statistics.valueLoss),
                "team reach: finite losses");
            Check(statistics.learnableRows < statistics.criticRows,
                "team reach: destroyed rows train the critic only");
        }
        if (simulation.TimeUp())
        {
            simulation.Reset();
        }
    }
    float const after = EvaluatePolicy(models, 777);
    std::cout << "hosted team reach: mean final distance " << before << " -> " << after << ", explained variance "
              << trainer.LastUpdate().explainedVariance << '\n';
    Check(availableRowsLearnable, "team reach: available agents are learnable");
    Check(after < 0.6F * before && after < 0.25F, "team reach: the team learns to reach its targets");
    Check(trainer.AtUpdateBoundary() && trainer.CompletedUpdates() == 60, "an update leaves the trainer at a boundary");
    auto const probed = actorProbes.Summary();
    bool measured = !probed.empty() && !criticProbes.Summary().empty();
    for (auto const& block : probed)
    {
        measured = measured && block.samples > 0 && (!block.hasGradient || block.gradientNorm > 0.0);
    }
    Check(measured, "team reach: the probes measure every block of the last update");
}

/** @brief Whether two optimizers are at the same step with the same moments, bit for bit. */
bool SameOptimizerState(ppokit::graph::Adam const& left, ppokit::graph::Adam const& right)
{
    auto const a = left.Save();
    auto const b = right.Save();
    return a.steps == b.steps && a.first == b.first && a.second == b.second;
}

/**
 * @brief Plays the team reach task until the trainer updates or its update throws.
 * @return True when the update threw.
 */
bool UpdateThrows(Trainer& trainer, TeamReach& simulation)
{
    for (;;)
    {
        auto const observations = simulation.Observations();
        auto const critics = simulation.Critics();
        std::array<AgentPresence, Agents> presence{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            presence[agent] = simulation.Available(agent) ? AgentPresence::Active : AgentPresence::Destroyed;
        }
        Actions actions{};
        auto const observationRows = RowsOf(observations);
        auto const criticRows = RowsOf(critics);
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        std::array<float, Agents> rewards{};
        rewards.fill(simulation.Step(actions));
        std::array<StepEnd, Agents> ends{};
        ends.fill(simulation.TimeUp() ? StepEnd::Truncated : StepEnd::Running);
        auto const nextCriticValues = simulation.Critics();
        auto const nextCritics = RowsOf(nextCriticValues);
        try
        {
            if (trainer.Observe(nextCritics.data(), rewards.data(), ends.data()))
            {
                return false;
            }
        }
        catch (std::runtime_error const&)
        {
            return true;
        }
        if (simulation.TimeUp())
        {
            simulation.Reset();
        }
    }
}

/**
 * @brief An update that throws after a whole epoch of minibatches leaves the graph models as
 *        before it: weights, log standard deviations and both optimizers, bit for bit.
 */
void InterruptedUpdateLeavesNoTrace()
{
    static_assert(ppokit::runtime::HasUpdateRollback<Models>::value, "the graph models can undo an update");
    Models models = MakeModels(5);
    Models untouched = MakeModels(5);
    ppokit::graph::StandardTeamRandom random(11);
    TeamPpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 2;
    Trainer trainer(models, random, Agents, 24, settings);
    bool changedBeforeTheFailure = false;
    ppokit::runtime::HostedUpdateHooks hooks;
    hooks.epochDone = [&](std::size_t epoch) {
        if (epoch == 1)
        {
            // Every minibatch of the first epoch has stepped both networks by now.
            changedBeforeTheFailure = !SameParameters(models.Actor(), untouched.Actor())
                && !SameParameters(models.Critic(), untouched.Critic())
                && !SameOptimizerState(models.ActorOptimizer(), untouched.ActorOptimizer());
            throw std::runtime_error("the host fails between two epochs");
        }
    };
    trainer.SetHooks(hooks);
    TeamReach simulation(3);
    bool const threw = UpdateThrows(trainer, simulation);
    Check(threw && changedBeforeTheFailure, "the update fails after minibatches have changed both networks");
    Check(SameParameters(models.Actor(), untouched.Actor()) && SameParameters(models.Critic(), untouched.Critic()),
        "an interrupted update leaves the weights and the log standard deviations as before it");
    Check(SameOptimizerState(models.ActorOptimizer(), untouched.ActorOptimizer())
            && SameOptimizerState(models.CriticOptimizer(), untouched.CriticOptimizer()),
        "an interrupted update leaves both optimizers as before it");
    Check(trainer.CompletedUpdates() == 0 && trainer.LastUpdate().update == 0 && trainer.LastUpdate().policyLoss == 0.F
            && trainer.LastUpdate().criticRows == 0,
        "an interrupted update is not counted and reports no statistics");

    // The same failure after a completed update goes back to that update, not to the start.
    Models trained = MakeModels(5);
    Models reference = MakeModels(5);
    ppokit::graph::StandardTeamRandom trainedRandom(11);
    ppokit::graph::StandardTeamRandom referenceRandom(11);
    Trainer failing(trained, trainedRandom, Agents, 24, settings);
    Trainer plain(reference, referenceRandom, Agents, 24, settings);
    TeamReach trainedSimulation(3);
    TeamReach referenceSimulation(3);
    Check(!UpdateThrows(failing, trainedSimulation) && !UpdateThrows(plain, referenceSimulation)
            && SameParameters(trained.Actor(), reference.Actor()),
        "a first update completes, the same on both teams");
    failing.SetHooks(hooks);
    Check(UpdateThrows(failing, trainedSimulation), "the second update fails");
    Check(SameParameters(trained.Actor(), reference.Actor()) && SameParameters(trained.Critic(), reference.Critic())
            && SameOptimizerState(trained.ActorOptimizer(), reference.ActorOptimizer())
            && SameOptimizerState(trained.CriticOptimizer(), reference.CriticOptimizer())
            && failing.CompletedUpdates() == 1,
        "a failure during the second update keeps the models of the first one");
}

/** @brief Models that record what the trainer sends, for the mechanics. */
struct RecordingModels final
{
    std::size_t paddingRows = 0;
    std::size_t actorSteps = 0;
    std::size_t criticSteps = 0;
    float maskedGradient = 0.F;
    float trainingMeanShift = 0.F;
    std::vector<float const*> lastActorRows;

    std::size_t ObservationSize() const noexcept { return 1; }
    std::size_t CriticSize() const noexcept { return 1; }
    std::size_t ActionSize() const noexcept { return 1; }
    float LogStd(std::size_t) const { return -1.F; }
    void ActorMeans(float const* const* rows, std::size_t count, float* means)
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            means[row] = rows[row] == nullptr ? 0.F : 0.1F * rows[row][0];
        }
    }
    void CriticValues(float const* const* rows, std::size_t count, float* values)
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            paddingRows += rows[row] == nullptr ? 1 : 0;
            values[row] = rows[row] == nullptr ? 0.F : rows[row][0];
        }
    }
    void ActorForward(float const* const* rows, std::size_t count, float* means)
    {
        lastActorRows.assign(rows, rows + count);
        ActorMeans(rows, count, means);
        for (std::size_t row = 0; row < count; ++row)
        {
            if (rows[row] != nullptr) means[row] += trainingMeanShift;
        }
    }
    void ActorBackwardAndStep(float const* gradients, float const*)
    {
        // Observations of destroyed agents are negative in this test.
        for (std::size_t row = 0; row < lastActorRows.size(); ++row)
        {
            if (lastActorRows[row] != nullptr && lastActorRows[row][0] < 0.F)
            {
                maskedGradient += std::abs(gradients[row]);
            }
        }
        ++actorSteps;
    }
    /** @brief Training forward: same values, padding not counted (only the baselines are). */
    void CriticForward(float const* const* rows, std::size_t count, float* values)
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            values[row] = rows[row] == nullptr ? 0.F : rows[row][0];
        }
    }
    void CriticBackwardAndStep(float const*) { ++criticSteps; }
};

/** @brief A KL violation skips the actor step while the critic still learns. */
void TargetKlGuard()
{
    for (float const target : {0.F, 0.01F})
    {
        RecordingModels models;
        ppokit::graph::StandardTeamRandom random(7);
        TeamPpoSettings settings;
        settings.minibatch = 2;
        settings.epochs = 2;
        settings.targetKl = target;
        HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 2, settings);
        using Row = std::array<float, 1>;
        std::array<Row, 2> const observations{{{1.F}, {-1.F}}};
        std::array<Row, 2> const critics{{{0.5F}, {0.5F}}};
        auto const observationRows = RowsOf(observations);
        auto const criticRows = RowsOf(critics);
        std::array<AgentPresence, 2> const presence{AgentPresence::Active, AgentPresence::Destroyed};
        std::array<float, 2> actions{};
        std::array<float, 2> const rewards{1.F, 1.F};
        std::array<StepEnd, 2> const ends{StepEnd::Running, StepEnd::Running};
        for (int step = 0; step < 2; ++step)
        {
            trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
            if (step == 1) models.trainingMeanShift = 100.F;
            trainer.Observe(criticRows.data(), rewards.data(), ends.data());
        }
        auto const& statistics = trainer.LastUpdate();
        Check(models.criticSteps == 4, "target KL: critic updates every minibatch");
        if (target == 0.F)
            Check(models.actorSteps > 0 && statistics.actorKlSkips == 0, "target KL: zero disables the guard");
        else
            Check(models.actorSteps == 0 && statistics.actorKlSkips > 0, "target KL: violation skips actor steps");
    }
}

/** @brief A non-finite objective stops the update before any gradient reaches the models. */
void NonFiniteUpdateIsRefused()
{
    static_assert(!ppokit::runtime::HasUpdateRollback<RecordingModels>::value,
        "models without BeginUpdate and RollbackUpdate are driven as before");
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(7);
    TeamPpoSettings settings;
    settings.minibatch = 2;
    settings.epochs = 1;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 2, settings);
    using Row = std::array<float, 1>;
    std::array<Row, 2> const observations{{{1.F}, {2.F}}};
    std::array<Row, 2> const critics{{{0.5F}, {0.5F}}};
    auto const observationRows = RowsOf(observations);
    auto const criticRows = RowsOf(critics);
    std::array<AgentPresence, 2> const presence{AgentPresence::Active, AgentPresence::Active};
    std::array<float, 2> actions{};
    std::array<float, 2> const rewards{1.F, 0.F};
    std::array<StepEnd, 2> const ends{StepEnd::Running, StepEnd::Running};
    bool refused = false;
    for (int step = 0; step < 2 && !refused; ++step)
    {
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        if (step == 1) models.trainingMeanShift = std::numeric_limits<float>::quiet_NaN();
        try
        {
            trainer.Observe(criticRows.data(), rewards.data(), ends.data());
        }
        catch (std::runtime_error const& error)
        {
            refused = std::string(error.what()).find("non-finite PPO objective") != std::string::npos;
        }
    }
    Check(refused && models.actorSteps == 0, "a non-finite objective is refused before the actor steps");
    Check(trainer.CompletedUpdates() == 0, "a refused update is not counted");
}

/**
 * @brief A head output the objective does not catch still sends nothing to the models.
 * @details An infinite mean gives a log-probability of -infinity: the bounded ratio is
 * finite, so is the objective, but 0 x infinity in the mean gradient is NaN.
 */
void NonFiniteGradientIsRefused()
{
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(7);
    TeamPpoSettings settings;
    settings.minibatch = 2;
    settings.epochs = 1;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 2, settings);
    using Row = std::array<float, 1>;
    std::array<Row, 2> const observations{{{1.F}, {2.F}}};
    std::array<Row, 2> const critics{{{0.5F}, {0.5F}}};
    auto const observationRows = RowsOf(observations);
    auto const criticRows = RowsOf(critics);
    std::array<AgentPresence, 2> const presence{AgentPresence::Active, AgentPresence::Active};
    std::array<float, 2> actions{};
    std::array<float, 2> const rewards{1.F, 0.F};
    std::array<StepEnd, 2> const ends{StepEnd::Running, StepEnd::Running};
    bool refused = false;
    for (int step = 0; step < 2 && !refused; ++step)
    {
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        if (step == 1) models.trainingMeanShift = -std::numeric_limits<float>::infinity();
        try
        {
            trainer.Observe(criticRows.data(), rewards.data(), ends.data());
        }
        catch (std::runtime_error const& error)
        {
            refused = std::string(error.what()).find("non-finite actor gradient") != std::string::npos;
        }
    }
    Check(refused && models.actorSteps == 0, "a non-finite actor gradient is refused before the actor steps");
    Check(trainer.CompletedUpdates() == 0 && trainer.LastUpdate().actorDerivativeL1 == 0.F,
        "an update refused for its gradient is not counted and leaves no statistics");
}

/** @brief r - 1 - log r at high precision by its series, for the small log-ratios of this test. */
long double SeriesApproximateKl(long double logRatio)
{
    long double sum = 0.0L;
    long double term = logRatio;
    for (int order = 2; order <= 21; ++order)
    {
        term *= logRatio / static_cast<long double>(order);
        sum += term;
    }
    return sum;
}

/**
 * @brief The reported approximate KL is the mean, over the rows that train the actor, of
 *        r - 1 - log r at the precision of the reference.
 * @details The policy moves by a thousandth of a mean between collection and update: the
 * log-ratios are around 1e-3, where the former float expression kept one digit at best.
 */
void ApproximateKlIsAccurateOnLearnableRows()
{
    constexpr int TeamSteps = 8;
    constexpr float Shift = 1e-3F;
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(11);
    TeamPpoSettings settings;
    // One minibatch, one epoch: every row is scored once, with the same shifted policy.
    settings.minibatch = 2 * TeamSteps;
    settings.epochs = 1;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, TeamSteps, settings);
    using Row = std::array<float, 1>;
    std::array<Row, 2> const critics{{{0.5F}, {0.5F}}};
    auto const criticRows = RowsOf(critics);
    // The second agent is destroyed: its rows train the critic only and must not enter the mean.
    std::array<AgentPresence, 2> const presence{AgentPresence::Active, AgentPresence::Destroyed};
    std::array<float, 2> const rewards{1.F, 1.F};
    std::array<StepEnd, 2> const ends{StepEnd::Running, StepEnd::Running};
    long double reference = 0.0L;
    long double former = 0.0L;
    for (int step = 0; step < TeamSteps; ++step)
    {
        std::array<Row, 2> const observations{{{0.25F * static_cast<float>(step + 1)}, {-1.F}}};
        auto const observationRows = RowsOf(observations);
        std::array<float, 2> actions{};
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        // The log-ratio of the learnable row, in the float arithmetic of the trainer.
        float const mean = 0.1F * observations[0][0];
        float const collected = ppokit::heads::GaussianAxisLogDensity(actions[0], mean, -1.F);
        float const updated = ppokit::heads::GaussianAxisLogDensity(actions[0], mean + Shift, -1.F);
        float const logRatio = updated - collected;
        reference += SeriesApproximateKl(static_cast<long double>(logRatio));
        former += static_cast<long double>(std::max(0.F, std::exp(logRatio) - 1.F - logRatio));
        if (step + 1 == TeamSteps) models.trainingMeanShift = Shift;
        trainer.Observe(criticRows.data(), rewards.data(), ends.data());
    }
    reference /= TeamSteps;
    former /= TeamSteps;
    auto const& statistics = trainer.LastUpdate();
    Check(statistics.learnableRows == TeamSteps && statistics.criticRows == 2 * TeamSteps,
        "approximate KL: the rollout holds as many learnable rows as team steps");
    Check(reference > 0.0L && std::isfinite(statistics.approximateKl) && statistics.approximateKl > 0.F,
        "approximate KL: finite and positive for a policy that moved");
    Check(std::abs(static_cast<long double>(statistics.approximateKl) - reference) <= 1e-6L * reference,
        "approximate KL: the mean over the learnable rows matches the reference to six digits");
    Check(std::abs(former - reference) > 1e-3L * reference,
        "approximate KL: the former float expression was off by more than a thousandth on the same rows");
}

/** @brief Settings that would give NaN gradients are refused at construction. */
void InvalidSettingsAreRefused()
{
    auto const refused = [](TeamPpoSettings const& settings) {
        RecordingModels models;
        ppokit::graph::StandardTeamRandom random(1);
        try
        {
            HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 2, settings);
        }
        catch (std::invalid_argument const&)
        {
            return true;
        }
        return false;
    };
    TeamPpoSettings settings;
    Check(!refused(settings), "default team settings are accepted");
    settings.entropyCoefficient = std::numeric_limits<float>::quiet_NaN();
    Check(refused(settings), "a NaN entropy coefficient is refused");
    settings.entropyCoefficient = -0.1F;
    Check(refused(settings), "a negative entropy coefficient is refused");
    settings = {};
    settings.clip = std::numeric_limits<float>::infinity();
    Check(refused(settings), "an infinite clipping range is refused");
    settings = {};
    settings.gamma = std::numeric_limits<float>::quiet_NaN();
    Check(refused(settings), "a NaN discount is refused");
}

void Mechanics()
{
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(1);
    TeamPpoSettings settings;
    settings.minibatch = 4;
    settings.epochs = 2;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 5, settings);
    using Row = std::array<float, 1>;

    bool refused = false;
    try
    {
        std::array<Row, 2> const critics{};
        std::array<float, 2> rewards{};
        std::array<StepEnd, 2> ends{};
        trainer.Observe(RowsOf(critics).data(), rewards.data(), ends.data());
    }
    catch (std::logic_error const&)
    {
        refused = true;
    }
    Check(refused, "Observe before ChooseActions is refused");

    bool updated = false;
    for (int step = 0; step < 5; ++step)
    {
        // Agent 1 is destroyed: its observation is negative so the models can spot its rows.
        std::array<Row, 2> const observations{{{1.F + static_cast<float>(step)}, {-1.F}}};
        auto const observationRows = RowsOf(observations);
        std::array<Row, 2> const criticValues{{{0.5F}, {0.5F}}};
        auto const critics = RowsOf(criticValues);
        std::array<AgentPresence, 2> presence{AgentPresence::Active, AgentPresence::Destroyed};
        std::array<float, 2> actions{};
        trainer.ChooseActions(observationRows.data(), critics.data(), presence.data(), actions.data());
        if (step == 0)
        {
            refused = false;
            try
            {
                trainer.ChooseActions(observationRows.data(), critics.data(), presence.data(), actions.data());
            }
            catch (std::logic_error const&)
            {
                refused = true;
            }
            Check(refused, "a second ChooseActions without feedback is refused");
        }
        std::array<float, 2> rewards{1.F, 1.F};
        std::array<StepEnd, 2> ends{StepEnd::Running, StepEnd::Running};
        updated = trainer.Observe(critics.data(), rewards.data(), ends.data());
    }
    Check(updated, "the fifth team step fills the rollout and updates");
    // 10 rows, minibatches of 4: 3 batches per epoch, the last one with 2 padding rows.
    Check(models.criticSteps == 3 * 2 && models.actorSteps <= 3 * 2, "one optimizer step per minibatch and network");
    Check(models.paddingRows == 2 * 2, "baselines pad the last minibatch (value and next value)");
    Check(models.maskedGradient == 0.F, "destroyed agents send no gradient to the actor");
    Check(trainer.LastUpdate().learnableRows == 5 && trainer.LastUpdate().criticRows == 10,
        "statistics count available and critic rows");
}

} // namespace

int main()
{
    try
    {
        Mechanics();
        TargetKlGuard();
        NonFiniteUpdateIsRefused();
        NonFiniteGradientIsRefused();
        ApproximateKlIsAccurateOnLearnableRows();
        InterruptedUpdateLeavesNoTrace();
        InvalidSettingsAreRefused();
        TeamGradientClipping();
        TeamBatchesAreRowsOneByOne();
        AbsentRowsTrainAsASmallerTeam();
        TeamLearnsToReach();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " hosted trainer check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit hosted trainer tests passed\n";
    return 0;
}
