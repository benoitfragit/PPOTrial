/**
 * @file PPOKit/tests/runtime_tests.cpp
 * @brief Rollout buffer, GAE over episodes, advantage normalization, explained variance
 *        and Owned-mode collection on a toy corridor task, with its reward ledger; several
 *        environments in one buffer keep their own advantage traces.
 */
#include "ppokit/runtime/collector.hpp"
#include "ppokit/runtime/rollout.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using ppokit::runtime::PolicyDecision;
using ppokit::runtime::RolloutBuffer;
using ppokit::runtime::RolloutCollector;
using ppokit::runtime::StepEnd;
using ppokit::runtime::StepOutcome;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Near(double left, double right, double tolerance = 1e-12) noexcept
{
    return std::abs(left - right) <= tolerance;
}

using Buffer = RolloutBuffer<double, 1, 1>;
using Row = Buffer::Row;

/**
 * @brief One-dimensional corridor: move from 0 towards the goal at 3.
 * Each step costs 0.1; reaching the goal gives +1 and terminates; the episode is
 * truncated after six steps.
 */
class CorridorTask final
{
public:
    static constexpr float Goal = 3.F;
    static constexpr std::size_t StepLimit = 6;

    std::array<float, 1> Reset()
    {
        position_ = 0.F;
        steps_ = 0;
        ++resets;
        return {position_};
    }

    StepOutcome<double> Step(std::array<float, 1> const& action, std::array<float, 1>& nextObservation)
    {
        position_ += action[0];
        ++steps_;
        nextObservation = {position_};
        if (position_ >= Goal)
        {
            return {1.0, StepEnd::Terminated};
        }
        if (steps_ == StepLimit)
        {
            return {-0.1, StepEnd::Truncated};
        }
        return {-0.1, StepEnd::Running};
    }

    std::size_t resets = 0;

private:
    float position_ = 0.F;
    std::size_t steps_ = 0;
};

/** @brief Deterministic policy with a fixed step and a critic proportional to the position. */
class FixedStepPolicy final
{
public:
    explicit FixedStepPolicy(float step) noexcept : step_(step) {}

    PolicyDecision<double, 1> Decide(std::array<float, 1> const& observation)
    {
        return {{step_}, -0.5, Value(observation)};
    }
    double Value(std::array<float, 1> const& observation) { return static_cast<double>(observation[0]) / 3.0; }

private:
    float step_;
};

void CollectsEpisodesAcrossRollouts()
{
    CorridorTask task;
    FixedStepPolicy policy(1.F);
    RolloutCollector<CorridorTask, FixedStepPolicy, Buffer> collector(task, policy);
    Buffer buffer(7);
    collector.Collect(buffer);
    Check(buffer.Full(), "collection fills the buffer");
    Check(collector.Statistics().episodes == 2 && collector.Statistics().terminated == 2,
        "two complete episodes of three steps");
    Check(Near(collector.Statistics().MeanReturn(), 0.8) && Near(collector.Statistics().MeanLength(), 3.0),
        "episode return -0.1 - 0.1 + 1 and length 3");
    Check(buffer[2].end == StepEnd::Terminated && buffer[2].nextValue == 0.0,
        "a terminated step is never bootstrapped");
    Check(buffer[6].end == StepEnd::Running && Near(buffer[6].nextValue, 1.0 / 3.0),
        "the last stored step bootstraps on the next observation");
    buffer.Clear();
    collector.Collect(buffer);
    Check(buffer[0].observation[0] == 1.F, "the interrupted episode continues in the next rollout");
    Check(task.resets == 5, "one reset per started episode, none at rollout boundaries");
}

/** @brief The corridor reports its goal bonus before clamping the scalar reward to one. */
class ChannelCorridorTask final
{
public:
    std::array<float, 1> Reset() { return corridor_.Reset(); }
    StepOutcome<double> Step(std::array<float, 1> const& action, std::array<float, 1>& nextObservation)
    {
        auto const outcome = corridor_.Step(action, nextObservation);
        channels_ = outcome.end == StepEnd::Terminated ? std::array<double, 2>{0.0, 2.0}
                                                       : std::array<double, 2>{-0.1, 0.0};
        return outcome;
    }
    double const* LastRewardChannels() const noexcept { return channels_.data(); }

private:
    CorridorTask corridor_;
    std::array<double, 2> channels_{};
};

void TracksRewardChannels()
{
    static_assert(ppokit::runtime::HasRewardChannels<ChannelCorridorTask>::value);
    static_assert(!ppokit::runtime::HasRewardChannels<CorridorTask>::value);
    ChannelCorridorTask task;
    FixedStepPolicy policy(1.F);
    RolloutCollector<ChannelCorridorTask, FixedStepPolicy, Buffer> collector(task, policy);
    ppokit::runtime::RewardLedger ledger({0.5, 2.0}, 1);
    collector.Track(&ledger);
    Buffer buffer(7);
    collector.Collect(buffer);
    auto const summary = ledger.Summarize();
    Check(summary.steps == 7 && summary.episodes == 2, "the ledger sees every step and episode end");
    Check(Near(summary.channels[0].weightedStepMean, -0.5 / 7.0)
        && Near(summary.channels[1].episodeMean, 2.0) && Near(summary.channels[1].stepMean, 2.0 / 7.0),
        "weighted channels are recorded, raw values recovered from the weights");
    Check(Near(summary.episodeReturnMean, collector.Statistics().MeanReturn())
            && Near(summary.episodeReturnMean, 0.8), "the recorded return uses the same scalar as the rollout");

    CorridorTask plain;
    RolloutCollector<CorridorTask, FixedStepPolicy, Buffer> totals(plain, policy);
    ppokit::runtime::RewardLedger single({1.0}, 1);
    totals.Track(&single);
    buffer.Clear();
    totals.Collect(buffer);
    Check(Near(single.Summarize().channels[0].episodeMean, 0.8), "without channels the total is one channel");
}

void TruncationBootstraps()
{
    CorridorTask task;
    FixedStepPolicy policy(0.25F);
    RolloutCollector<CorridorTask, FixedStepPolicy, Buffer> collector(task, policy);
    Buffer buffer(6);
    collector.Collect(buffer);
    Check(buffer[5].end == StepEnd::Truncated && Near(buffer[5].nextValue, 1.5 / 3.0),
        "a truncated step bootstraps on the critic");
    Check(collector.Statistics().truncated == 1, "truncation counted");
}

void AdvantagesFollowGae()
{
    Buffer buffer(4);
    // Episode A: two steps ending in a time limit; episode B: two steps, still running.
    Row row;
    row.reward = 1.0;
    row.value = 0.5;
    row.nextValue = 0.25;
    buffer.Append(row);
    row.end = StepEnd::Truncated;
    row.nextValue = 2.0;
    buffer.Append(row);
    row.end = StepEnd::Running;
    row.nextValue = 0.75;
    buffer.Append(row);
    row.reward = -1.0;
    buffer.Append(row);
    constexpr double Gamma = 0.9;
    constexpr double Lambda = 0.8;
    buffer.ComputeAdvantages(Gamma, Lambda);
    double const last = -1.0 + Gamma * 0.75 - 0.5;
    double const third = 1.0 + Gamma * 0.75 - 0.5 + Gamma * Lambda * last;
    double const truncated = 1.0 + Gamma * 2.0 - 0.5;
    double const first = 1.0 + Gamma * 0.25 - 0.5 + Gamma * Lambda * truncated;
    Check(Near(buffer[3].advantage, last), "final row starts the trace from zero");
    Check(Near(buffer[2].advantage, third), "trace inside an episode");
    Check(Near(buffer[1].advantage, truncated), "truncation keeps its bootstrap and cuts the trace");
    Check(Near(buffer[0].advantage, first), "trace inside the truncated episode");
    Check(Near(buffer[0].valueTarget, 0.5 + first), "value target = value + advantage");
}

void NormalizesLearnableRowsOnly()
{
    Buffer buffer(4);
    Row row;
    for (double const reward : {1.0, 2.0, 3.0, 100.0})
    {
        row.reward = reward;
        row.end = StepEnd::Terminated;
        row.learnable = reward < 50.0;
        buffer.Append(row);
    }
    buffer.ComputeAdvantages(0.99, 0.95);
    buffer.NormalizeAdvantages();
    double mean = 0;
    double meanSquare = 0;
    for (std::size_t index = 0; index < 3; ++index)
    {
        mean += buffer[index].advantage / 3.0;
        meanSquare += buffer[index].advantage * buffer[index].advantage / 3.0;
    }
    Check(Near(mean, 0.0, 1e-12) && Near(meanSquare, 1.0, 1e-6), "learnable advantages: zero mean, unit variance");
    Check(buffer[3].advantage == 100.0, "a row that is not learnable keeps its advantage");
}

void ExplainedVarianceRange()
{
    Buffer perfect(3);
    Row row;
    for (double const reward : {1.0, 2.0, 4.0})
    {
        row.reward = reward;
        row.value = reward;
        row.end = StepEnd::Terminated;
        perfect.Append(row);
    }
    perfect.ComputeAdvantages(0.99, 0.95);
    Check(Near(ppokit::runtime::ExplainedVariance(perfect), 1.0), "a critic equal to the targets explains everything");
    Buffer constant(3);
    for (double const reward : {1.0, 2.0, 4.0})
    {
        row.reward = reward;
        row.value = 0.0;
        constant.Append(row);
    }
    constant.ComputeAdvantages(0.99, 0.95);
    Check(Near(ppokit::runtime::ExplainedVariance(constant), 0.0), "a constant critic explains nothing");
}

void RejectsInvalidUse()
{
    bool rejected = false;
    try
    {
        Buffer invalid(0);
    }
    catch (std::invalid_argument const&)
    {
        rejected = true;
    }
    Check(rejected, "zero capacity rejected");
    Buffer buffer(1);
    Row row;
    row.reward = std::numeric_limits<double>::quiet_NaN();
    rejected = false;
    try
    {
        buffer.Append(row);
    }
    catch (std::invalid_argument const&)
    {
        rejected = true;
    }
    Check(rejected && buffer.Size() == 0, "non-finite reward rejected before it corrupts the rollout");
    row.reward = 0.0;
    buffer.Append(row);
    rejected = false;
    try
    {
        buffer.Append(row);
    }
    catch (std::logic_error const&)
    {
        rejected = true;
    }
    Check(rejected, "appending to a full buffer is an error");
}

/** @brief Step `step` of environment `stream` of the streams test: every field differs from row to row. */
ppokit::runtime::DynamicTransition StreamRow(std::size_t stream, std::size_t step)
{
    ppokit::runtime::DynamicTransition row;
    row.observation = {static_cast<float>(stream), static_cast<float>(step)};
    row.action = {static_cast<float>(stream) - 0.1F * static_cast<float>(step)};
    row.logProbability = -0.5 - 0.01 * static_cast<double>(step);
    row.reward = 0.3 * static_cast<double>(stream + 1) - 0.07 * static_cast<double>(step);
    row.value = 0.11 * static_cast<double>(step) + 0.5 * static_cast<double>(stream);
    row.nextValue = row.value + 0.13 * static_cast<double>(stream + 1);
    // Episodes end at different steps in each environment: a time limit, then a real end.
    if (step == 1 + stream)
    {
        row.end = StepEnd::Truncated;
    }
    else if (step == 4 + stream)
    {
        row.end = StepEnd::Terminated;
    }
    return row;
}

bool SameBits(double left, double right) noexcept
{
    return std::memcmp(&left, &right, sizeof(double)) == 0;
}

/**
 * @brief Environments stepped together share one buffer: each one's advantages are those of
 *        its own steps alone, bit for bit, whatever the others did (an episode end, a
 *        truncation, the rollout boundary).
 */
void StreamsKeepTheirOwnTraces()
{
    using ppokit::runtime::DynamicRolloutBuffer;
    constexpr std::size_t Streams = 3;
    constexpr std::size_t Steps = 8;
    constexpr double Gamma = 0.97;
    constexpr double Lambda = 0.9;
    DynamicRolloutBuffer together(Streams * Steps, 2, 1, Streams);
    std::vector<DynamicRolloutBuffer> alone;
    for (std::size_t stream = 0; stream < Streams; ++stream)
    {
        alone.emplace_back(Steps, 2, 1);
    }
    for (std::size_t step = 0; step < Steps; ++step)
    {
        for (std::size_t stream = 0; stream < Streams; ++stream)
        {
            together.Append(StreamRow(stream, step), stream);
            alone[stream].Append(StreamRow(stream, step));
        }
    }
    Check(together.Full() && together.Streams() == Streams, "a buffer of several streams fills with all of them");
    std::size_t const learnable = together.ComputeAdvantages(Gamma, Lambda);
    bool same = true;
    for (std::size_t stream = 0; stream < Streams; ++stream)
    {
        alone[stream].ComputeAdvantages(Gamma, Lambda);
        for (std::size_t step = 0; step < Steps; ++step)
        {
            auto const& shared = together[step * Streams + stream];
            auto const& own = alone[stream][step];
            same = same && SameBits(shared.advantage, own.advantage) && SameBits(shared.valueTarget, own.valueTarget)
                && shared.observation == own.observation;
        }
    }
    Check(same && learnable == Streams * Steps,
        "each stream's advantages are those of its own steps alone, bit for bit (no trace across streams)");
    // The last step of a stream starts its trace from zero: a one-step estimate on its own next value.
    auto const& last = together[(Steps - 1) * Streams + 1];
    Check(SameBits(last.advantage, last.reward + Gamma * last.nextValue - last.value),
        "the last step of each stream bootstraps on its own next value");

    // A single stream is the buffer it always was.
    DynamicRolloutBuffer single(Steps, 2, 1, 1);
    for (std::size_t step = 0; step < Steps; ++step)
    {
        single.Append(StreamRow(0, step));
    }
    single.ComputeAdvantages(Gamma, Lambda);
    bool unchanged = true;
    for (std::size_t step = 0; step < Steps; ++step)
    {
        unchanged = unchanged && SameBits(single[step].advantage, alone[0][step].advantage);
    }
    Check(unchanged && single.Streams() == 1, "one stream is the single-environment buffer");
}

/**
 * @brief The advantages of several streams against the definition, computed stream by stream:
 *        A_t is the sum of the discounted residuals of its own stream up to the end of its
 *        episode (a real end does not bootstrap, a time limit does) or of the rollout.
 */
void StreamsMatchTheDefinition()
{
    using ppokit::runtime::DynamicRolloutBuffer;
    constexpr std::size_t Streams = 3;
    static constexpr std::size_t Steps = 11;
    constexpr double Gamma = 0.95;
    constexpr double Lambda = 0.8;
    // Episodes of different lengths in each stream; stream 1 never ends (the rollout cuts
    // it), stream 2 ends at its first step and at the last one of the rollout.
    auto const endOf = [](std::size_t stream, std::size_t step) {
        if (stream == 0) return step == 2 ? StepEnd::Terminated : (step == 7 ? StepEnd::Truncated : StepEnd::Running);
        if (stream == 1) return StepEnd::Running;
        if (step == 0) return StepEnd::Truncated;
        return step == 5 || step == Steps - 1 ? StepEnd::Terminated : StepEnd::Running;
    };
    DynamicRolloutBuffer buffer(Streams * Steps, 2, 1, Streams);
    for (std::size_t step = 0; step < Steps; ++step)
    {
        for (std::size_t stream = 0; stream < Streams; ++stream)
        {
            auto row = StreamRow(stream, step);
            row.end = endOf(stream, step);
            buffer.Append(row, stream);
        }
    }
    buffer.ComputeAdvantages(Gamma, Lambda);
    bool same = true;
    for (std::size_t stream = 0; stream < Streams; ++stream)
    {
        for (std::size_t first = 0; first < Steps; ++first)
        {
            double expected = 0.0;
            double weight = 1.0;
            for (std::size_t step = first; step < Steps; ++step)
            {
                auto const& row = buffer[step * Streams + stream];
                double const bootstrap = row.end == StepEnd::Terminated ? 0.0 : Gamma * row.nextValue;
                expected += weight * (row.reward + bootstrap - row.value);
                if (row.end != StepEnd::Running) break;
                weight *= Gamma * Lambda;
            }
            auto const& row = buffer[first * Streams + stream];
            same = same && Near(row.advantage, expected) && Near(row.valueTarget, row.value + expected);
        }
    }
    Check(same, "the advantages of every stream are the discounted residuals of its own episodes");
}

/** @brief Streams append in turn, and share the rows equally. */
void StreamsAppendInTurn()
{
    using ppokit::runtime::DynamicRolloutBuffer;
    DynamicRolloutBuffer buffer(4, 2, 1, 2);
    buffer.Append(StreamRow(0, 0), 0);
    bool rejected = false;
    try
    {
        buffer.Append(StreamRow(0, 1), 0);
    }
    catch (std::logic_error const&)
    {
        rejected = true;
    }
    Check(rejected && buffer.Size() == 1, "a stream that appends out of turn is refused and nothing is stored");
    rejected = false;
    try
    {
        buffer.ComputeAdvantages(0.99, 0.95);
    }
    catch (std::logic_error const&)
    {
        rejected = true;
    }
    Check(rejected, "advantages need a complete step of every stream");
    buffer.Append(StreamRow(1, 0), 1);
    buffer.Append(StreamRow(0, 1), 0);
    buffer.Append(StreamRow(1, 1), 1);
    Check(buffer.Full(), "the streams fill the buffer in turn");
    buffer.Clear();
    rejected = false;
    try
    {
        buffer.Append(StreamRow(1, 0), 1);
    }
    catch (std::logic_error const&)
    {
        rejected = true;
    }
    Check(rejected, "a cleared buffer starts again with stream 0");
    for (std::size_t const streams : {std::size_t{0}, std::size_t{3}})
    {
        rejected = false;
        try
        {
            DynamicRolloutBuffer uneven(4, 2, 1, streams);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        Check(rejected, "the streams share the rows equally (and there is at least one)");
    }
}

} // namespace

int main()
{
    CollectsEpisodesAcrossRollouts();
    TruncationBootstraps();
    TracksRewardChannels();
    AdvantagesFollowGae();
    NormalizesLearnableRowsOnly();
    ExplainedVarianceRange();
    RejectsInvalidUse();
    StreamsKeepTheirOwnTraces();
    StreamsMatchTheDefinition();
    StreamsAppendInTurn();
    if (failures != 0)
    {
        std::cerr << failures << " runtime check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit runtime tests passed\n";
    return EXIT_SUCCESS;
}
