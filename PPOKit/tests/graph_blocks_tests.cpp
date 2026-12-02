/**
 * @file PPOKit/tests/graph_blocks_tests.cpp
 * @brief Graph blocks: exact gradients against finite differences, masks and empty sets.
 *
 * Each check uses the scalar loss L = sum_k c_k y_k with fixed random c_k, so that
 * dL/dy = c. Inputs and parameters are perturbed one at a time.
 *
 * Batches: a pass of several rows gives the outputs, the input gradients and the
 * accumulated parameter gradients of the same rows passed one by one, bit for bit.
 *
 * Convolution: outputs and gradients computed by hand on small lines and grids, for every
 * padding.
 *
 * Memory (GRU): next states computed by hand, gradients through time against finite
 * differences on a whole sequence (inputs and parameters), a sequence that starts again
 * from a given state in its middle, and several sequences in a pass equal to the sequences
 * one by one, bit for bit.
 */
#include "ppokit/graph/blocks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ppokit::graph;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

std::vector<float> RandomVector(std::size_t size, std::mt19937& rng, float scale = 1.F)
{
    std::uniform_real_distribution<float> uniform(-scale, scale);
    std::vector<float> values(size);
    for (float& value : values)
    {
        value = uniform(rng);
    }
    return values;
}

float Weighted(std::vector<float> const& output, std::vector<float> const& weights)
{
    double sum = 0;
    for (std::size_t index = 0; index < output.size(); ++index)
    {
        sum += static_cast<double>(output[index]) * weights[index];
    }
    return static_cast<float>(sum);
}

/** @brief Compares an analytic derivative with a centred finite difference of `loss` in `value`. */
bool MatchesFiniteDifference(float& value, float analytic, std::function<float()> const& loss)
{
    constexpr float Step = 1e-3F;
    float const original = value;
    value = original + Step;
    float const plus = loss();
    value = original - Step;
    float const minus = loss();
    value = original;
    float const numerical = (plus - minus) / (2 * Step);
    return std::abs(numerical - analytic) <= 2e-3F + 2e-2F * std::abs(numerical);
}

void DenseGradients()
{
    std::mt19937 rng(1);
    for (Activation const activation : {Activation::Tanh, Activation::Relu, Activation::Identity})
    {
        Dense dense(4, 3, activation);
        dense.Initialize(rng);
        auto input = RandomVector(4, rng);
        auto const weights = RandomVector(3, rng);
        auto const loss = [&]() { return Weighted(dense.Forward(input.data()), weights); };
        loss();
        dense.Weights().ZeroGradient();
        dense.Biases().ZeroGradient();
        auto const inputGradient = dense.Backward(weights.data());
        bool ok = true;
        for (std::size_t index = 0; index < input.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(input[index], inputGradient[index], loss);
        }
        auto const weightGradient = dense.Weights().gradient;
        for (std::size_t index = 0; index < weightGradient.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(dense.Weights().value[index], weightGradient[index], loss);
        }
        auto const biasGradient = dense.Biases().gradient;
        for (std::size_t index = 0; index < biasGradient.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(dense.Biases().value[index], biasGradient[index], loss);
        }
        Check(ok, "dense: input, weight and bias gradients");
    }
}

void EntityEncoderGradients()
{
    std::mt19937 rng(2);
    EntityEncoder encoder(3, 4, 5, Activation::Tanh);
    encoder.Initialize(rng);
    auto set = RandomVector(3 * 4, rng);
    std::vector<std::uint8_t> const mask{1, 0, 1};
    auto const weights = RandomVector(3 * 5, rng);
    auto const loss = [&]() { return Weighted(encoder.Forward(set.data(), mask.data()), weights); };
    auto const output = encoder.Forward(set.data(), mask.data());
    Check(output[5] == 0.F && output[9] == 0.F, "an absent entity encodes to zeros");
    encoder.Layer().Weights().ZeroGradient();
    auto const inputGradient = encoder.Backward(weights.data());
    bool ok = true;
    for (std::size_t index = 0; index < set.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(set[index], inputGradient[index], loss);
    }
    Check(ok, "entity encoder: input gradients");
    Check(inputGradient[4] == 0.F && inputGradient[7] == 0.F, "an absent entity receives no gradient");
    auto const weightGradient = encoder.Layer().Weights().gradient;
    ok = true;
    for (std::size_t index = 0; index < weightGradient.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(encoder.Layer().Weights().value[index], weightGradient[index], loss);
    }
    Check(ok, "entity encoder: shared weights accumulate the gradient of every present entity");
}

void AttentionGradients()
{
    std::mt19937 rng(3);
    MaskedAttention attention(4, 3);
    auto query = RandomVector(3, rng, 2.F);
    auto set = RandomVector(4 * 3, rng, 2.F);
    std::vector<std::uint8_t> const mask{1, 1, 0, 1};
    auto const weights = RandomVector(3, rng);
    auto const loss = [&]() { return Weighted(attention.Forward(query.data(), set.data(), mask.data()), weights); };
    loss();
    double probabilitySum = 0;
    for (float const probability : attention.Weights())
    {
        probabilitySum += probability;
    }
    Check(std::abs(probabilitySum - 1.0) < 1e-6 && attention.Weights()[2] == 0.F,
        "attention weights sum to one over present entities only");
    attention.Backward(weights.data());
    auto const queryGradient = attention.QueryGradient();
    auto const setGradient = attention.SetGradient();
    bool ok = true;
    for (std::size_t index = 0; index < query.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(query[index], queryGradient[index], loss);
    }
    for (std::size_t index = 0; index < set.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(set[index], setGradient[index], loss);
    }
    Check(ok, "attention: query and entity gradients");
    std::vector<std::uint8_t> const empty(4, 0);
    auto const nothing = attention.Forward(query.data(), set.data(), empty.data());
    Check(nothing[0] == 0.F && nothing[1] == 0.F && nothing[2] == 0.F, "an empty set attends to zeros");
}

void AttentionWithKeysGradients()
{
    std::mt19937 rng(5);
    MaskedAttention attention(4, 3);
    auto query = RandomVector(3, rng, 2.F);
    auto keys = RandomVector(4 * 3, rng, 2.F);
    auto set = RandomVector(4 * 3, rng, 2.F);
    std::vector<std::uint8_t> const mask{1, 0, 1, 1};
    auto const weights = RandomVector(3, rng);
    auto const loss = [&]() {
        return Weighted(attention.Forward(query.data(), keys.data(), set.data(), mask.data()), weights);
    };
    loss();
    attention.Backward(weights.data());
    auto const queryGradient = attention.QueryGradient();
    auto const keyGradient = attention.KeyGradient();
    auto const setGradient = attention.SetGradient();
    bool ok = true;
    for (std::size_t index = 0; index < query.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(query[index], queryGradient[index], loss);
    }
    for (std::size_t index = 0; index < keys.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(keys[index], keyGradient[index], loss);
        ok = ok && MatchesFiniteDifference(set[index], setGradient[index], loss);
    }
    Check(ok, "attention with separate keys: query, key and value gradients");
}

void PoolGradients()
{
    std::mt19937 rng(4);
    for (PoolMode const mode : {PoolMode::Mean, PoolMode::Max})
    {
        MaskedPool pool(4, 3, mode);
        auto set = RandomVector(4 * 3, rng);
        std::vector<std::uint8_t> const mask{0, 1, 1, 1};
        set[0] = 100.F;  // an absent entity must not win the maximum
        auto const weights = RandomVector(3, rng);
        auto const loss = [&]() { return Weighted(pool.Forward(set.data(), mask.data()), weights); };
        auto const output = pool.Forward(set.data(), mask.data());
        Check(output[0] < 100.F, "pooling ignores absent entities");
        auto const inputGradient = pool.Backward(weights.data());
        bool ok = true;
        for (std::size_t index = 3; index < set.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(set[index], inputGradient[index], loss);
        }
        Check(ok, mode == PoolMode::Mean ? "mean pooling gradients" : "max pooling gradients");
        std::vector<std::uint8_t> const empty(4, 0);
        Check(pool.Forward(set.data(), empty.data())[1] == 0.F, "pooling an empty set gives zeros");
    }

    // Two entities saturate at the same maximum: each receives half of the gradient.
    MaskedPool pool(3, 1, PoolMode::Max);
    std::vector<float> const tied{1.F, 0.2F, 1.F};
    std::vector<std::uint8_t> const all{1, 1, 1};
    pool.Forward(tied.data(), all.data());
    float const gradient = 2.F;
    auto const shared = pool.Backward(&gradient);
    Check(shared[0] == 1.F && shared[1] == 0.F && shared[2] == 1.F, "max pooling shares the gradient between ties");
}

/**
 * @brief Masking by fill value: encoders that encode absent entities, a maximum
 *        that counts them as the fill, an attention that adds the fill to their scores.
 */
void MaskFillBlocks()
{
    std::mt19937 rng(6);
    std::vector<std::uint8_t> const someAbsent{1, 0, 1, 0};
    std::vector<std::uint8_t> const empty(4, 0);

    EntityEncoder encoder(4, 3, 2, Activation::Relu, true);
    encoder.Initialize(rng);
    auto features = RandomVector(4 * 3, rng);
    std::vector<float> row(2);
    std::vector<float> preActivation(2);
    encoder.Layer().ForwardRow(features.data() + 3, preActivation.data(), row.data());
    auto const encoded = encoder.Forward(features.data(), someAbsent.data());
    Check(encoded[2] == row[0] && encoded[3] == row[1], "encode_absent: an absent entity is encoded too");
    auto const encoderWeights = RandomVector(4 * 2, rng);
    auto const encoderLoss = [&]() { return Weighted(encoder.Forward(features.data(), someAbsent.data()), encoderWeights); };
    encoderLoss();
    auto const featureGradient = encoder.Backward(encoderWeights.data());
    bool ok = true;
    for (std::size_t index = 0; index < features.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(features[index], featureGradient[index], encoderLoss);
    }
    Check(ok, "encode_absent: every entity receives its gradient");

    MaskedPool filled(4, 3, PoolMode::Max, -1e9F);
    MaskedPool plain(4, 3, PoolMode::Max);
    auto set = RandomVector(4 * 3, rng);
    Check(filled.Forward(set.data(), someAbsent.data()) == plain.Forward(set.data(), someAbsent.data()),
        "a filled maximum over present entities is their maximum");
    Check(filled.Forward(set.data(), empty.data())[0] == -1e9F, "a filled maximum of an empty set is the fill");
    auto const poolWeights = RandomVector(3, rng);
    auto const poolLoss = [&]() { return Weighted(filled.Forward(set.data(), someAbsent.data()), poolWeights); };
    poolLoss();
    auto const poolGradient = filled.Backward(poolWeights.data());
    ok = true;
    for (std::size_t index = 0; index < set.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(set[index], poolGradient[index], poolLoss);
    }
    Check(ok, "filled maximum: gradients");
    bool refused = false;
    try
    {
        MaskedPool mean(4, 3, PoolMode::Mean, -1e9F);
    }
    catch (std::invalid_argument const&)
    {
        refused = true;
    }
    Check(refused, "a fill value applies to a maximum only");

    auto query = RandomVector(3, rng, 2.F);
    auto keys = RandomVector(4 * 3, rng, 2.F);
    MaskedAttention torchLike(4, 3, -1e9F);
    MaskedAttention masked(4, 3);
    auto const withFill = torchLike.Forward(query.data(), keys.data(), set.data(), someAbsent.data());
    auto const withMask = masked.Forward(query.data(), keys.data(), set.data(), someAbsent.data());
    ok = true;
    for (std::size_t d = 0; d < 3; ++d)
    {
        ok = ok && std::abs(withFill[d] - withMask[d]) <= 1e-6F;
    }
    Check(ok && torchLike.Weights()[1] == 0.F, "beside a present entity, a filled absent one weighs nothing");

    // With no present entity: the softmax of q.k/sqrt(d) + fill over every entity.
    auto const none = torchLike.Forward(query.data(), keys.data(), set.data(), empty.data());
    std::vector<float> expected(3, 0.F);
    std::vector<float> scores(4);
    float largest = -1e30F;
    for (std::size_t entity = 0; entity < 4; ++entity)
    {
        float dot = 0.F;
        for (std::size_t d = 0; d < 3; ++d)
        {
            dot += query[d] * keys[entity * 3 + d];
        }
        scores[entity] = dot / std::sqrt(3.F) + -1e9F;
        largest = std::max(largest, scores[entity]);
    }
    float total = 0.F;
    for (float& score : scores)
    {
        score = std::exp(score - largest);
        total += score;
    }
    for (std::size_t entity = 0; entity < 4; ++entity)
    {
        for (std::size_t d = 0; d < 3; ++d)
        {
            expected[d] += scores[entity] / total * set[entity * 3 + d];
        }
    }
    Check(none == expected, "a filled attention over an empty set computes the softmax of the filled scores in float");

    // Gradients through the filled softmax, with a fill small enough to keep absent weights.
    MaskedAttention soft(4, 3, -1.5F);
    auto const softWeights = RandomVector(3, rng);
    auto const softLoss = [&]() {
        return Weighted(soft.Forward(query.data(), keys.data(), set.data(), someAbsent.data()), softWeights);
    };
    softLoss();
    soft.Backward(softWeights.data());
    auto const queryGradient = soft.QueryGradient();
    auto const keyGradient = soft.KeyGradient();
    auto const setGradient = soft.SetGradient();
    ok = soft.Weights()[1] > 0.F;
    for (std::size_t index = 0; index < query.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(query[index], queryGradient[index], softLoss);
    }
    for (std::size_t index = 0; index < keys.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(keys[index], keyGradient[index], softLoss);
        ok = ok && MatchesFiniteDifference(set[index], setGradient[index], softLoss);
    }
    Check(ok, "filled attention: gradients of every entity, absent ones included");
}

/** @brief Whether `count` values are the same, bit for bit. */
bool SameBits(float const* left, float const* right, std::size_t count)
{
    return std::memcmp(left, right, count * sizeof(float)) == 0;
}

bool SameBits(std::vector<float> const& left, std::vector<float> const& right)
{
    return left.size() == right.size() && SameBits(left.data(), right.data(), left.size());
}

/** @brief Presence masks of `rows` sets: the second set is empty, the others random with one entity at least. */
std::vector<std::uint8_t> RandomMasks(std::size_t rows, std::size_t capacity, std::mt19937& rng)
{
    std::vector<std::uint8_t> mask(rows * capacity, 0);
    for (std::size_t row = 0; row < rows; ++row)
    {
        if (row == 1)
        {
            continue;
        }
        for (std::size_t entity = 0; entity < capacity; ++entity)
        {
            mask[row * capacity + entity] = rng() % 3 != 0 ? 1 : 0;
        }
        mask[row * capacity + rng() % capacity] = 1;
    }
    return mask;
}

/**
 * @brief A dense pass of several rows is its rows one by one, below and above the number of
 *        rows from which the layer reads transposed weights.
 */
void DenseBatches()
{
    constexpr std::size_t Inputs = 5;
    constexpr std::size_t Outputs = 7;
    std::mt19937 rng(41);
    bool same = true;
    for (Activation const activation : {Activation::Tanh, Activation::Relu})
    {
        for (std::size_t const rows : {std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{9}})
        {
            Dense batched(Inputs, Outputs, activation);
            Dense single(Inputs, Outputs, activation);
            std::mt19937 batchedSeed(7);
            std::mt19937 singleSeed(7);
            batched.Initialize(batchedSeed);
            single.Initialize(singleSeed);
            batched.Reserve(rows);
            auto const input = RandomVector(rows * Inputs, rng);
            auto const gradient = RandomVector(rows * Outputs, rng);
            std::vector<float> const output = batched.Forward(input.data(), rows);
            std::vector<float> const inputGradient = batched.Backward(gradient.data());
            for (std::size_t row = 0; row < rows; ++row)
            {
                same = same && SameBits(single.Forward(input.data() + row * Inputs).data(), &output[row * Outputs],
                    Outputs);
                same = same && SameBits(single.Backward(gradient.data() + row * Outputs).data(),
                    &inputGradient[row * Inputs], Inputs);
            }
            same = same && SameBits(batched.Weights().gradient, single.Weights().gradient)
                && SameBits(batched.Biases().gradient, single.Biases().gradient);
        }
    }
    Check(same, "dense: a batch gives the outputs and gradients of its rows one by one, bit for bit");

    Dense reserved(Inputs, Outputs, Activation::Tanh);
    reserved.Reserve(2);
    auto const input = RandomVector(3 * Inputs, rng);
    bool refused = false;
    try
    {
        reserved.Forward(input.data(), 3);
    }
    catch (std::length_error const&)
    {
        refused = true;
    }
    Check(refused, "dense: a pass of more rows than reserved is refused");
}

/** @brief An entity encoder on several sets is its sets one by one, with masks and with absent entities encoded. */
void EntityEncoderBatches()
{
    constexpr std::size_t Rows = 3;
    constexpr std::size_t Capacity = 5;
    constexpr std::size_t Features = 3;
    constexpr std::size_t Width = 4;
    std::mt19937 rng(43);
    bool same = true;
    for (bool const encodeAbsent : {false, true})
    {
        EntityEncoder batched(Capacity, Features, Width, Activation::Tanh, encodeAbsent);
        EntityEncoder single(Capacity, Features, Width, Activation::Tanh, encodeAbsent);
        std::mt19937 batchedSeed(9);
        std::mt19937 singleSeed(9);
        batched.Initialize(batchedSeed);
        single.Initialize(singleSeed);
        batched.Reserve(Rows);
        auto const sets = RandomVector(Rows * Capacity * Features, rng);
        auto const mask = RandomMasks(Rows, Capacity, rng);
        auto const gradient = RandomVector(Rows * Capacity * Width, rng);
        std::vector<float> const output = batched.Forward(sets.data(), mask.data(), Rows);
        std::vector<float> const inputGradient = batched.Backward(gradient.data());
        for (std::size_t row = 0; row < Rows; ++row)
        {
            float const* const set = sets.data() + row * Capacity * Features;
            same = same && SameBits(single.Forward(set, mask.data() + row * Capacity).data(),
                &output[row * Capacity * Width], Capacity * Width);
            same = same && SameBits(single.Backward(gradient.data() + row * Capacity * Width).data(),
                &inputGradient[row * Capacity * Features], Capacity * Features);
        }
        same = same && SameBits(batched.Layer().Weights().gradient, single.Layer().Weights().gradient)
            && SameBits(batched.Layer().Biases().gradient, single.Layer().Biases().gradient);
    }
    Check(same, "entity encoder: a batch of sets gives the outputs and gradients of its sets one by one");
}

/** @brief An attention on several rows is its rows one by one: masked or filled, with or without separate keys. */
void AttentionBatches()
{
    constexpr std::size_t Rows = 4;
    constexpr std::size_t Capacity = 4;
    constexpr std::size_t Width = 3;
    constexpr std::size_t SetSize = Capacity * Width;
    std::mt19937 rng(47);
    bool same = true;
    for (bool const filled : {false, true})
    {
        for (bool const separateKeys : {false, true})
        {
            std::optional<float> const fill = filled ? std::optional<float>(-1e9F) : std::nullopt;
            MaskedAttention batched(Capacity, Width, fill);
            MaskedAttention single(Capacity, Width, fill);
            batched.Reserve(Rows);
            auto const query = RandomVector(Rows * Width, rng);
            auto const set = RandomVector(Rows * SetSize, rng);
            auto const otherKeys = RandomVector(Rows * SetSize, rng);
            std::vector<float> const& keys = separateKeys ? otherKeys : set;
            auto const mask = RandomMasks(Rows, Capacity, rng);
            auto const gradient = RandomVector(Rows * Width, rng);
            std::vector<float> const output = batched.Forward(query.data(), keys.data(), set.data(), mask.data(), Rows);
            batched.Backward(gradient.data());
            for (std::size_t row = 0; row < Rows; ++row)
            {
                same = same && SameBits(single.Forward(query.data() + row * Width, keys.data() + row * SetSize,
                        set.data() + row * SetSize, mask.data() + row * Capacity).data(), &output[row * Width], Width);
                same = same && SameBits(single.Weights().data(), &batched.Weights()[row * Capacity], Capacity);
                single.Backward(gradient.data() + row * Width);
                same = same && SameBits(single.QueryGradient().data(), &batched.QueryGradient()[row * Width], Width);
                same = same && SameBits(single.SetGradient().data(), &batched.SetGradient()[row * SetSize], SetSize);
                same = same && SameBits(single.KeyGradient().data(), &batched.KeyGradient()[row * SetSize], SetSize);
            }
        }
    }
    Check(same, "attention: a batch gives the outputs, weights and gradients of its rows one by one");
}

/** @brief A pooling of several sets is its sets one by one: mean, maximum and filled maximum. */
void PoolBatches()
{
    constexpr std::size_t Rows = 4;
    constexpr std::size_t Capacity = 4;
    constexpr std::size_t Width = 3;
    constexpr std::size_t SetSize = Capacity * Width;
    std::mt19937 rng(53);
    bool same = true;
    struct Variant final
    {
        PoolMode mode;
        std::optional<float> fill;
    };
    for (Variant const& variant : {Variant{PoolMode::Mean, std::nullopt}, Variant{PoolMode::Max, std::nullopt},
             Variant{PoolMode::Max, -1e9F}})
    {
        MaskedPool batched(Capacity, Width, variant.mode, variant.fill);
        MaskedPool single(Capacity, Width, variant.mode, variant.fill);
        batched.Reserve(Rows);
        auto sets = RandomVector(Rows * SetSize, rng);
        // A tie in the last set: two entities share the maximum of the first feature.
        sets[3 * SetSize] = 2.F;
        sets[3 * SetSize + Width] = 2.F;
        auto mask = RandomMasks(Rows, Capacity, rng);
        mask[3 * Capacity] = 1;
        mask[3 * Capacity + 1] = 1;
        auto const gradient = RandomVector(Rows * Width, rng);
        std::vector<float> const output = batched.Forward(sets.data(), mask.data(), Rows);
        std::vector<float> const inputGradient = batched.Backward(gradient.data());
        for (std::size_t row = 0; row < Rows; ++row)
        {
            same = same && SameBits(single.Forward(sets.data() + row * SetSize, mask.data() + row * Capacity).data(),
                &output[row * Width], Width);
            same = same && SameBits(single.Backward(gradient.data() + row * Width).data(),
                &inputGradient[row * SetSize], SetSize);
        }
    }
    Check(same, "pooling: a batch of sets gives the outputs and gradients of its sets one by one");
}

/** @brief Whether a convolution is refused with a message containing `expected`. */
template<typename Build>
bool Refuses(Build const& build, char const* expected)
{
    try
    {
        build();
    }
    catch (std::invalid_argument const& error)
    {
        return std::string(error.what()).find(expected) != std::string::npos;
    }
    return false;
}

/** @brief One filter [1, 0, -1] with bias 0.5 over the line 1 2 3 4, without activation. */
Conv1d EdgeFilter(std::size_t stride, ConvPadding padding)
{
    Conv1d conv(1, 4, 1, 3, stride, padding, Activation::Identity);
    conv.Weights().value = {1.F, 0.F, -1.F};
    conv.Biases().value = {0.5F};
    return conv;
}

/** @brief The first `expected.size()` values of `values` are `expected`, exactly. */
bool StartsWith(std::vector<float> const& values, std::vector<float> const& expected)
{
    return values.size() >= expected.size() && std::equal(expected.begin(), expected.end(), values.begin());
}

/** @brief Outputs and gradients of small convolutions, computed by hand: paddings, stride, channels, filters. */
void Conv1dByHand()
{
    std::vector<float> const line{1.F, 2.F, 3.F, 4.F};
    std::vector<float> const ones{1.F, 1.F, 1.F, 1.F};

    Conv1d inside = EdgeFilter(1, ConvPadding::None);
    Check(inside.Outputs() == 2 && StartsWith(inside.Forward(line.data()), {-1.5F, -1.5F}),
        "conv1d: without padding the kernel stays inside the line");

    // The line between zeros is 0 1 2 3 4 0.
    Conv1d zero = EdgeFilter(1, ConvPadding::Zero);
    Check(zero.Outputs() == 4 && StartsWith(zero.Forward(line.data()), {-1.5F, -1.5F, -1.5F, 3.5F}),
        "conv1d: zero padding keeps the length and reads zeros beyond the ends");
    Check(StartsWith(zero.Backward(ones.data()), {1.F, 0.F, 0.F, -1.F}),
        "conv1d: zero padding gives no gradient to the zeros");
    Check(StartsWith(zero.Weights().gradient, {6.F, 10.F, 9.F}) && zero.Biases().gradient[0] == 4.F,
        "conv1d: weight and bias gradients of a zero-padded line");

    // The line on a ring is 4 1 2 3 4 1.
    Conv1d ring = EdgeFilter(1, ConvPadding::Circular);
    Check(ring.Outputs() == 4 && StartsWith(ring.Forward(line.data()), {2.5F, -1.5F, -1.5F, 2.5F}),
        "conv1d: circular padding reads the other end of the line");
    Check(StartsWith(ring.Backward(ones.data()), {0.F, 0.F, 0.F, 0.F}),
        "conv1d: on a ring every value is read once by each weight");
    Check(StartsWith(ring.Weights().gradient, {10.F, 10.F, 10.F}),
        "conv1d: weight gradients of a ring sum the whole line");

    Conv1d strided = EdgeFilter(2, ConvPadding::Zero);
    Check(strided.Outputs() == 2 && StartsWith(strided.Forward(line.data()), {-1.5F, -1.5F}),
        "conv1d: a stride of 2 keeps one position out of two");
    Check(StartsWith(strided.Backward(ones.data()), {0.F, 0.F, 0.F, -1.F}),
        "conv1d: a stride of 2 gives each value the weights that read it");

    // An even kernel pads after the line only: 1 2 3 4 0, or 1 2 3 4 1 on a ring.
    Conv1d even(1, 4, 1, 2, 1, ConvPadding::Zero, Activation::Identity);
    even.Weights().value = {1.F, 1.F};
    Check(StartsWith(even.Forward(line.data()), {3.F, 5.F, 7.F, 4.F}), "conv1d: an even kernel pads after the line");
    Conv1d evenRing(1, 4, 1, 2, 1, ConvPadding::Circular, Activation::Identity);
    evenRing.Weights().value = {1.F, 1.F};
    Check(StartsWith(evenRing.Forward(line.data()), {3.F, 5.F, 7.F, 5.F}),
        "conv1d: an even kernel on a ring reads the first value after the last");

    // Two channels 1 2 3 and 10 20 30; the first filter sums the first channel, the second differentiates the second.
    Conv1d channels(2, 3, 2, 2, 1, ConvPadding::None, Activation::Identity);
    channels.Weights().value = {1.F, 1.F, 0.F, 0.F, 0.F, 0.F, 1.F, -1.F};
    channels.Biases().value = {0.F, 1.F};
    std::vector<float> const twoLines{1.F, 2.F, 3.F, 10.F, 20.F, 30.F};
    Check(channels.Inputs() == 6 && channels.Outputs() == 4
            && StartsWith(channels.Forward(twoLines.data()), {3.F, 5.F, -9.F, -9.F}),
        "conv1d: channels are read one after the other, filters written one after the other");

    Check(ConvOutputLength(61, 5, 1, ConvPadding::Circular) == 61 && ConvOutputLength(61, 5, 1, ConvPadding::None) == 57
            && ConvOutputLength(61, 3, 2, ConvPadding::Zero) == 31 && ConvPaddingBefore(4, ConvPadding::Zero) == 1
            && ConvPaddingAfter(4, ConvPadding::Zero) == 2,
        "conv1d: output lengths and padding sides");
    Check(Refuses([]() { Conv1d conv(1, 4, 1, 5, 1, ConvPadding::Zero, Activation::Tanh); },
              "a kernel of 5 is longer than the 4 position(s) of each channel"),
        "conv1d: a kernel longer than the line is refused");
    Check(Refuses([]() { Conv1d conv(1, 4, 0, 3, 1, ConvPadding::Zero, Activation::Tanh); }, "sizes must be positive")
            && Refuses([]() { Conv1d conv(1, 4, 2, 3, 0, ConvPadding::Zero, Activation::Tanh); },
                "sizes must be positive"),
        "conv1d: no filter or no stride is refused");
    Check(Refuses([]() {
              Conv1d conv(std::numeric_limits<std::size_t>::max() / 2, 4, 4, 3, 1, ConvPadding::None, Activation::Tanh);
          },
              "overflow"),
        "conv1d: sizes that overflow are refused");
}

/** @brief Input, weight and bias gradients of a convolution against finite differences. */
void Conv1dGradients()
{
    constexpr std::size_t Channels = 2;
    constexpr std::size_t Length = 7;
    constexpr std::size_t Filters = 3;
    std::mt19937 rng(61);
    struct Variant final
    {
        std::size_t kernel;
        std::size_t stride;
        ConvPadding padding;
        Activation activation;
    };
    for (Variant const& variant : {Variant{3, 1, ConvPadding::None, Activation::Tanh},
             Variant{3, 1, ConvPadding::Zero, Activation::Tanh}, Variant{4, 1, ConvPadding::Circular, Activation::Tanh},
             Variant{3, 2, ConvPadding::Circular, Activation::Identity},
             Variant{5, 3, ConvPadding::Zero, Activation::Relu}, Variant{7, 1, ConvPadding::Circular, Activation::Tanh}})
    {
        Conv1d conv(Channels, Length, Filters, variant.kernel, variant.stride, variant.padding, variant.activation);
        conv.Initialize(rng);
        auto input = RandomVector(conv.Inputs(), rng);
        auto const weights = RandomVector(conv.Outputs(), rng);
        auto const loss = [&]() { return Weighted(conv.Forward(input.data()), weights); };
        loss();
        conv.Weights().ZeroGradient();
        conv.Biases().ZeroGradient();
        auto const inputGradient = conv.Backward(weights.data());
        bool ok = true;
        for (std::size_t index = 0; index < input.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(input[index], inputGradient[index], loss);
        }
        auto const weightGradient = conv.Weights().gradient;
        for (std::size_t index = 0; index < weightGradient.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(conv.Weights().value[index], weightGradient[index], loss);
        }
        auto const biasGradient = conv.Biases().gradient;
        for (std::size_t index = 0; index < biasGradient.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(conv.Biases().value[index], biasGradient[index], loss);
        }
        bool finite = true;
        for (float const value : conv.Forward(input.data()))
        {
            finite = finite && std::isfinite(value);
        }
        Check(ok && finite, "conv1d: input, weight and bias gradients, for every padding and stride");
    }
}

/** @brief A convolution of several rows is its rows one by one, for every padding and stride. */
void Conv1dBatches()
{
    constexpr std::size_t Channels = 2;
    constexpr std::size_t Length = 9;
    constexpr std::size_t Filters = 3;
    std::mt19937 rng(67);
    bool same = true;
    for (ConvPadding const padding : {ConvPadding::None, ConvPadding::Zero, ConvPadding::Circular})
    {
        for (std::size_t const stride : {std::size_t{1}, std::size_t{2}})
        {
            for (std::size_t const rows : {std::size_t{1}, std::size_t{3}, std::size_t{8}})
            {
                Conv1d batched(Channels, Length, Filters, 4, stride, padding, Activation::Tanh);
                Conv1d single(Channels, Length, Filters, 4, stride, padding, Activation::Tanh);
                std::mt19937 batchedSeed(13);
                std::mt19937 singleSeed(13);
                batched.Initialize(batchedSeed);
                single.Initialize(singleSeed);
                batched.Reserve(rows);
                std::size_t const inputs = batched.Inputs();
                std::size_t const outputs = batched.Outputs();
                auto const input = RandomVector(rows * inputs, rng);
                auto const gradient = RandomVector(rows * outputs, rng);
                std::vector<float> const output = batched.Forward(input.data(), rows);
                std::vector<float> const inputGradient = batched.Backward(gradient.data());
                for (std::size_t row = 0; row < rows; ++row)
                {
                    same = same && SameBits(single.Forward(input.data() + row * inputs).data(), &output[row * outputs],
                        outputs);
                    same = same && SameBits(single.Backward(gradient.data() + row * outputs).data(),
                        &inputGradient[row * inputs], inputs);
                }
                same = same && SameBits(batched.Weights().gradient, single.Weights().gradient)
                    && SameBits(batched.Biases().gradient, single.Biases().gradient);
            }
        }
    }
    Check(same, "conv1d: a batch gives the outputs and gradients of its rows one by one, bit for bit");

    Conv1d reserved(Channels, Length, Filters, 3, 1, ConvPadding::Zero, Activation::Tanh);
    reserved.Reserve(2);
    auto const input = RandomVector(3 * reserved.Inputs(), rng);
    bool refused = false;
    try
    {
        reserved.Forward(input.data(), 3);
    }
    catch (std::length_error const&)
    {
        refused = true;
    }
    Check(refused, "conv1d: a pass of more rows than reserved is refused");
}

/** @brief A square kernel of ones without bias nor activation over one grid: every output sums its window. */
Conv2d SummingKernel(std::size_t height, std::size_t width, std::size_t kernel, std::size_t stride, GridPadding padding)
{
    Conv2d conv(1, height, width, 1, kernel, stride, padding, Activation::Identity);
    std::fill(conv.Weights().value.begin(), conv.Weights().value.end(), 1.F);
    return conv;
}

/** @brief Outputs and gradients of small grid convolutions, computed by hand: paddings, stride, channels, filters. */
void Conv2dByHand()
{
    // 1 2 3
    // 4 5 6
    // 7 8 9
    std::vector<float> const grid{1.F, 2.F, 3.F, 4.F, 5.F, 6.F, 7.F, 8.F, 9.F};
    std::vector<float> const ones(9, 1.F);

    Conv2d inside = SummingKernel(3, 3, 2, 1, GridPadding::None);
    Check(inside.Outputs() == 4 && StartsWith(inside.Forward(grid.data()), {12.F, 16.F, 24.F, 28.F}),
        "conv2d: without padding the kernel stays inside the grid");
    Check(StartsWith(inside.Backward(ones.data()), {1.F, 2.F, 1.F, 2.F, 4.F, 2.F, 1.F, 2.F, 1.F}),
        "conv2d: every value receives one gradient per window that reads it");
    Check(StartsWith(inside.Weights().gradient, {12.F, 16.F, 24.F, 28.F}) && inside.Biases().gradient[0] == 4.F,
        "conv2d: weight and bias gradients of a grid");

    // An even kernel pads after the last column and below the last row.
    Conv2d zero = SummingKernel(3, 3, 2, 1, GridPadding::Zero);
    Check(zero.Outputs() == 9 && StartsWith(zero.Forward(grid.data()), {12.F, 16.F, 9.F, 24.F, 28.F, 15.F, 15.F, 17.F, 9.F}),
        "conv2d: zero padding keeps the size and reads zeros beyond the four sides");

    // The first column follows the last one; zeros stand below the last row.
    Conv2d ring = SummingKernel(3, 3, 2, 1, GridPadding::CircularWidth);
    Check(ring.Outputs() == 9
            && StartsWith(ring.Forward(grid.data()), {12.F, 16.F, 14.F, 24.F, 28.F, 26.F, 15.F, 17.F, 16.F}),
        "conv2d: circular_width wraps the columns and pads the rows with zeros");
    Check(StartsWith(ring.Backward(ones.data()), {2.F, 2.F, 2.F, 4.F, 4.F, 4.F, 4.F, 4.F, 4.F}),
        "conv2d: on a ring of columns every value of a row is read as often");

    // One weight of a 3 x 3 kernel, at its first row and last column: the output is the grid moved down and left.
    for (GridPadding const padding : {GridPadding::Zero, GridPadding::CircularWidth})
    {
        Conv2d moved(1, 3, 3, 1, 3, 1, padding, Activation::Identity);
        moved.Weights().value[2] = 1.F;
        bool const wraps = padding == GridPadding::CircularWidth;
        Check(StartsWith(moved.Forward(grid.data()),
                  {0.F, 0.F, 0.F, 2.F, 3.F, wraps ? 1.F : 0.F, 5.F, 6.F, wraps ? 4.F : 0.F}),
            "conv2d: kernel weights are laid row after row, grids too");
    }

    std::vector<float> sixteen(16);
    for (std::size_t index = 0; index < sixteen.size(); ++index)
    {
        sixteen[index] = static_cast<float>(index + 1);
    }
    Conv2d strided = SummingKernel(4, 4, 2, 2, GridPadding::None);
    Check(strided.Outputs() == 4 && StartsWith(strided.Forward(sixteen.data()), {14.F, 22.F, 46.F, 54.F}),
        "conv2d: a stride of 2 keeps one row and one column out of two");

    // Two channels of 2 x 2; the first filter copies the first channel, the second the second plus one.
    Conv2d channels(2, 2, 2, 2, 1, 1, GridPadding::None, Activation::Identity);
    channels.Weights().value = {1.F, 0.F, 0.F, 1.F};
    channels.Biases().value = {0.F, 1.F};
    std::vector<float> const twoGrids{1.F, 2.F, 3.F, 4.F, 10.F, 20.F, 30.F, 40.F};
    Check(channels.Inputs() == 8
            && StartsWith(channels.Forward(twoGrids.data()), {1.F, 2.F, 3.F, 4.F, 11.F, 21.F, 31.F, 41.F}),
        "conv2d: channels are read one after the other, filters written one after the other");

    Check(Refuses([]() { Conv2d conv(1, 2, 5, 1, 3, 1, GridPadding::Zero, Activation::Tanh); },
              "a kernel of 3 x 3 is larger than the grid of 2 row(s) x 5 column(s) of each channel"),
        "conv2d: a kernel larger than the grid is refused");
    Check(Refuses([]() { Conv2d conv(1, 0, 5, 1, 1, 1, GridPadding::Zero, Activation::Tanh); }, "sizes must be positive")
            && Refuses([]() { Conv2d conv(1, 4, 5, 0, 1, 1, GridPadding::Zero, Activation::Tanh); },
                "sizes must be positive"),
        "conv2d: an empty grid or no filter is refused");
    Check(Refuses([]() {
              Conv2d conv(std::numeric_limits<std::size_t>::max() / 3, 2, 2, 4, 1, 1, GridPadding::None,
                  Activation::Tanh);
          },
              "overflow"),
        "conv2d: sizes that overflow are refused");
}

/** @brief Input, weight and bias gradients of a grid convolution against finite differences. */
void Conv2dGradients()
{
    constexpr std::size_t Channels = 2;
    constexpr std::size_t Height = 4;
    constexpr std::size_t Width = 5;
    constexpr std::size_t Filters = 3;
    std::mt19937 rng(79);
    struct Variant final
    {
        std::size_t kernel;
        std::size_t stride;
        GridPadding padding;
        Activation activation;
    };
    for (Variant const& variant : {Variant{2, 1, GridPadding::None, Activation::Tanh},
             Variant{3, 1, GridPadding::Zero, Activation::Tanh},
             Variant{3, 1, GridPadding::CircularWidth, Activation::Tanh},
             Variant{2, 2, GridPadding::CircularWidth, Activation::Identity},
             Variant{3, 2, GridPadding::Zero, Activation::Relu},
             Variant{4, 1, GridPadding::CircularWidth, Activation::Tanh}})
    {
        Conv2d conv(Channels, Height, Width, Filters, variant.kernel, variant.stride, variant.padding,
            variant.activation);
        conv.Initialize(rng);
        auto input = RandomVector(conv.Inputs(), rng);
        auto const weights = RandomVector(conv.Outputs(), rng);
        auto const loss = [&]() { return Weighted(conv.Forward(input.data()), weights); };
        loss();
        conv.Weights().ZeroGradient();
        conv.Biases().ZeroGradient();
        auto const inputGradient = conv.Backward(weights.data());
        bool ok = true;
        for (std::size_t index = 0; index < input.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(input[index], inputGradient[index], loss);
        }
        auto const weightGradient = conv.Weights().gradient;
        for (std::size_t index = 0; index < weightGradient.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(conv.Weights().value[index], weightGradient[index], loss);
        }
        auto const biasGradient = conv.Biases().gradient;
        for (std::size_t index = 0; index < biasGradient.size(); ++index)
        {
            ok = ok && MatchesFiniteDifference(conv.Biases().value[index], biasGradient[index], loss);
        }
        bool finite = true;
        for (float const value : conv.Forward(input.data()))
        {
            finite = finite && std::isfinite(value);
        }
        Check(ok && finite, "conv2d: input, weight and bias gradients, for every padding and stride");
    }
}

/** @brief A grid convolution of several rows is its rows one by one, for every padding and stride. */
void Conv2dBatches()
{
    constexpr std::size_t Channels = 2;
    constexpr std::size_t Height = 4;
    constexpr std::size_t Width = 6;
    constexpr std::size_t Filters = 3;
    std::mt19937 rng(83);
    bool same = true;
    for (GridPadding const padding : {GridPadding::None, GridPadding::Zero, GridPadding::CircularWidth})
    {
        for (std::size_t const stride : {std::size_t{1}, std::size_t{2}})
        {
            for (std::size_t const rows : {std::size_t{1}, std::size_t{3}, std::size_t{8}})
            {
                Conv2d batched(Channels, Height, Width, Filters, 3, stride, padding, Activation::Tanh);
                Conv2d single(Channels, Height, Width, Filters, 3, stride, padding, Activation::Tanh);
                std::mt19937 batchedSeed(17);
                std::mt19937 singleSeed(17);
                batched.Initialize(batchedSeed);
                single.Initialize(singleSeed);
                batched.Reserve(rows);
                std::size_t const inputs = batched.Inputs();
                std::size_t const outputs = batched.Outputs();
                auto const input = RandomVector(rows * inputs, rng);
                auto const gradient = RandomVector(rows * outputs, rng);
                std::vector<float> const output = batched.Forward(input.data(), rows);
                std::vector<float> const inputGradient = batched.Backward(gradient.data());
                for (std::size_t row = 0; row < rows; ++row)
                {
                    same = same && SameBits(single.Forward(input.data() + row * inputs).data(), &output[row * outputs],
                        outputs);
                    same = same && SameBits(single.Backward(gradient.data() + row * outputs).data(),
                        &inputGradient[row * inputs], inputs);
                }
                same = same && SameBits(batched.Weights().gradient, single.Weights().gradient)
                    && SameBits(batched.Biases().gradient, single.Biases().gradient);
            }
        }
    }
    Check(same, "conv2d: a batch gives the outputs and gradients of its rows one by one, bit for bit");

    // A pass of fewer rows after a larger one reads the zeros above and below its grids, not older rows.
    Conv2d reused(1, 3, 3, 1, 3, 1, GridPadding::Zero, Activation::Identity);
    Conv2d fresh(1, 3, 3, 1, 3, 1, GridPadding::Zero, Activation::Identity);
    std::mt19937 reusedSeed(19);
    std::mt19937 freshSeed(19);
    reused.Initialize(reusedSeed);
    fresh.Initialize(freshSeed);
    reused.Reserve(4);
    auto const many = RandomVector(4 * 9, rng);
    reused.Forward(many.data(), 4);
    auto const one = RandomVector(9, rng);
    Check(SameBits(reused.Forward(one.data(), 1).data(), fresh.Forward(one.data()).data(), 9),
        "conv2d: the padding of a row does not keep values of earlier passes");

    Conv2d reserved(Channels, Height, Width, Filters, 3, 1, GridPadding::Zero, Activation::Tanh);
    reserved.Reserve(2);
    auto const input = RandomVector(3 * reserved.Inputs(), rng);
    bool refused = false;
    try
    {
        reserved.Forward(input.data(), 3);
    }
    catch (std::length_error const&)
    {
        refused = true;
    }
    Check(refused, "conv2d: a pass of more rows than reserved is refused");
}

} // namespace

/** @brief Whether two values are equal up to float rounding. */
bool Near(float value, double expected)
{
    return std::abs(static_cast<double>(value) - expected) <= 1e-6;
}

/** @brief A memory of one value fed by one input, every weight and bias zero. */
Gru BlankGru()
{
    Gru gru(1, 1);
    for (Parameter* const parameter : {&gru.InputWeights(), &gru.StateWeights(), &gru.InputBiases(), &gru.StateBiases()})
    {
        std::fill(parameter->value.begin(), parameter->value.end(), 0.F);
    }
    return gru;
}

void GruByHand()
{
    float const one = 1.F;
    float const two = 2.F;
    float const* const fromTwo[] = {&two};
    float const* const fromOne[] = {&one};

    // Zero weights: both gates are sigmoid(0) = 1/2 and the candidate is tanh(0) = 0, so h' = h / 2.
    Gru blank = BlankGru();
    Check(Near(blank.Forward(&one, fromTwo, 0)[0], 1.0), "gru: with zero weights the state is halved");
    Check(Near(blank.Forward(&one, nullptr, 0)[0], 0.0), "gru: without states a row starts from the zero state");

    // The candidate reads the input: n = tanh(Wxn x), h' = n / 2 from the zero state.
    Gru input = BlankGru();
    input.InputWeights().value[2] = 1.F;
    Check(Near(input.Forward(&one, nullptr, 0)[0], 0.5 * std::tanh(1.0)), "gru: candidate from the input");

    // The candidate reads the state through the reset gate: n = tanh(r Whn h) with r = 1/2.
    Gru state = BlankGru();
    state.StateWeights().value[2] = 1.F;
    Check(Near(state.Forward(&one, fromOne, 0)[0], 0.5 * std::tanh(0.5) + 0.5),
        "gru: candidate from the state, through the reset gate");

    // A bias of 100 saturates the update gate to 1: the state is kept whatever the candidate.
    Gru kept = BlankGru();
    kept.InputBiases().value[1] = 100.F;
    Check(Near(kept.Forward(&one, fromTwo, 0)[0], 2.0), "gru: a saturated update gate keeps the state");

    // A row that continues the row before it starts from its output: 2 -> 1 -> 1/2.
    Gru chain = BlankGru();
    chain.Reserve(2);
    float const inputs[] = {1.F, 1.F};
    float const* const continued[] = {&two, nullptr};
    std::vector<float> const& outputs = chain.Forward(inputs, continued, 0, 2);
    Check(Near(outputs[0], 1.0) && Near(outputs[1], 0.5), "gru: a row continues the row before it");

    // The state is read `offset` values after the pointer: the states of several blocks follow one another.
    float const states[] = {7.F, 2.F};
    float const* const shifted[] = {states};
    Check(Near(blank.Forward(&one, shifted, 1)[0], 1.0), "gru: the state is read at the block's offset");

    float const* const orphan[] = {nullptr};
    Check(Refuses([&]() { blank.Forward(&one, orphan, 0); }, "must start from a state"),
        "gru: a first row that continues nothing is refused");
    Check(Refuses([]() { Gru gru(0, 3); }, "sizes must be positive")
            && Refuses([]() { Gru gru(3, 0); }, "sizes must be positive"),
        "gru: empty sizes are refused");
}

/**
 * @brief A sequence of five steps: the first starts from a given state, the fourth starts
 *        again from another given state (an episode that starts inside the sequence), the
 *        others continue. Every gradient is checked through time.
 */
void GruGradients()
{
    constexpr std::size_t Inputs = 3;
    constexpr std::size_t Width = 4;
    constexpr std::size_t Steps = 5;
    std::mt19937 rng(11);
    Gru gru(Inputs, Width);
    gru.Initialize(rng);
    gru.Reserve(Steps);
    auto input = RandomVector(Steps * Inputs, rng);
    auto const first = RandomVector(Width, rng);
    auto const restart = RandomVector(Width, rng);
    auto const weights = RandomVector(Steps * Width, rng);
    float const* const states[Steps] = {first.data(), nullptr, nullptr, restart.data(), nullptr};
    auto const loss = [&]() {
        std::vector<float> const& output = gru.Forward(input.data(), states, 0, Steps);
        return Weighted(std::vector<float>(output.begin(), output.begin() + Steps * Width), weights);
    };
    loss();
    std::vector<Parameter*> const parameters = {&gru.InputWeights(), &gru.StateWeights(), &gru.InputBiases(),
        &gru.StateBiases()};
    for (Parameter* const parameter : parameters)
    {
        parameter->ZeroGradient();
    }
    std::vector<float> const inputGradient = gru.Backward(weights.data());
    bool ok = true;
    for (std::size_t index = 0; index < input.size(); ++index)
    {
        ok = ok && MatchesFiniteDifference(input[index], inputGradient[index], loss);
    }
    Check(ok, "gru: input gradients of every step, through the steps after it");
    for (Parameter* const parameter : parameters)
    {
        std::vector<float> const gradient = parameter->gradient;
        bool tensor = true;
        for (std::size_t index = 0; index < gradient.size(); ++index)
        {
            tensor = tensor && MatchesFiniteDifference(parameter->value[index], gradient[index], loss);
        }
        Check(tensor, "gru: parameter gradients accumulated over the sequence");
    }

    // The gradient stops at the step that starts again: the steps before it do not feel the steps after it.
    std::vector<float> lateOnly(Steps * Width, 0.F);
    std::copy(weights.begin() + 3 * Width, weights.end(), lateOnly.begin() + 3 * Width);
    loss();
    std::vector<float> const lateGradient = gru.Backward(lateOnly.data());
    bool stopped = true;
    for (std::size_t index = 0; index < 3 * Inputs; ++index)
    {
        stopped = stopped && lateGradient[index] == 0.F;
    }
    Check(stopped, "gru: no gradient goes back past a step that starts from a given state");
}

/** @brief Two sequences in one pass are the two sequences one after the other, bit for bit. */
void GruBatches()
{
    constexpr std::size_t Inputs = 3;
    constexpr std::size_t Width = 5;
    constexpr std::size_t FirstSteps = 3;
    constexpr std::size_t SecondSteps = 2;
    constexpr std::size_t Rows = FirstSteps + SecondSteps;
    std::mt19937 rng(12);
    Gru batched(Inputs, Width);
    batched.Initialize(rng);
    Gru single(Inputs, Width);
    single.InputWeights().value = batched.InputWeights().value;
    single.StateWeights().value = batched.StateWeights().value;
    single.InputBiases().value = batched.InputBiases().value;
    single.StateBiases().value = batched.StateBiases().value;
    // More rows reserved than a pass uses: the buffers hold the reserved rows.
    batched.Reserve(Rows + 2);
    single.Reserve(FirstSteps);
    auto const input = RandomVector(Rows * Inputs, rng);
    auto const gradient = RandomVector(Rows * Width, rng);
    auto const firstState = RandomVector(Width, rng);
    auto const secondState = RandomVector(Width, rng);
    float const* const states[Rows] = {firstState.data(), nullptr, nullptr, secondState.data(), nullptr};

    std::vector<float> const output = batched.Forward(input.data(), states, 0, Rows);
    std::vector<float> const inputGradient = batched.Backward(gradient.data());

    bool same = true;
    std::vector<float> const firstOutput = single.Forward(input.data(), states, 0, FirstSteps);
    std::vector<float> const firstGradient = single.Backward(gradient.data());
    same = same && SameBits(output.data(), firstOutput.data(), FirstSteps * Width)
        && SameBits(inputGradient.data(), firstGradient.data(), FirstSteps * Inputs);
    std::vector<float> const secondOutput =
        single.Forward(input.data() + FirstSteps * Inputs, states + FirstSteps, 0, SecondSteps);
    std::vector<float> const secondGradient = single.Backward(gradient.data() + FirstSteps * Width);
    same = same && SameBits(output.data() + FirstSteps * Width, secondOutput.data(), SecondSteps * Width)
        && SameBits(inputGradient.data() + FirstSteps * Inputs, secondGradient.data(), SecondSteps * Inputs);
    Check(same, "gru: two sequences in a pass give the outputs and input gradients of each one alone");
    Check(SameBits(batched.InputWeights().gradient, single.InputWeights().gradient)
            && SameBits(batched.StateWeights().gradient, single.StateWeights().gradient)
            && SameBits(batched.InputBiases().gradient, single.InputBiases().gradient)
            && SameBits(batched.StateBiases().gradient, single.StateBiases().gradient),
        "gru: parameter gradients accumulate sequence after sequence, as one sequence at a time");

    // A step alone from the state the step before it left: the same next state as inside the sequence.
    Gru step(Inputs, Width);
    step.InputWeights().value = batched.InputWeights().value;
    step.StateWeights().value = batched.StateWeights().value;
    step.InputBiases().value = batched.InputBiases().value;
    step.StateBiases().value = batched.StateBiases().value;
    std::vector<float> state = firstState;
    bool stepwise = true;
    for (std::size_t row = 0; row < FirstSteps; ++row)
    {
        float const* const from[] = {state.data()};
        std::vector<float> const& next = step.Forward(input.data() + row * Inputs, from, 0);
        stepwise = stepwise && SameBits(next.data(), output.data() + row * Width, Width);
        state.assign(next.begin(), next.begin() + Width);
    }
    Check(stepwise, "gru: a sequence in one pass gives the states of its steps taken one at a time");
}

int main()
{
    DenseGradients();
    EntityEncoderGradients();
    AttentionGradients();
    AttentionWithKeysGradients();
    PoolGradients();
    MaskFillBlocks();
    DenseBatches();
    EntityEncoderBatches();
    AttentionBatches();
    PoolBatches();
    Conv1dByHand();
    Conv1dGradients();
    Conv1dBatches();
    Conv2dByHand();
    Conv2dGradients();
    Conv2dBatches();
    GruByHand();
    GruGradients();
    GruBatches();
    if (failures != 0)
    {
        std::cerr << failures << " graph block check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit graph block tests passed\n";
    return EXIT_SUCCESS;
}
