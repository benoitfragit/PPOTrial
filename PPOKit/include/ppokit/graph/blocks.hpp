/**
 * @file PPOKit/include/ppokit/graph/blocks.hpp
 * @brief Differentiable blocks of PPOKit graphs: dense, entity encoder, masked attention,
 *        masked pooling, concatenation, convolution (along a line, over a grid) and a recurrent
 *        memory (GRU).
 * @details Each block owns its parameters and the buffers of one forward pass, allocated
 * in its constructor and by Reserve: Forward and Backward never allocate. Backward computes
 * the exact gradient of the outputs it receives, accumulates parameter gradients and
 * returns the gradient of its inputs. Sets are row-major `[capacity x features]` with a
 * presence mask: absent entities never influence an output nor receive a gradient.
 *
 * Batches: a pass takes `rows` rows at once (one by default), each input being its rows one
 * after the other, up to the rows given to Reserve. The buffers a block returns hold the
 * reserved rows; the first `rows` are those of the pass. A batch is the same arithmetic as
 * its rows passed one by one, in the same order: every output, every input gradient and
 * every accumulated parameter gradient is the same, bit for bit. Dense::ForwardRows is the
 * one kernel a faster, reordered product (BLAS) would replace.
 *
 * Masking by fill value (the `masked_fill` networks the red RLMission weights were trained
 * with): an entity encoder that encodes absent entities too, a maximum that counts them as
 * the fill value, an attention that adds the fill value to their scores and softmaxes over
 * every entity. With no present entity these networks output what those weights expect
 * (the fill value propagates), where the default masking outputs zeros.
 * Design: docs/architecture/ppokit-graph-blocks.md.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::graph {

namespace detail {

/** @brief Checks the rows of a pass against the rows a block reserved storage for. */
inline void RequireReservedRows(std::size_t rows, std::size_t reserved)
{
    if (rows == 0 || rows > reserved)
    {
        throw std::length_error("PPOKit graph: a pass of " + std::to_string(rows) + " row(s) with "
            + std::to_string(reserved) + " reserved");
    }
}

/** @brief Number of rows to reserve, at least one. */
inline std::size_t RequireRows(std::size_t rows)
{
    if (rows == 0)
    {
        throw std::invalid_argument("PPOKit graph: at least one row must be reserved");
    }
    return rows;
}

} // namespace detail

/** @brief Activation of a dense layer. */
enum class Activation : std::uint8_t
{
    Identity,
    Relu,
    Tanh,
};

/** @brief Values of one parameter tensor and their accumulated gradient. */
struct Parameter final
{
    std::vector<float> value;
    std::vector<float> gradient;

    explicit Parameter(std::size_t size = 0) : value(size, 0.F), gradient(size, 0.F) {}
    void ZeroGradient() noexcept { std::fill(gradient.begin(), gradient.end(), 0.F); }
};

/** @brief Applies an activation to a pre-activation value. */
inline float Activate(Activation activation, float x) noexcept
{
    switch (activation)
    {
    case Activation::Relu:
        return x > 0.F ? x : 0.F;
    case Activation::Tanh:
        return std::tanh(x);
    case Activation::Identity:
        break;
    }
    return x;
}

/** @brief Derivative of the activation, from its pre-activation and output values. */
inline float ActivationSlope(Activation activation, float preActivation, float output) noexcept
{
    switch (activation)
    {
    case Activation::Relu:
        return preActivation > 0.F ? 1.F : 0.F;
    case Activation::Tanh:
        return 1.F - output * output;
    case Activation::Identity:
        break;
    }
    return 1.F;
}

/**
 * @brief Fully connected layer y = activation(W x + b), W of shape [outputs x inputs].
 * @details Also the per-entity transform of EntityEncoder, which calls the row-level
 * helpers on each present entity with shared weights.
 */
class Dense final
{
public:
    Dense(std::size_t inputs, std::size_t outputs, Activation activation)
        : inputs_(inputs), outputs_(outputs), activation_(activation), weights_(inputs * outputs),
          biases_(outputs), transposedWeights_(inputs * outputs)
    {
        if (inputs == 0 || outputs == 0)
        {
            throw std::invalid_argument("PPOKit dense: sizes must be positive");
        }
        Reserve(1);
    }

    /**
     * @brief Weights and biases uniform in +/- 1 / sqrt(inputs): the default of rl_tools
     *        (init_kaiming with a = sqrt(5), as PyTorch), that of the FlightControl3D
     *        learner. Every dense layer, heads included.
     */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        float const bound = 1.F / std::sqrt(static_cast<float>(inputs_));
        std::uniform_real_distribution<float> uniform(-bound, bound);
        for (float& weight : weights_.value)
        {
            weight = uniform(rng);
        }
        for (float& bias : biases_.value)
        {
            bias = uniform(rng);
        }
    }

    std::size_t Inputs() const noexcept { return inputs_; }
    std::size_t Outputs() const noexcept { return outputs_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        preActivation_.assign(rows * outputs_, 0.F);
        output_.assign(rows * outputs_, 0.F);
        inputGradient_.assign(rows * inputs_, 0.F);
    }

    /**
     * @brief Forward pass on `rows` input rows; `input` must stay valid until Backward.
     * @return [reserved rows x outputs]; the first `rows` rows are those of this pass.
     */
    std::vector<float> const& Forward(float const* input, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        lastInput_ = input;
        rows_ = rows;
        ForwardRows(input, rows, preActivation_.data(), output_.data());
        return output_;
    }

    /**
     * @brief Backward pass of the last Forward: accumulates parameter gradients row after row.
     * @param outputGradient One gradient row per row of the last Forward.
     * @return d input, [reserved rows x inputs].
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        for (std::size_t row = 0; row < rows_; ++row)
        {
            BackwardRow(lastInput_ + row * inputs_, &preActivation_[row * outputs_], &output_[row * outputs_],
                outputGradient + row * outputs_, &inputGradient_[row * inputs_]);
        }
        return inputGradient_;
    }

    /** @brief y = activation(W x + b) for one row, writing the pre-activation and the output. */
    void ForwardRow(float const* input, float* preActivation, float* output) const noexcept
    {
        for (std::size_t out = 0; out < outputs_; ++out)
        {
            float sum = biases_.value[out];
            float const* row = &weights_.value[out * inputs_];
            for (std::size_t in = 0; in < inputs_; ++in)
            {
                sum += row[in] * input[in];
            }
            preActivation[out] = sum;
            output[out] = Activate(activation_, sum);
        }
    }

    /**
     * @brief ForwardRow on `rows` consecutive rows, each giving the values it gives alone.
     * @param present Null, or one flag per row: a row whose flag is 0 is left untouched.
     * @details Every pre-activation is the sum of ForwardRow, its terms added in the same
     * order. From RowsWorthTransposing rows on, the terms of all the outputs of a row are
     * added together, reading a transposed copy of the weights made for this call: the
     * loop over the outputs is contiguous and independent, which a compiler vectorizes,
     * where the sum of one output alone is a chain of dependent additions.
     */
    void ForwardRows(float const* input, std::size_t rows, float* preActivation, float* output,
        std::uint8_t const* present = nullptr)
    {
        bool const transposed = rows >= RowsWorthTransposing;
        if (transposed)
        {
            TransposeWeights();
        }
        for (std::size_t row = 0; row < rows; ++row)
        {
            if (present != nullptr && present[row] == 0)
            {
                continue;
            }
            float const* const rowInput = input + row * inputs_;
            float* const rowPreActivation = preActivation + row * outputs_;
            float* const rowOutput = output + row * outputs_;
            if (transposed)
            {
                ForwardRowTransposed(rowInput, rowPreActivation, rowOutput);
            }
            else
            {
                ForwardRow(rowInput, rowPreActivation, rowOutput);
            }
        }
    }

    /** @brief Gradient of one row: accumulates dW and db, writes d input (overwritten). */
    void BackwardRow(float const* input, float const* preActivation, float const* output, float const* outputGradient,
        float* inputGradient) noexcept
    {
        std::fill(inputGradient, inputGradient + inputs_, 0.F);
        for (std::size_t out = 0; out < outputs_; ++out)
        {
            float const delta = outputGradient[out] * ActivationSlope(activation_, preActivation[out], output[out]);
            biases_.gradient[out] += delta;
            float* gradientRow = &weights_.gradient[out * inputs_];
            float const* row = &weights_.value[out * inputs_];
            for (std::size_t in = 0; in < inputs_; ++in)
            {
                gradientRow[in] += delta * input[in];
                inputGradient[in] += delta * row[in];
            }
        }
    }

    /** @brief Output of the last Forward. */
    std::vector<float> const& Output() const noexcept { return output_; }
    Parameter& Weights() noexcept { return weights_; }
    Parameter& Biases() noexcept { return biases_; }

private:
    /** @brief Rows from which a transposed copy of the weights pays for itself. */
    static constexpr std::size_t RowsWorthTransposing = 4;

    /** @brief Copies the weights as [inputs x outputs]; they may have changed since the last call. */
    void TransposeWeights() noexcept
    {
        for (std::size_t out = 0; out < outputs_; ++out)
        {
            float const* row = &weights_.value[out * inputs_];
            for (std::size_t in = 0; in < inputs_; ++in)
            {
                transposedWeights_[in * outputs_ + out] = row[in];
            }
        }
    }

    /** @brief ForwardRow from the transposed weights: one input after the other, for every output. */
    void ForwardRowTransposed(float const* input, float* preActivation, float* output) const noexcept
    {
        std::copy(biases_.value.begin(), biases_.value.end(), preActivation);
        for (std::size_t in = 0; in < inputs_; ++in)
        {
            float const value = input[in];
            float const* column = &transposedWeights_[in * outputs_];
            for (std::size_t out = 0; out < outputs_; ++out)
            {
                preActivation[out] += column[out] * value;
            }
        }
        for (std::size_t out = 0; out < outputs_; ++out)
        {
            output[out] = Activate(activation_, preActivation[out]);
        }
    }

    std::size_t inputs_;
    std::size_t outputs_;
    Activation activation_;
    Parameter weights_;
    Parameter biases_;
    /** @brief Scratch of ForwardRows: the weights as [inputs x outputs]. */
    std::vector<float> transposedWeights_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    std::vector<float> preActivation_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    float const* lastInput_ = nullptr;
};

/**
 * @brief Encodes every present entity of a set with the same dense layer.
 * @details Output set [capacity x width]; absent entities give zero rows and no gradient,
 * unless `encodeAbsent`: then every entity is encoded and receives its gradient, as a
 * network without masking does (the mask still travels with the set).
 */
class EntityEncoder final
{
public:
    EntityEncoder(std::size_t capacity, std::size_t features, std::size_t width, Activation activation,
        bool encodeAbsent = false)
        : capacity_(capacity), encodeAbsent_(encodeAbsent), dense_(features, width, activation)
    {
        if (capacity == 0)
        {
            throw std::invalid_argument("PPOKit entity encoder: the capacity must be positive");
        }
        Reserve(1);
    }

    template<typename Engine>
    void Initialize(Engine& rng)
    {
        dense_.Initialize(rng);
    }

    std::size_t Width() const noexcept { return dense_.Outputs(); }

    /** @brief Storage for passes of up to `rows` sets (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        entities_ = 0;
        std::size_t const entities = rows * capacity_;
        preActivation_.assign(entities * dense_.Outputs(), 0.F);
        output_.assign(entities * dense_.Outputs(), 0.F);
        inputGradient_.assign(entities * dense_.Inputs(), 0.F);
    }

    /**
     * @param input `rows` sets [capacity x features], one after the other.
     * @param mask One flag per entity of each set, true when present.
     * @return The encoded sets, [reserved rows x capacity x width].
     */
    std::vector<float> const& Forward(float const* input, std::uint8_t const* mask, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        lastInput_ = input;
        lastMask_ = mask;
        entities_ = rows * capacity_;
        // The entities of the pass are the rows of the dense layer; absent ones stay zero.
        std::fill(output_.begin(), output_.begin() + entities_ * dense_.Outputs(), 0.F);
        dense_.ForwardRows(input, entities_, preActivation_.data(), output_.data(), encodeAbsent_ ? nullptr : mask);
        return output_;
    }

    /** @param outputGradient One gradient set per set of the last Forward. */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        std::size_t const features = dense_.Inputs();
        std::size_t const width = dense_.Outputs();
        std::fill(inputGradient_.begin(), inputGradient_.begin() + entities_ * features, 0.F);
        for (std::size_t entity = 0; entity < entities_; ++entity)
        {
            if (encodeAbsent_ || lastMask_[entity] != 0)
            {
                dense_.BackwardRow(lastInput_ + entity * features, &preActivation_[entity * width],
                    &output_[entity * width], outputGradient + entity * width, &inputGradient_[entity * features]);
            }
        }
        return inputGradient_;
    }

    Dense& Layer() noexcept { return dense_; }

private:
    std::size_t capacity_;
    bool encodeAbsent_;
    Dense dense_;
    std::size_t reservedRows_ = 1;
    /** @brief Entities of the last Forward: its rows times the capacity. */
    std::size_t entities_ = 0;
    std::vector<float> preActivation_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    float const* lastInput_ = nullptr;
    std::uint8_t const* lastMask_ = nullptr;
};

/**
 * @brief Single-head scaled dot-product attention of a query over the present entities.
 * @details p_i = softmax_i(q . k_i / sqrt(d)) over present entities, output = sum_i p_i v_i.
 * An empty set outputs zeros. The values v_i are the entity embeddings; the keys k_i are
 * the same embeddings, or a separate set of the same shape (e.g. a projection of them).
 *
 * With a fill value f (masked_fill): s_i = q . k_i / sqrt(d) + (absent ? f : 0),
 * in float, and the softmax runs over every entity. Absent entities then weigh nothing
 * beside a present one (exp underflows), and with no present entity the output is the
 * softmax of the filled scores rather than zeros.
 */
class MaskedAttention final
{
public:
    MaskedAttention(std::size_t capacity, std::size_t width, std::optional<float> fill = std::nullopt)
        : capacity_(capacity), width_(width), fill_(fill), everyEntity_(capacity, std::uint8_t{1})
    {
        if (capacity == 0 || width == 0)
        {
            throw std::invalid_argument("PPOKit attention: sizes must be positive");
        }
        Reserve(1);
    }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        probabilities_.assign(rows * capacity_, 0.F);
        present_.assign(rows, 0);
        output_.assign(rows * width_, 0.F);
        queryGradient_.assign(rows * width_, 0.F);
        setGradient_.assign(rows * capacity_ * width_, 0.F);
        keyGradient_.assign(rows * capacity_ * width_, 0.F);
    }

    /** @brief Attention whose keys are the values themselves. */
    std::vector<float> const& Forward(float const* query, float const* set, std::uint8_t const* mask,
        std::size_t rows = 1)
    {
        return Forward(query, set, set, mask, rows);
    }

    /**
     * @brief Attention with keys apart from the values; `keys` may be `set`.
     * @param query `rows` queries of `width` values, one after the other.
     * @param keys `rows` sets of capacity x width keys, read for the scores.
     * @param set `rows` sets of capacity x width values, averaged by the attention weights.
     * @return The attended values, [reserved rows x width].
     */
    std::vector<float> const& Forward(float const* query, float const* keys, float const* set, std::uint8_t const* mask,
        std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        lastQuery_ = query;
        lastKeys_ = keys;
        lastSet_ = set;
        lastMask_ = mask;
        rows_ = rows;
        std::size_t const setSize = capacity_ * width_;
        for (std::size_t row = 0; row < rows; ++row)
        {
            float const* const rowQuery = query + row * width_;
            float const* const rowKeys = keys + row * setSize;
            float const* const rowSet = set + row * setSize;
            std::uint8_t const* const rowMask = mask + row * capacity_;
            float* const probabilities = &probabilities_[row * capacity_];
            float* const output = &output_[row * width_];
            present_[row] = fill_ ? ForwardFilledRow(rowQuery, rowKeys, rowSet, rowMask, probabilities, output)
                                  : ForwardMaskedRow(rowQuery, rowKeys, rowSet, rowMask, probabilities, output);
        }
        return output_;
    }

    /**
     * @brief Writes d query, d values and d keys of every row of the last Forward; read them
     *        with QueryGradient, SetGradient and KeyGradient. Without separate keys, the set
     *        gradient holds both parts.
     * @param outputGradient One gradient row per row of the last Forward.
     */
    void Backward(float const* outputGradient)
    {
        std::size_t const setSize = capacity_ * width_;
        std::fill(queryGradient_.begin(), queryGradient_.begin() + rows_ * width_, 0.F);
        std::fill(setGradient_.begin(), setGradient_.begin() + rows_ * setSize, 0.F);
        std::fill(keyGradient_.begin(), keyGradient_.begin() + rows_ * setSize, 0.F);
        for (std::size_t row = 0; row < rows_; ++row)
        {
            if (present_[row] != 0)
            {
                BackwardRow(row, outputGradient + row * width_);
            }
        }
    }

    /** @brief Gradients of the last Backward, [reserved rows x ...]. */
    std::vector<float> const& QueryGradient() const noexcept { return queryGradient_; }
    std::vector<float> const& SetGradient() const noexcept { return setGradient_; }
    /** @brief Gradient of the separate keys (zeros when the keys are the values). */
    std::vector<float> const& KeyGradient() const noexcept { return keyGradient_; }
    /** @brief Attention weights of the last Forward, [reserved rows x capacity]. */
    std::vector<float> const& Weights() const noexcept { return probabilities_; }

private:
    float Dot(float const* left, float const* right) const noexcept
    {
        float sum = 0.F;
        for (std::size_t d = 0; d < width_; ++d)
        {
            sum += left[d] * right[d];
        }
        return sum;
    }

    /**
     * @brief Forward of one row over its present entities.
     * @return The number of present entities; without any, the output is zero.
     */
    std::size_t ForwardMaskedRow(float const* query, float const* keys, float const* set, std::uint8_t const* mask,
        float* probabilities, float* output) const noexcept
    {
        float const scale = 1.F / std::sqrt(static_cast<float>(width_));
        float largest = -std::numeric_limits<float>::infinity();
        std::size_t present = 0;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            probabilities[entity] = 0.F;
            if (mask[entity] == 0)
            {
                continue;
            }
            ++present;
            probabilities[entity] = Dot(query, keys + entity * width_) * scale;
            largest = std::max(largest, probabilities[entity]);
        }
        std::fill(output, output + width_, 0.F);
        if (present == 0)
        {
            return present;
        }
        // Softmax shifted by the largest score for numerical stability.
        float denominator = 0.F;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] != 0)
            {
                probabilities[entity] = std::exp(probabilities[entity] - largest);
                denominator += probabilities[entity];
            }
        }
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] == 0)
            {
                continue;
            }
            probabilities[entity] /= denominator;
            for (std::size_t d = 0; d < width_; ++d)
            {
                output[d] += probabilities[entity] * set[entity * width_ + d];
            }
        }
        return present;
    }

    /**
     * @brief Forward of one row with a fill value: every entity takes part, an absent one
     *        with the fill added to its score.
     * @return The capacity: Backward then treats every entity as present.
     */
    std::size_t ForwardFilledRow(float const* query, float const* keys, float const* set, std::uint8_t const* mask,
        float* probabilities, float* output) const noexcept
    {
        // q . k divided by sqrt(d) in float, then the fill in float: the order the weights were trained with.
        float const root = std::sqrt(static_cast<float>(width_));
        float largest = -std::numeric_limits<float>::infinity();
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            float score = Dot(query, keys + entity * width_) / root;
            if (mask[entity] == 0)
            {
                score += *fill_;
            }
            probabilities[entity] = score;
            largest = std::max(largest, score);
        }
        float denominator = 0.F;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            probabilities[entity] = std::exp(probabilities[entity] - largest);
            denominator += probabilities[entity];
        }
        std::fill(output, output + width_, 0.F);
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            probabilities[entity] /= denominator;
            for (std::size_t d = 0; d < width_; ++d)
            {
                output[d] += probabilities[entity] * set[entity * width_ + d];
            }
        }
        return capacity_;
    }

    /** @brief Gradients of one row that had entities taking part; its gradient buffers are zero. */
    void BackwardRow(std::size_t row, float const* outputGradient) noexcept
    {
        std::size_t const setSize = capacity_ * width_;
        float const* const query = lastQuery_ + row * width_;
        float const* const keys = lastKeys_ + row * setSize;
        float const* const set = lastSet_ + row * setSize;
        // With a fill value every entity took part in the softmax.
        std::uint8_t const* const mask = fill_ ? everyEntity_.data() : lastMask_ + row * capacity_;
        float const* const probabilities = &probabilities_[row * capacity_];
        float* const queryGradient = &queryGradient_[row * width_];
        float* const setGradient = &setGradient_[row * setSize];
        float* const keyGradient = lastKeys_ == lastSet_ ? setGradient : &keyGradient_[row * setSize];
        float const scale = 1.F / std::sqrt(static_cast<float>(width_));
        // d out / d p_i = v_i; through the softmax: d s_i = p_i (g . v_i - sum_j p_j g . v_j).
        float expected = 0.F;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] != 0)
            {
                expected += probabilities[entity] * Dot(outputGradient, set + entity * width_);
            }
        }
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] == 0)
            {
                continue;
            }
            float const* value = set + entity * width_;
            float const* key = keys + entity * width_;
            float const scoreGradient = probabilities[entity] * (Dot(outputGradient, value) - expected) * scale;
            for (std::size_t d = 0; d < width_; ++d)
            {
                setGradient[entity * width_ + d] += probabilities[entity] * outputGradient[d];
                keyGradient[entity * width_ + d] += scoreGradient * query[d];
                queryGradient[d] += scoreGradient * key[d];
            }
        }
    }

    std::size_t capacity_;
    std::size_t width_;
    std::optional<float> fill_;
    /** @brief The mask of a filled attention's backward: every entity took part. */
    std::vector<std::uint8_t> everyEntity_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    std::vector<float> probabilities_;
    /** @brief Entities that took part in the softmax of each row of the last Forward. */
    std::vector<std::size_t> present_;
    std::vector<float> output_;
    std::vector<float> queryGradient_;
    std::vector<float> setGradient_;
    std::vector<float> keyGradient_;
    float const* lastQuery_ = nullptr;
    float const* lastKeys_ = nullptr;
    float const* lastSet_ = nullptr;
    std::uint8_t const* lastMask_ = nullptr;
};

/** @brief Reduction of a masked pool. */
enum class PoolMode : std::uint8_t
{
    Mean,
    Max,
};

/**
 * @brief Mean or maximum over the present entities, per feature; zeros for an empty set.
 * @details A maximum with a fill value counts absent entities as that value (masked_fill
 * before the max): the maximum of the present ones, or the fill for an empty set.
 */
class MaskedPool final
{
public:
    MaskedPool(std::size_t capacity, std::size_t width, PoolMode mode, std::optional<float> fill = std::nullopt)
        : capacity_(capacity), width_(width), mode_(mode), fill_(fill)
    {
        if (capacity == 0 || width == 0)
        {
            throw std::invalid_argument("PPOKit pooling: sizes must be positive");
        }
        if (fill && mode != PoolMode::Max)
        {
            throw std::invalid_argument("PPOKit pooling: a fill value applies to a maximum only");
        }
        Reserve(1);
    }

    /** @brief Storage for passes of up to `rows` sets (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        present_.assign(rows, 0);
        output_.assign(rows * width_, 0.F);
        inputGradient_.assign(rows * capacity_ * width_, 0.F);
    }

    /**
     * @param set `rows` sets [capacity x width], one after the other, with their masks.
     * @return The pooled values, [reserved rows x width].
     */
    std::vector<float> const& Forward(float const* set, std::uint8_t const* mask, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        lastSet_ = set;
        lastMask_ = mask;
        rows_ = rows;
        for (std::size_t row = 0; row < rows; ++row)
        {
            ForwardRow(set + row * capacity_ * width_, mask + row * capacity_, present_[row], &output_[row * width_]);
        }
        return output_;
    }

    /** @param outputGradient One gradient row per row of the last Forward. */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        std::size_t const setSize = capacity_ * width_;
        std::fill(inputGradient_.begin(), inputGradient_.begin() + rows_ * setSize, 0.F);
        for (std::size_t row = 0; row < rows_; ++row)
        {
            if (present_[row] != 0)
            {
                BackwardRow(row, outputGradient + row * width_, &inputGradient_[row * setSize]);
            }
        }
        return inputGradient_;
    }

private:
    /** @brief Pools one set; `present` receives its number of present entities. */
    void ForwardRow(float const* set, std::uint8_t const* mask, std::size_t& present, float* output) const noexcept
    {
        present = 0;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            present += mask[entity] != 0 ? 1 : 0;
        }
        std::fill(output, output + width_, fill_.value_or(0.F));
        if (present == 0)
        {
            return;
        }
        for (std::size_t d = 0; d < width_; ++d)
        {
            output[d] = mode_ == PoolMode::Mean ? MeanOf(set, mask, present, d) : MaxOf(set, mask, d);
        }
    }

    /** @brief Gradient of one set that has present entities; its gradient buffer is zero. */
    void BackwardRow(std::size_t row, float const* outputGradient, float* inputGradient) const noexcept
    {
        float const* const set = lastSet_ + row * capacity_ * width_;
        std::uint8_t const* const mask = lastMask_ + row * capacity_;
        for (std::size_t d = 0; d < width_; ++d)
        {
            if (mode_ == PoolMode::Max)
            {
                DistributeMaxGradient(set, mask, output_[row * width_ + d], d, outputGradient[d], inputGradient);
                continue;
            }
            float const share = outputGradient[d] / static_cast<float>(present_[row]);
            for (std::size_t entity = 0; entity < capacity_; ++entity)
            {
                if (mask[entity] != 0)
                {
                    inputGradient[entity * width_ + d] = share;
                }
            }
        }
    }

    float MeanOf(float const* set, std::uint8_t const* mask, std::size_t present, std::size_t d) const noexcept
    {
        float sum = 0.F;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] != 0)
            {
                sum += set[entity * width_ + d];
            }
        }
        return sum / static_cast<float>(present);
    }

    float MaxOf(float const* set, std::uint8_t const* mask, std::size_t d) const noexcept
    {
        float best = fill_.value_or(-std::numeric_limits<float>::infinity());
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] != 0)
            {
                best = std::max(best, set[entity * width_ + d]);
            }
        }
        return best;
    }

    /**
     * @brief Shares the gradient of a maximum equally between the entities that reach it.
     * @param best The maximum of feature `d`, as Forward output it.
     * @details Ties are exact (several entities saturating tanh, or duplicates); sharing
     * gives the mean subgradient, as the hand-written Blue attention does.
     */
    void DistributeMaxGradient(float const* set, std::uint8_t const* mask, float best, std::size_t d, float gradient,
        float* inputGradient) const noexcept
    {
        std::size_t ties = 0;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            ties += mask[entity] != 0 && set[entity * width_ + d] == best ? 1 : 0;
        }
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] != 0 && set[entity * width_ + d] == best)
            {
                inputGradient[entity * width_ + d] = gradient / static_cast<float>(ties);
            }
        }
    }

    std::size_t capacity_;
    std::size_t width_;
    PoolMode mode_;
    std::optional<float> fill_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    /** @brief Present entities of each set of the last Forward. */
    std::vector<std::size_t> present_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    float const* lastSet_ = nullptr;
    std::uint8_t const* lastMask_ = nullptr;
};

/** @brief What a convolution reads beyond the borders of its input. */
enum class ConvPadding : std::uint8_t
{
    /** @brief Nothing: the kernel stays inside, the output is `kernel - 1` positions shorter. */
    None,
    /** @brief Zeros: `kernel - 1` positions in all, so that a stride of 1 keeps the length. */
    Zero,
    /** @brief The other end of the input (a ring, e.g. a lidar in azimuth); a stride of 1 keeps the length. */
    Circular,
};

/** @brief Positions a padding adds before the first position of the input; `kernel` is at least 1. */
inline std::size_t ConvPaddingBefore(std::size_t kernel, ConvPadding padding) noexcept
{
    return padding == ConvPadding::None ? 0 : (kernel - 1) / 2;
}

/** @brief Positions a padding adds after the last position of the input; `kernel` is at least 1. */
inline std::size_t ConvPaddingAfter(std::size_t kernel, ConvPadding padding) noexcept
{
    return padding == ConvPadding::None ? 0 : kernel - 1 - ConvPaddingBefore(kernel, padding);
}

/**
 * @brief Output positions of a convolution along one axis of `length` positions.
 * @details `kernel` and `stride` are positive and `kernel <= length`.
 */
inline std::size_t ConvOutputLength(std::size_t length, std::size_t kernel, std::size_t stride,
    ConvPadding padding) noexcept
{
    std::size_t const padded = length + ConvPaddingBefore(kernel, padding) + ConvPaddingAfter(kernel, padding);
    return (padded - kernel) / stride + 1;
}

namespace detail {

/** @brief `left * right`, refused when it does not fit: the sizes of a block are read from a file. */
inline std::size_t CheckedProduct(std::size_t left, std::size_t right)
{
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left)
    {
        throw std::invalid_argument("PPOKit graph: the sizes of a block overflow");
    }
    return left * right;
}

/** @brief `target[p] += scale * source[p * stride]`: one kernel weight applied to every output position. */
inline void AddStrided(float* target, float const* source, float scale, std::size_t count, std::size_t stride) noexcept
{
    if (stride == 1)
    {
        // Contiguous and independent: the loop a compiler vectorizes.
        for (std::size_t position = 0; position < count; ++position)
        {
            target[position] += scale * source[position];
        }
        return;
    }
    for (std::size_t position = 0; position < count; ++position)
    {
        target[position] += scale * source[position * stride];
    }
}

/** @brief `target[p * stride] += scale * source[p]`: the gradient of AddStrided in its source. */
inline void ScatterStrided(float* target, float const* source, float scale, std::size_t count,
    std::size_t stride) noexcept
{
    if (stride == 1)
    {
        for (std::size_t position = 0; position < count; ++position)
        {
            target[position] += scale * source[position];
        }
        return;
    }
    for (std::size_t position = 0; position < count; ++position)
    {
        target[position * stride] += scale * source[position];
    }
}

/** @brief Sum of `left[p] * right[p * stride]`, its terms added in position order. */
inline float DotStrided(float const* left, float const* right, std::size_t count, std::size_t stride) noexcept
{
    float sum = 0.F;
    for (std::size_t position = 0; position < count; ++position)
    {
        sum += left[position] * right[position * stride];
    }
    return sum;
}

/**
 * @brief Copies a line of `length` values between its padding: `before` values, the line, `after` values.
 * @details The borders are zeros, or the other end of the line for a circular padding
 * (`before` and `after` are then at most `length`).
 */
inline void PadLine(float const* line, std::size_t length, std::size_t before, std::size_t after, ConvPadding padding,
    float* padded) noexcept
{
    std::copy(line, line + length, padded + before);
    if (padding == ConvPadding::Circular)
    {
        std::copy(line + length - before, line + length, padded);
        std::copy(line, line + after, padded + before + length);
        return;
    }
    std::fill(padded, padded + before, 0.F);
    std::fill(padded + before + length, padded + before + length + after, 0.F);
}

/**
 * @brief Gradient of PadLine: writes the gradient of the line from that of its padded copy.
 * @details A circular border is a second reading of a value of the line: its gradient is added.
 */
inline void UnpadLine(float const* paddedGradient, std::size_t length, std::size_t before, std::size_t after,
    ConvPadding padding, float* lineGradient) noexcept
{
    std::copy(paddedGradient + before, paddedGradient + before + length, lineGradient);
    if (padding != ConvPadding::Circular)
    {
        return;
    }
    for (std::size_t index = 0; index < before; ++index)
    {
        lineGradient[length - before + index] += paddedGradient[index];
    }
    for (std::size_t index = 0; index < after; ++index)
    {
        lineGradient[index] += paddedGradient[before + length + index];
    }
}

} // namespace detail

/**
 * @brief Convolution along a line: y[f][p] = activation(b[f] + sum_c sum_k W[f][c][k] x[c][p * stride + k]).
 * @details The input holds its channels one after the other, `[channels x length]`, e.g. the
 * ranges of a lidar, then their kinds; the output holds its filters one after the other,
 * `[filters x output length]`, so that a convolution reads the output of another with
 * `channels` equal to its `filters`. x is the input between its padding (ConvPadding).
 *
 * The borders are handled once per row, by copying it between its padding: the loops of
 * the sums then run over contiguous positions without a test. Every sum adds its terms
 * channel after channel, then kernel position after kernel position.
 */
class Conv1d final
{
public:
    Conv1d(std::size_t channels, std::size_t length, std::size_t filters, std::size_t kernel, std::size_t stride,
        ConvPadding padding, Activation activation)
        : channels_(channels), length_(length), filters_(filters), kernel_(kernel), stride_(stride), padding_(padding),
          activation_(activation)
    {
        if (channels == 0 || length == 0 || filters == 0 || kernel == 0 || stride == 0)
        {
            throw std::invalid_argument("PPOKit conv1d: sizes must be positive");
        }
        if (kernel > length)
        {
            throw std::invalid_argument("PPOKit conv1d: a kernel of " + std::to_string(kernel)
                + " is longer than the " + std::to_string(length) + " position(s) of each channel");
        }
        before_ = ConvPaddingBefore(kernel, padding);
        paddedLength_ = length + before_ + ConvPaddingAfter(kernel, padding);
        outputLength_ = ConvOutputLength(length, kernel, stride, padding);
        weights_ = Parameter(detail::CheckedProduct(detail::CheckedProduct(filters, channels), kernel));
        biases_ = Parameter(filters);
        paddedGradient_.assign(detail::CheckedProduct(channels, paddedLength_), 0.F);
        delta_.assign(detail::CheckedProduct(filters, outputLength_), 0.F);
        Reserve(1);
    }

    /** @brief Weights and biases uniform in +/- 1 / sqrt(channels x kernel), the fan-in rule of Dense. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        float const bound = 1.F / std::sqrt(static_cast<float>(channels_ * kernel_));
        std::uniform_real_distribution<float> uniform(-bound, bound);
        for (float& weight : weights_.value)
        {
            weight = uniform(rng);
        }
        for (float& bias : biases_.value)
        {
            bias = uniform(rng);
        }
    }

    /** @brief Values of one input row: channels x length. */
    std::size_t Inputs() const noexcept { return channels_ * length_; }
    /** @brief Values of one output row: filters x output length. */
    std::size_t Outputs() const noexcept { return filters_ * outputLength_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        padded_.assign(rows * channels_ * paddedLength_, 0.F);
        preActivation_.assign(rows * Outputs(), 0.F);
        output_.assign(rows * Outputs(), 0.F);
        inputGradient_.assign(rows * Inputs(), 0.F);
    }

    /**
     * @brief Forward pass on `rows` input rows `[channels x length]`, one after the other.
     * @return [reserved rows x filters x output length]; the first `rows` rows are those of this pass.
     */
    std::vector<float> const& Forward(float const* input, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        rows_ = rows;
        for (std::size_t row = 0; row < rows; ++row)
        {
            ForwardRow(input + row * Inputs(), &padded_[row * channels_ * paddedLength_],
                &preActivation_[row * Outputs()], &output_[row * Outputs()]);
        }
        return output_;
    }

    /**
     * @brief Backward pass of the last Forward: accumulates parameter gradients row after row.
     * @param outputGradient One gradient row per row of the last Forward.
     * @return d input, [reserved rows x channels x length].
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        for (std::size_t row = 0; row < rows_; ++row)
        {
            BackwardRow(&padded_[row * channels_ * paddedLength_], &preActivation_[row * Outputs()],
                &output_[row * Outputs()], outputGradient + row * Outputs(), &inputGradient_[row * Inputs()]);
        }
        return inputGradient_;
    }

    Parameter& Weights() noexcept { return weights_; }
    Parameter& Biases() noexcept { return biases_; }

private:
    /** @brief Pads one row, then convolves it: every filter starts from its bias and adds one weight at a time. */
    void ForwardRow(float const* input, float* padded, float* preActivation, float* output) const noexcept
    {
        std::size_t const after = paddedLength_ - before_ - length_;
        for (std::size_t channel = 0; channel < channels_; ++channel)
        {
            detail::PadLine(input + channel * length_, length_, before_, after, padding_,
                padded + channel * paddedLength_);
        }
        for (std::size_t filter = 0; filter < filters_; ++filter)
        {
            float* const sums = preActivation + filter * outputLength_;
            std::fill(sums, sums + outputLength_, biases_.value[filter]);
            for (std::size_t channel = 0; channel < channels_; ++channel)
            {
                float const* const line = padded + channel * paddedLength_;
                float const* const weights = &weights_.value[(filter * channels_ + channel) * kernel_];
                for (std::size_t tap = 0; tap < kernel_; ++tap)
                {
                    detail::AddStrided(sums, line + tap, weights[tap], outputLength_, stride_);
                }
            }
        }
        for (std::size_t index = 0; index < Outputs(); ++index)
        {
            output[index] = Activate(activation_, preActivation[index]);
        }
    }

    /**
     * @brief Gradient of one row: accumulates dW and db, writes d input (overwritten).
     * @param padded The row between its padding, as ForwardRow left it.
     */
    void BackwardRow(float const* padded, float const* preActivation, float const* output,
        float const* outputGradient, float* inputGradient) noexcept
    {
        for (std::size_t index = 0; index < Outputs(); ++index)
        {
            delta_[index] = outputGradient[index] * ActivationSlope(activation_, preActivation[index], output[index]);
        }
        std::fill(paddedGradient_.begin(), paddedGradient_.end(), 0.F);
        for (std::size_t filter = 0; filter < filters_; ++filter)
        {
            float const* const delta = &delta_[filter * outputLength_];
            float biasGradient = 0.F;
            for (std::size_t position = 0; position < outputLength_; ++position)
            {
                biasGradient += delta[position];
            }
            biases_.gradient[filter] += biasGradient;
            for (std::size_t channel = 0; channel < channels_; ++channel)
            {
                float const* const line = padded + channel * paddedLength_;
                float* const lineGradient = &paddedGradient_[channel * paddedLength_];
                std::size_t const first = (filter * channels_ + channel) * kernel_;
                for (std::size_t tap = 0; tap < kernel_; ++tap)
                {
                    weights_.gradient[first + tap] += detail::DotStrided(delta, line + tap, outputLength_, stride_);
                    detail::ScatterStrided(lineGradient + tap, delta, weights_.value[first + tap], outputLength_,
                        stride_);
                }
            }
        }
        std::size_t const after = paddedLength_ - before_ - length_;
        for (std::size_t channel = 0; channel < channels_; ++channel)
        {
            detail::UnpadLine(&paddedGradient_[channel * paddedLength_], length_, before_, after, padding_,
                inputGradient + channel * length_);
        }
    }

    std::size_t channels_;
    std::size_t length_;
    std::size_t filters_;
    std::size_t kernel_;
    std::size_t stride_;
    ConvPadding padding_;
    Activation activation_;
    /** @brief Padding before the first position, padded length and output length of one channel. */
    std::size_t before_ = 0;
    std::size_t paddedLength_ = 0;
    std::size_t outputLength_ = 0;
    /** @brief [filters x channels x kernel] and [filters]. */
    Parameter weights_;
    Parameter biases_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    /** @brief The rows of the last Forward between their padding, [rows x channels x padded length]. */
    std::vector<float> padded_;
    std::vector<float> preActivation_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    /** @brief Scratch of BackwardRow: d pre-activation and d padded row, of one row. */
    std::vector<float> delta_;
    std::vector<float> paddedGradient_;
};

/** @brief What a convolution over a grid reads beyond its four sides. */
enum class GridPadding : std::uint8_t
{
    /** @brief Nothing: the kernel stays inside, the output loses `kernel - 1` rows and columns. */
    None,
    /** @brief Zeros on the four sides: a stride of 1 keeps the height and the width. */
    Zero,
    /**
     * @brief The columns form a ring (e.g. the azimuth of a lidar) and the rows are padded
     *        with zeros (its elevation layers); a stride of 1 keeps the height and the width.
     */
    CircularWidth,
};

/** @brief Padding of a grid along its height, above and below its rows. */
inline ConvPadding VerticalPadding(GridPadding padding) noexcept
{
    return padding == GridPadding::None ? ConvPadding::None : ConvPadding::Zero;
}

/** @brief Padding of a grid along its width, before and after its columns. */
inline ConvPadding HorizontalPadding(GridPadding padding) noexcept
{
    switch (padding)
    {
    case GridPadding::Zero:
        return ConvPadding::Zero;
    case GridPadding::CircularWidth:
        return ConvPadding::Circular;
    case GridPadding::None:
        break;
    }
    return ConvPadding::None;
}

/**
 * @brief Convolution over a grid:
 *        y[f][i][j] = activation(b[f] + sum_c sum_u sum_v W[f][c][u][v] x[c][i * stride + u][j * stride + v]).
 * @details The input holds its channels one after the other, each one row after row,
 * `[channels x height x width]`, e.g. the ranges of a lidar by elevation layer (rows) and
 * azimuth (columns); the output holds its filters the same way, `[filters x output height
 * x output width]`, so that a convolution reads the output of another with `channels`
 * equal to its `filters`. The kernel is square; x is the input between its padding
 * (GridPadding).
 *
 * As for Conv1d, the borders are handled once per row of the batch, by copying it between
 * its padding, and every sum adds its terms channel after channel, kernel row after kernel
 * row, kernel column after kernel column.
 */
class Conv2d final
{
public:
    Conv2d(std::size_t channels, std::size_t height, std::size_t width, std::size_t filters, std::size_t kernel,
        std::size_t stride, GridPadding padding, Activation activation)
        : channels_(channels), height_(height), width_(width), filters_(filters), kernel_(kernel), stride_(stride),
          horizontal_(HorizontalPadding(padding)), activation_(activation)
    {
        if (channels == 0 || height == 0 || width == 0 || filters == 0 || kernel == 0 || stride == 0)
        {
            throw std::invalid_argument("PPOKit conv2d: sizes must be positive");
        }
        if (kernel > height || kernel > width)
        {
            throw std::invalid_argument("PPOKit conv2d: a kernel of " + std::to_string(kernel) + " x "
                + std::to_string(kernel) + " is larger than the grid of " + std::to_string(height) + " row(s) x "
                + std::to_string(width) + " column(s) of each channel");
        }
        ConvPadding const vertical = VerticalPadding(padding);
        top_ = ConvPaddingBefore(kernel, vertical);
        left_ = ConvPaddingBefore(kernel, horizontal_);
        right_ = ConvPaddingAfter(kernel, horizontal_);
        paddedHeight_ = height + top_ + ConvPaddingAfter(kernel, vertical);
        paddedWidth_ = width + left_ + right_;
        outputHeight_ = ConvOutputLength(height, kernel, stride, vertical);
        outputWidth_ = ConvOutputLength(width, kernel, stride, horizontal_);
        inputs_ = detail::CheckedProduct(detail::CheckedProduct(channels, height), width);
        paddedSize_ = detail::CheckedProduct(detail::CheckedProduct(channels, paddedHeight_), paddedWidth_);
        outputs_ = detail::CheckedProduct(detail::CheckedProduct(filters, outputHeight_), outputWidth_);
        weights_ = Parameter(
            detail::CheckedProduct(detail::CheckedProduct(filters, channels), detail::CheckedProduct(kernel, kernel)));
        biases_ = Parameter(filters);
        paddedGradient_.assign(paddedSize_, 0.F);
        delta_.assign(outputs_, 0.F);
        Reserve(1);
    }

    /** @brief Weights and biases uniform in +/- 1 / sqrt(channels x kernel x kernel), the fan-in rule of Dense. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        float const bound = 1.F / std::sqrt(static_cast<float>(channels_ * kernel_ * kernel_));
        std::uniform_real_distribution<float> uniform(-bound, bound);
        for (float& weight : weights_.value)
        {
            weight = uniform(rng);
        }
        for (float& bias : biases_.value)
        {
            bias = uniform(rng);
        }
    }

    /** @brief Values of one input row: channels x height x width. */
    std::size_t Inputs() const noexcept { return inputs_; }
    /** @brief Values of one output row: filters x output height x output width. */
    std::size_t Outputs() const noexcept { return outputs_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        // The rows above and below the grids stay zero: only the grids are written afterwards.
        padded_.assign(rows * paddedSize_, 0.F);
        preActivation_.assign(rows * outputs_, 0.F);
        output_.assign(rows * outputs_, 0.F);
        inputGradient_.assign(rows * inputs_, 0.F);
    }

    /**
     * @brief Forward pass on `rows` input rows `[channels x height x width]`, one after the other.
     * @return [reserved rows x filters x output height x output width]; the first `rows` rows are those of this pass.
     */
    std::vector<float> const& Forward(float const* input, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        rows_ = rows;
        for (std::size_t row = 0; row < rows; ++row)
        {
            ForwardRow(input + row * inputs_, &padded_[row * paddedSize_], &preActivation_[row * outputs_],
                &output_[row * outputs_]);
        }
        return output_;
    }

    /**
     * @brief Backward pass of the last Forward: accumulates parameter gradients row after row.
     * @param outputGradient One gradient row per row of the last Forward.
     * @return d input, [reserved rows x channels x height x width].
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        for (std::size_t row = 0; row < rows_; ++row)
        {
            BackwardRow(&padded_[row * paddedSize_], &preActivation_[row * outputs_], &output_[row * outputs_],
                outputGradient + row * outputs_, &inputGradient_[row * inputs_]);
        }
        return inputGradient_;
    }

    Parameter& Weights() noexcept { return weights_; }
    Parameter& Biases() noexcept { return biases_; }

private:
    /** @brief Pads the grids of one row, then convolves them: every filter starts from its bias and adds one weight at a time. */
    void ForwardRow(float const* input, float* padded, float* preActivation, float* output) const noexcept
    {
        for (std::size_t channel = 0; channel < channels_; ++channel)
        {
            for (std::size_t line = 0; line < height_; ++line)
            {
                detail::PadLine(input + (channel * height_ + line) * width_, width_, left_, right_, horizontal_,
                    padded + (channel * paddedHeight_ + top_ + line) * paddedWidth_);
            }
        }
        std::size_t const outputArea = outputHeight_ * outputWidth_;
        for (std::size_t filter = 0; filter < filters_; ++filter)
        {
            float* const sums = preActivation + filter * outputArea;
            std::fill(sums, sums + outputArea, biases_.value[filter]);
            for (std::size_t channel = 0; channel < channels_; ++channel)
            {
                float const* const grid = padded + channel * paddedHeight_ * paddedWidth_;
                float const* const weights = &weights_.value[(filter * channels_ + channel) * kernel_ * kernel_];
                for (std::size_t tap = 0; tap < kernel_ * kernel_; ++tap)
                {
                    float const* const first = grid + (tap / kernel_) * paddedWidth_ + tap % kernel_;
                    for (std::size_t line = 0; line < outputHeight_; ++line)
                    {
                        detail::AddStrided(sums + line * outputWidth_, first + line * stride_ * paddedWidth_,
                            weights[tap], outputWidth_, stride_);
                    }
                }
            }
        }
        for (std::size_t index = 0; index < outputs_; ++index)
        {
            output[index] = Activate(activation_, preActivation[index]);
        }
    }

    /**
     * @brief Gradient of one row: accumulates dW and db, writes d input (overwritten).
     * @param padded The grids of the row between their padding, as ForwardRow left them.
     */
    void BackwardRow(float const* padded, float const* preActivation, float const* output,
        float const* outputGradient, float* inputGradient) noexcept
    {
        for (std::size_t index = 0; index < outputs_; ++index)
        {
            delta_[index] = outputGradient[index] * ActivationSlope(activation_, preActivation[index], output[index]);
        }
        std::fill(paddedGradient_.begin(), paddedGradient_.end(), 0.F);
        std::size_t const outputArea = outputHeight_ * outputWidth_;
        for (std::size_t filter = 0; filter < filters_; ++filter)
        {
            float const* const delta = &delta_[filter * outputArea];
            float biasGradient = 0.F;
            for (std::size_t position = 0; position < outputArea; ++position)
            {
                biasGradient += delta[position];
            }
            biases_.gradient[filter] += biasGradient;
            for (std::size_t channel = 0; channel < channels_; ++channel)
            {
                std::size_t const gridOffset = channel * paddedHeight_ * paddedWidth_;
                std::size_t const firstWeight = (filter * channels_ + channel) * kernel_ * kernel_;
                for (std::size_t tap = 0; tap < kernel_ * kernel_; ++tap)
                {
                    std::size_t const first = gridOffset + (tap / kernel_) * paddedWidth_ + tap % kernel_;
                    float const weight = weights_.value[firstWeight + tap];
                    float weightGradient = 0.F;
                    for (std::size_t line = 0; line < outputHeight_; ++line)
                    {
                        std::size_t const read = first + line * stride_ * paddedWidth_;
                        float const* const lineDelta = delta + line * outputWidth_;
                        weightGradient += detail::DotStrided(lineDelta, padded + read, outputWidth_, stride_);
                        detail::ScatterStrided(&paddedGradient_[read], lineDelta, weight, outputWidth_, stride_);
                    }
                    weights_.gradient[firstWeight + tap] += weightGradient;
                }
            }
        }
        // The gradient of the zero rows above and below a grid is dropped; circular columns add theirs.
        for (std::size_t channel = 0; channel < channels_; ++channel)
        {
            for (std::size_t line = 0; line < height_; ++line)
            {
                detail::UnpadLine(&paddedGradient_[(channel * paddedHeight_ + top_ + line) * paddedWidth_], width_,
                    left_, right_, horizontal_, inputGradient + (channel * height_ + line) * width_);
            }
        }
    }

    std::size_t channels_;
    std::size_t height_;
    std::size_t width_;
    std::size_t filters_;
    std::size_t kernel_;
    std::size_t stride_;
    /** @brief Padding along the width; the padding along the height is zeros or nothing (`top_`). */
    ConvPadding horizontal_;
    Activation activation_;
    /** @brief Rows above a grid, columns before and after it, and its padded size. */
    std::size_t top_ = 0;
    std::size_t left_ = 0;
    std::size_t right_ = 0;
    std::size_t paddedHeight_ = 0;
    std::size_t paddedWidth_ = 0;
    std::size_t outputHeight_ = 0;
    std::size_t outputWidth_ = 0;
    /** @brief Values of one row: its input, its padded grids and its output. */
    std::size_t inputs_ = 0;
    std::size_t paddedSize_ = 0;
    std::size_t outputs_ = 0;
    /** @brief [filters x channels x kernel x kernel] and [filters]. */
    Parameter weights_;
    Parameter biases_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    /** @brief The grids of the last Forward between their padding, [rows x channels x padded height x padded width]. */
    std::vector<float> padded_;
    std::vector<float> preActivation_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    /** @brief Scratch of BackwardRow: d pre-activation and d padded grids, of one row. */
    std::vector<float> delta_;
    std::vector<float> paddedGradient_;
};

/**
 * @brief Gated recurrent unit: a block with a memory of `width` values, its state h.
 * @details One row computes the next state from an input x and the state h it starts from:
 *
 * @code
 * r  = sigmoid(Wxr x + bxr + Whr h + bhr)        reset gate
 * z  = sigmoid(Wxz x + bxz + Whz h + bhz)        update gate
 * n  = tanh(Wxn x + bxn + r * (Whn h + bhn))     candidate
 * h' = (1 - z) * n + z * h                       next state, the output of the row
 * @endcode
 *
 * (the convention of PyTorch's GRU). Input weights are `[3 x width x inputs]`, state weights
 * `[3 x width x width]`, biases `[3 x width]`, the three gates in the order r, z, n. The
 * state is not a parameter: the caller gives it (Forward's `states`) and reads the output.
 *
 * Sequences: a row either starts from a state the caller gives, taken as a constant, or
 * continues the row before it, whose output is then its state. Rows that continue one
 * another are the consecutive steps of one sequence: Backward sends the gradient of a row
 * back through the rows before it, up to the row that started the sequence (backpropagation
 * through time, truncated there). The batch rule of the other blocks therefore holds between
 * sequences and not between the rows of one: several sequences in a pass compute what they
 * compute one sequence at a time, bit for bit; the rows of a sequence depend on one another.
 * Parameter gradients accumulate sequence after sequence, each from its last row to its first.
 */
class Gru final
{
public:
    Gru(std::size_t inputs, std::size_t width)
        : inputs_(inputs), width_(width),
          inputWeights_(detail::CheckedProduct(detail::CheckedProduct(GateCount, width), inputs)),
          stateWeights_(detail::CheckedProduct(detail::CheckedProduct(GateCount, width), width)),
          inputBiases_(detail::CheckedProduct(GateCount, width)), stateBiases_(detail::CheckedProduct(GateCount, width)),
          total_(width), dReset_(width), dUpdate_(width), dCandidate_(width), dStateCandidate_(width), carried_(width)
    {
        if (inputs == 0 || width == 0)
        {
            throw std::invalid_argument("PPOKit gru: sizes must be positive");
        }
        Reserve(1);
    }

    /** @brief Every weight and bias uniform in +/- 1 / sqrt(width), as PyTorch initializes a GRU. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        float const bound = 1.F / std::sqrt(static_cast<float>(width_));
        std::uniform_real_distribution<float> uniform(-bound, bound);
        for (Parameter* const parameter : {&inputWeights_, &stateWeights_, &inputBiases_, &stateBiases_})
        {
            for (float& value : parameter->value)
            {
                value = uniform(rng);
            }
        }
    }

    std::size_t Inputs() const noexcept { return inputs_; }
    /** @brief Values of the state, which is also the output of a row. */
    std::size_t Width() const noexcept { return width_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        previous_.assign(rows * width_, 0.F);
        reset_.assign(rows * width_, 0.F);
        update_.assign(rows * width_, 0.F);
        candidate_.assign(rows * width_, 0.F);
        stateCandidate_.assign(rows * width_, 0.F);
        output_.assign(rows * width_, 0.F);
        inputGradient_.assign(rows * inputs_, 0.F);
        continues_.assign(rows, 0);
    }

    /**
     * @brief Forward pass on `rows` input rows; `input` must stay valid until Backward.
     * @param states One pointer per row, or null. A row with a pointer starts from the `width`
     *        values found `stateOffset` values after it; a row with a null pointer continues
     *        the row before it. With `states` null every row starts from the zero state.
     * @param stateOffset Place of this block's state in the states the pointers lead to.
     * @return The next state of every row, [reserved rows x width]; the first `rows` rows are
     *         those of this pass.
     * @throws std::invalid_argument when the first row continues a row that does not exist.
     */
    std::vector<float> const& Forward(float const* input, float const* const* states, std::size_t stateOffset,
        std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        if (states != nullptr && states[0] == nullptr)
        {
            throw std::invalid_argument("PPOKit gru: the first row of a pass must start from a state");
        }
        lastInput_ = input;
        rows_ = rows;
        for (std::size_t row = 0; row < rows; ++row)
        {
            float* const previous = &previous_[row * width_];
            bool const continues = states != nullptr && states[row] == nullptr;
            continues_[row] = continues ? 1 : 0;
            if (continues)
            {
                std::copy_n(&output_[(row - 1) * width_], width_, previous);
            }
            else if (states != nullptr)
            {
                std::copy_n(states[row] + stateOffset, width_, previous);
            }
            else
            {
                std::fill_n(previous, width_, 0.F);
            }
            ForwardRow(input + row * inputs_, row);
        }
        return output_;
    }

    /**
     * @brief Backward pass of the last Forward, through time inside each sequence.
     * @param outputGradient One gradient row per row of the last Forward.
     * @return d input, [reserved rows x inputs]. The state a sequence started from is a
     *         constant: it receives no gradient.
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        std::size_t first = 0;
        while (first < rows_)
        {
            std::size_t last = first + 1;
            while (last < rows_ && continues_[last] != 0)
            {
                ++last;
            }
            BackwardSequence(outputGradient, first, last);
            first = last;
        }
        return inputGradient_;
    }

    /** @brief [3 x width x inputs]: the rows of the reset gate, then the update gate, then the candidate. */
    Parameter& InputWeights() noexcept { return inputWeights_; }
    /** @brief [3 x width x width], in the same gate order. */
    Parameter& StateWeights() noexcept { return stateWeights_; }
    /** @brief [3 x width]: the biases added to the input terms. */
    Parameter& InputBiases() noexcept { return inputBiases_; }
    /** @brief [3 x width]: the biases added to the state terms. */
    Parameter& StateBiases() noexcept { return stateBiases_; }

private:
    /** @brief The reset gate, the update gate and the candidate. */
    static constexpr std::size_t GateCount = 3;

    static float Sigmoid(float x) noexcept { return 1.F / (1.F + std::exp(-x)); }

    /** @brief b + W x for output `out` of a tensor of `width` inputs: bias first, then the terms in input order. */
    static float Affine(Parameter const& weights, Parameter const& biases, std::size_t out, float const* values,
        std::size_t width) noexcept
    {
        float sum = biases.value[out];
        float const* const row = &weights.value[out * width];
        for (std::size_t in = 0; in < width; ++in)
        {
            sum += row[in] * values[in];
        }
        return sum;
    }

    /** @brief The gates and the next state of one row, from its input and the state stored in previous_. */
    void ForwardRow(float const* input, std::size_t row) noexcept
    {
        float const* const previous = &previous_[row * width_];
        for (std::size_t unit = 0; unit < width_; ++unit)
        {
            std::size_t const at = row * width_ + unit;
            float const reset = Sigmoid(Affine(inputWeights_, inputBiases_, unit, input, inputs_)
                + Affine(stateWeights_, stateBiases_, unit, previous, width_));
            float const update = Sigmoid(Affine(inputWeights_, inputBiases_, width_ + unit, input, inputs_)
                + Affine(stateWeights_, stateBiases_, width_ + unit, previous, width_));
            float const stateCandidate = Affine(stateWeights_, stateBiases_, 2 * width_ + unit, previous, width_);
            float const candidate =
                std::tanh(Affine(inputWeights_, inputBiases_, 2 * width_ + unit, input, inputs_) + reset * stateCandidate);
            reset_[at] = reset;
            update_[at] = update;
            stateCandidate_[at] = stateCandidate;
            candidate_[at] = candidate;
            output_[at] = (1.F - update) * candidate + update * previous[unit];
        }
    }

    /** @brief Backward pass of the rows `first .. last` of one sequence, from its last row to its first. */
    void BackwardSequence(float const* outputGradient, std::size_t first, std::size_t last) noexcept
    {
        std::fill(carried_.begin(), carried_.end(), 0.F);
        for (std::size_t row = last; row-- > first;)
        {
            // The state of a row is the output of the row before it: its gradient adds to that output's.
            for (std::size_t unit = 0; unit < width_; ++unit)
            {
                total_[unit] = outputGradient[row * width_ + unit] + carried_[unit];
            }
            BackwardRow(row);
        }
    }

    /**
     * @brief Backward pass of one row from total_, the gradient of its next state: accumulates
     *        the parameter gradients, writes d input, and leaves in carried_ the gradient of
     *        the state the row started from.
     */
    void BackwardRow(std::size_t row) noexcept
    {
        float const* const input = lastInput_ + row * inputs_;
        float const* const previous = &previous_[row * width_];
        for (std::size_t unit = 0; unit < width_; ++unit)
        {
            std::size_t const at = row * width_ + unit;
            float const reset = reset_[at];
            float const update = update_[at];
            float const candidate = candidate_[at];
            // h' = (1 - z) n + z h, n = tanh(a), a = ... + r q, q the state term of the candidate.
            float const dCandidate = total_[unit] * (1.F - update) * (1.F - candidate * candidate);
            dCandidate_[unit] = dCandidate;
            dStateCandidate_[unit] = dCandidate * reset;
            dReset_[unit] = dCandidate * stateCandidate_[at] * reset * (1.F - reset);
            dUpdate_[unit] = total_[unit] * (previous[unit] - candidate) * update * (1.F - update);
            carried_[unit] = total_[unit] * update;
        }
        AccumulateGate(dReset_.data(), dReset_.data(), 0, input, previous);
        AccumulateGate(dUpdate_.data(), dUpdate_.data(), width_, input, previous);
        AccumulateGate(dCandidate_.data(), dStateCandidate_.data(), 2 * width_, input, previous);
        float* const inputGradient = &inputGradient_[row * inputs_];
        std::fill_n(inputGradient, inputs_, 0.F);
        SendBack(inputWeights_, inputs_, dCandidate_.data(), inputGradient);
        SendBack(stateWeights_, width_, dStateCandidate_.data(), carried_.data());
    }

    /**
     * @brief Parameter gradients of one gate for the current row.
     * @param inputDelta Gradient of the gate's input term, one value per unit.
     * @param stateDelta Gradient of its state term (the same, except for the candidate).
     * @param offset First output of the gate in the tensors: 0, width or 2 x width.
     */
    void AccumulateGate(float const* inputDelta, float const* stateDelta, std::size_t offset, float const* input,
        float const* previous) noexcept
    {
        for (std::size_t unit = 0; unit < width_; ++unit)
        {
            std::size_t const out = offset + unit;
            inputBiases_.gradient[out] += inputDelta[unit];
            stateBiases_.gradient[out] += stateDelta[unit];
            float* const inputRow = &inputWeights_.gradient[out * inputs_];
            for (std::size_t in = 0; in < inputs_; ++in)
            {
                inputRow[in] += inputDelta[unit] * input[in];
            }
            float* const stateRow = &stateWeights_.gradient[out * width_];
            for (std::size_t in = 0; in < width_; ++in)
            {
                stateRow[in] += stateDelta[unit] * previous[in];
            }
        }
    }

    /**
     * @brief Adds to `gradient` (`width` values) what the three gates send back through
     *        `weights`: the input weights for d input, the state weights for d state.
     * @param candidateDelta Gradient of the candidate's term read through `weights`.
     */
    void SendBack(Parameter const& weights, std::size_t width, float const* candidateDelta,
        float* gradient) const noexcept
    {
        float const* const deltas[GateCount] = {dReset_.data(), dUpdate_.data(), candidateDelta};
        for (std::size_t gate = 0; gate < GateCount; ++gate)
        {
            for (std::size_t unit = 0; unit < width_; ++unit)
            {
                float const delta = deltas[gate][unit];
                float const* const row = &weights.value[(gate * width_ + unit) * width];
                for (std::size_t in = 0; in < width; ++in)
                {
                    gradient[in] += row[in] * delta;
                }
            }
        }
    }

    std::size_t inputs_;
    std::size_t width_;
    Parameter inputWeights_;
    Parameter stateWeights_;
    Parameter inputBiases_;
    Parameter stateBiases_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    float const* lastInput_ = nullptr;
    /** @brief Per row of the last Forward: the state it started from, its gates and its next state. */
    std::vector<float> previous_;
    std::vector<float> reset_;
    std::vector<float> update_;
    std::vector<float> candidate_;
    /** @brief Whn h + bhn of each row: the state term of the candidate, before the reset gate. */
    std::vector<float> stateCandidate_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    /** @brief 1 for a row that continued the row before it. */
    std::vector<std::uint8_t> continues_;
    /** @brief Scratch of BackwardRow, one value per unit: d next state and d of each gate term. */
    std::vector<float> total_;
    std::vector<float> dReset_;
    std::vector<float> dUpdate_;
    std::vector<float> dCandidate_;
    std::vector<float> dStateCandidate_;
    /** @brief Gradient of the state the row being differentiated started from, for the row before it. */
    std::vector<float> carried_;
};

} // namespace ppokit::graph
