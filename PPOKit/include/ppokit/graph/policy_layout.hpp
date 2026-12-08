/**
 * @file PPOKit/include/ppokit/graph/policy_layout.hpp
 * @brief Where graph inputs and outputs live in the flat observation and action vectors.
 * @details Tasks exchange flat observation and action arrays (the layout of task.json).
 * A PolicyLayout tells a graph learner which slice of the observation feeds each graph
 * input, and which action components each head produces (heads::ActionHeads).
 * ppokit::schema::MakePolicyLayout derives it from task.json and graph.json.
 */
#pragma once

#include "ppokit/graph/graph.hpp"
#include "ppokit/heads/action_distribution.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::graph {

/** @brief Slice of the observation bound to one graph input. */
struct InputSlice final
{
    /** @brief First value of the slice in the observation vector. */
    std::size_t offset = 0;
    graph::Shape shape;
    /** @brief For a set: feature that holds the presence flag of each entity (> 0.5 means present). */
    std::optional<std::size_t> maskFeature;
};

/** @brief State in which an action component is active (ppokit/heads/action_distribution.hpp). */
using ComponentActivity = heads::ComponentActivity;

/** @brief A critic block that uses the parameters of an actor block (network.json "share"). */
struct SharedBlock final
{
    std::string critic;
    std::string actor;
};

/** @brief Inputs of both networks and the action components of the actor heads. */
struct PolicyLayout final
{
    /** @brief Actor inputs, in graph input order. */
    std::vector<InputSlice> actorInputs;
    /** @brief Critic inputs, in graph input order, read from the same observation. */
    std::vector<InputSlice> criticInputs;
    /**
     * @brief Action component of each output of the actor heads: the Gaussian head, then
     *        the Bernoulli head, then the categorical head, with their activities and masks.
     */
    heads::ActionHeads heads;
    /** @brief Critic blocks trained with the actor blocks whose parameters they share. */
    std::vector<SharedBlock> sharedBlocks;
};

/**
 * @brief Turns an observation vector into the input signals of a graph.
 * @details Vector inputs point straight into the observation; set inputs also get a
 * presence mask read from their mask feature. The observation must outlive the Forward and
 * Backward calls that use it. BindRows does the same for a batch: it copies the slices of
 * every observation, row after row, into buffers of the binder. Buffers are allocated at
 * construction and by Reserve: Bind and BindRows never allocate.
 */
class InputBinder final
{
public:
    /**
     * @param slices Graph inputs, in graph order.
     * @param observationSize Size of the observation the slices refer to.
     * @throws std::invalid_argument for a slice outside the observation or a set without mask.
     */
    InputBinder(std::vector<InputSlice> slices, std::size_t observationSize) : slices_(std::move(slices))
    {
        for (std::size_t input = 0; input < slices_.size(); ++input)
        {
            InputSlice const& slice = slices_[input];
            std::string const name = "PPOKit input binder: input " + std::to_string(input + 1);
            if (slice.offset > observationSize || slice.shape.Size() > observationSize - slice.offset)
            {
                throw std::invalid_argument(name + " ends past the observation");
            }
            bool const isSet = slice.shape.kind == SignalKind::Set;
            if (isSet && (!slice.maskFeature || *slice.maskFeature >= slice.shape.width))
            {
                throw std::invalid_argument(name + " is a set without a valid mask feature");
            }
        }
        values_.resize(slices_.size());
        masks_.resize(slices_.size());
        signals_.resize(slices_.size());
        Reserve(1);
    }

    std::vector<InputSlice> const& Slices() const noexcept { return slices_; }

    /** @brief Storage for BindRows of up to `rows` observations (one after construction). */
    void Reserve(std::size_t rows)
    {
        if (rows == 0)
        {
            throw std::invalid_argument("PPOKit input binder: at least one row must be reserved");
        }
        for (std::size_t input = 0; input < slices_.size(); ++input)
        {
            Shape const& shape = slices_[input].shape;
            values_[input].assign(rows * shape.Size(), 0.F);
            masks_[input].assign(shape.kind == SignalKind::Set ? rows * shape.capacity : 0, std::uint8_t{0});
        }
    }

    /** @brief Signals of one observation, valid until the next Bind or BindRows. */
    std::vector<Signal> const& Bind(float const* observation) noexcept
    {
        for (std::size_t input = 0; input < slices_.size(); ++input)
        {
            InputSlice const& slice = slices_[input];
            float const* values = observation + slice.offset;
            signals_[input].values = values;
            signals_[input].mask = nullptr;
            if (slice.shape.kind == SignalKind::Set)
            {
                ReadMask(slice, values, masks_[input].data());
                signals_[input].mask = masks_[input].data();
            }
        }
        return signals_;
    }

    /**
     * @brief Signals of `rows` observations, one row each, valid until the next Bind or BindRows.
     * @param observations `rows` observations, at most the rows given to Reserve.
     */
    std::vector<Signal> const& BindRows(float const* const* observations, std::size_t rows) noexcept
    {
        for (std::size_t input = 0; input < slices_.size(); ++input)
        {
            InputSlice const& slice = slices_[input];
            std::size_t const size = slice.shape.Size();
            bool const isSet = slice.shape.kind == SignalKind::Set;
            for (std::size_t row = 0; row < rows; ++row)
            {
                float const* const values = observations[row] + slice.offset;
                std::copy(values, values + size, &values_[input][row * size]);
                if (isSet)
                {
                    ReadMask(slice, values, &masks_[input][row * slice.shape.capacity]);
                }
            }
            signals_[input].values = values_[input].data();
            signals_[input].mask = isSet ? masks_[input].data() : nullptr;
        }
        return signals_;
    }

private:
    /** @brief Presence of each entity of a set, read from its mask feature. */
    static void ReadMask(InputSlice const& slice, float const* values, std::uint8_t* mask) noexcept
    {
        for (std::size_t entity = 0; entity < slice.shape.capacity; ++entity)
        {
            float const flag = values[entity * slice.shape.width + *slice.maskFeature];
            mask[entity] = flag > 0.5F ? 1 : 0;
        }
    }

    std::vector<InputSlice> slices_;
    /** @brief Per input: the values BindRows gathered, and the presence masks of a set. */
    std::vector<std::vector<float>> values_;
    std::vector<std::vector<std::uint8_t>> masks_;
    std::vector<Signal> signals_;
};

} // namespace ppokit::graph
