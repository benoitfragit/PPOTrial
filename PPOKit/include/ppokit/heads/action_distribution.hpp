/**
 * @file PPOKit/include/ppokit/heads/action_distribution.hpp
 * @brief The joint distribution of one action vector: Gaussian, Bernoulli and categorical
 *        components side by side, behind one interface for PPO and MAPPO.
 * @details An action vector mixes components of three families:
 * - Gaussian: a continuous value drawn around a mean (ppokit/heads/gaussian.hpp);
 * - Bernoulli: a yes/no decision stored as 1 or 0 (ppokit/heads/bernoulli.hpp);
 * - categorical: one choice among K, stored as the category number 0 .. K-1
 *   (ppokit/heads/categorical.hpp).
 *
 * The components are independent given the state, so the log-probability and the entropy
 * of the action are sums over the components. A learner needs four operations and none
 * of them depends on the family:
 *
 * @code
 * distribution.Bind(outputs, observation);            // head outputs of one state
 * logProbability = distribution.Sample(random, action);   // collection
 * distribution.Mode(action);                          // evaluation and inference
 * logProbability = distribution.LogProbability(action);   // update: probability ratio
 * distribution.Differentiate(action, surrogateWeight, entropyWeight, divisor, entropy);
 * @endcode
 *
 * Differentiate writes, for every head output, the derivative of the loss
 *
 *     surrogateWeight * log p(action) - entropyWeight * entropy
 *
 * divided by `divisor`: the PPO update passes the derivative of its clipped surrogate and
 * its entropy coefficient, and sends the result back into the actor. The single-agent
 * learner and the team trainer therefore share every formula of every family.
 *
 * Components active only in some states (ComponentActivity) are decided from the
 * observation: an inactive one draws no random number, is 0 in the action and takes no
 * part in the likelihood, the entropy or the gradients.
 *
 * Random numbers come from the caller, so that it keeps its generator and its saved
 * state. `Random` provides `Scalar Normal(Scalar mean, Scalar deviation)`,
 * `bool Bernoulli(Scalar probability)` and `Scalar Uniform()` (in [0, 1)). Only the
 * families present draw: a Gaussian-only policy never calls the other two.
 *
 * Every buffer is allocated at construction: no operation allocates.
 */
#pragma once

#include "ppokit/heads/bernoulli.hpp"
#include "ppokit/heads/categorical.hpp"
#include "ppokit/heads/gaussian.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ppokit::heads {

/**
 * @brief An action component that is active only in some states (task.json "active"):
 *        observation[feature] > threshold, or <= threshold when `above` is false.
 */
struct ComponentActivity final
{
    /** @brief Index of the component in the flat action vector. */
    std::size_t axis = 0;
    /** @brief Index of the tested feature in the flat observation vector. */
    std::size_t feature = 0;
    double threshold = 0.0;
    bool above = true;

    /** @brief Whether the component is active for this observation. */
    bool Active(float const* observation) const noexcept
    {
        double const value = static_cast<double>(observation[feature]);
        if (above)
        {
            return value > threshold;
        }
        return value <= threshold;
    }
};

/** @brief One categorical decision of the action vector. */
struct CategoricalComponent final
{
    /** @brief Index of the component in the flat action vector; it holds the category number. */
    std::size_t axis = 0;
    /** @brief Number of categories K, at least 2. */
    std::size_t categories = 0;
    /**
     * @brief Index, in the flat observation vector, of the first of K flags telling which
     *        categories are allowed in the state (> 0.5: allowed). Without it all are.
     */
    std::optional<std::size_t> maskOffset;
};

/** @brief Which action component each head output produces, family by family. */
struct ActionHeads final
{
    /** @brief Action index of each Gaussian component, in head order. */
    std::vector<std::size_t> gaussianAxes;
    /** @brief Action index of each Bernoulli component, in head order. */
    std::vector<std::size_t> bernoulliAxes;
    /** @brief Bernoulli axes whose deterministic decision at a logit of zero is one. */
    std::vector<std::size_t> oneOnTie;
    /** @brief Categorical components, in head order; their logits follow one another. */
    std::vector<CategoricalComponent> categorical;
    /** @brief Components active only in some states; the others are always active. */
    std::vector<ComponentActivity> activities;
};

/** @brief Heads of an action made of `actions` Gaussian components, in action order. */
inline ActionHeads GaussianActionHeads(std::size_t actions)
{
    ActionHeads heads;
    for (std::size_t axis = 0; axis < actions; ++axis)
    {
        heads.gaussianAxes.push_back(axis);
    }
    return heads;
}

/** @brief Head outputs of one state, family by family (null for an absent family). */
struct HeadOutputs final
{
    /** @brief One mean per Gaussian component. */
    float const* gaussianMeans = nullptr;
    /** @brief One log standard deviation per Gaussian component. */
    float const* gaussianLogStd = nullptr;
    /** @brief One logit per Bernoulli component. */
    float const* bernoulliLogits = nullptr;
    /** @brief The logits of every categorical component, one component after the other. */
    float const* categoricalLogits = nullptr;
};

/**
 * @brief A draw in [0, 1) from a Mersenne Twister, the same on every platform.
 * @details 24 random bits for float (one draw), 53 for double (two draws): every value is
 * exactly representable, so 1 is never returned. The standard distributions are not used
 * because their output differs between standard libraries.
 */
template<typename Scalar>
Scalar UnitUniform(std::mt19937& engine) noexcept
{
    if constexpr (std::is_same_v<Scalar, float>)
    {
        return static_cast<float>(engine() >> 8U) * (1.0F / 16777216.0F);
    }
    else
    {
        double const high = static_cast<double>(engine() >> 5U);
        double const low = static_cast<double>(engine() >> 6U);
        return static_cast<Scalar>((high * 67108864.0 + low) * (1.0 / 9007199254740992.0));
    }
}

/**
 * @brief Joint distribution of an action vector for the head outputs of one state.
 * @tparam Scalar Arithmetic of the learner: double (single-agent) or float (team trainer).
 */
template<typename Scalar>
class ActionDistribution final
{
public:
    /**
     * @param heads Component of each head output.
     * @param actionSize Size of the action vector; every component belongs to one head.
     * @param observationSize Size of the observation the activities and masks read.
     * @throws std::invalid_argument when a component is out of range, produced twice or
     *         missing, a categorical component has fewer than two categories, or an
     *         activity or mask reads outside the observation.
     */
    ActionDistribution(ActionHeads heads, std::size_t actionSize, std::size_t observationSize)
        : heads_(std::move(heads)), actionSize_(actionSize), active_(actionSize, 1), oneOnTie_(actionSize, 0)
    {
        CheckCoverage();
        CheckObservationReferences(observationSize);
        for (std::size_t const axis : heads_.oneOnTie)
        {
            oneOnTie_.at(axis) = 1;
        }
        for (CategoricalComponent const& component : heads_.categorical)
        {
            logitOffsets_.push_back(categoricalLogits_);
            categoricalLogits_ += component.categories;
        }
        meanGradients_.assign(heads_.gaussianAxes.size(), Scalar(0));
        logStdGradients_.assign(heads_.gaussianAxes.size(), Scalar(0));
        bernoulliGradients_.assign(heads_.bernoulliAxes.size(), Scalar(0));
        categoricalGradients_.assign(categoricalLogits_, Scalar(0));
        categoryScratch_.assign(LargestCategoryCount(), Scalar(0));
    }

    std::size_t ActionSize() const noexcept { return actionSize_; }
    /** @brief Number of Gaussian components (means, and as many log standard deviations). */
    std::size_t GaussianSize() const noexcept { return heads_.gaussianAxes.size(); }
    /** @brief Number of Bernoulli components (logits). */
    std::size_t BernoulliSize() const noexcept { return heads_.bernoulliAxes.size(); }
    /** @brief Number of categorical components. */
    std::size_t CategoricalComponents() const noexcept { return heads_.categorical.size(); }
    /** @brief Total number of categorical logits: the sum of the category counts. */
    std::size_t CategoricalLogits() const noexcept { return categoricalLogits_; }
    /** @brief Means, Bernoulli logits and categorical logits: the width of the actor output. */
    std::size_t OutputSize() const noexcept { return GaussianSize() + BernoulliSize() + CategoricalLogits(); }
    ActionHeads const& Heads() const noexcept { return heads_; }

    /**
     * @brief Head outputs laid out one family after the other in one row: means, Bernoulli
     *        logits, categorical logits (the layout of OutputSize values).
     * @param logStd One log standard deviation per Gaussian component.
     */
    HeadOutputs RowOutputs(float const* row, float const* logStd) const noexcept
    {
        HeadOutputs outputs;
        outputs.gaussianMeans = row;
        outputs.gaussianLogStd = logStd;
        outputs.bernoulliLogits = row + GaussianSize();
        outputs.categoricalLogits = row + GaussianSize() + BernoulliSize();
        return outputs;
    }

    /**
     * @brief Selects the head outputs and the observation the next operations use.
     * @details Both must stay valid until the next Bind. The observation decides the
     * active components and gives the categorical masks.
     */
    void Bind(HeadOutputs const& outputs, float const* observation) noexcept
    {
        outputs_ = outputs;
        observation_ = observation;
        std::fill(active_.begin(), active_.end(), std::uint8_t{1});
        for (ComponentActivity const& activity : heads_.activities)
        {
            active_[activity.axis] = activity.Active(observation) ? 1 : 0;
        }
    }

    /**
     * @brief Draws an action and returns its log-probability.
     * @param action Receives ActionSize values; inactive components are 0.
     * @throws std::runtime_error when a state forbids every category of an active
     *         categorical component.
     */
    template<typename Random>
    Scalar Sample(Random& random, float* action) const
    {
        std::fill_n(action, actionSize_, 0.F);
        Scalar logProbability{};
        for (std::size_t component = 0; component < heads_.gaussianAxes.size(); ++component)
        {
            std::size_t const axis = heads_.gaussianAxes[component];
            if (active_[axis] == 0)
            {
                continue;
            }
            Scalar const mean = Mean(component);
            Scalar const logStd = LogStd(component);
            float const sample = static_cast<float>(random.Normal(mean, std::exp(logStd)));
            action[axis] = sample;
            logProbability += GaussianAxisLogDensity(static_cast<Scalar>(sample), mean, logStd);
        }
        for (std::size_t component = 0; component < heads_.bernoulliAxes.size(); ++component)
        {
            std::size_t const axis = heads_.bernoulliAxes[component];
            if (active_[axis] == 0)
            {
                continue;
            }
            Scalar const logit = BernoulliLogit(component);
            bool const drawn = random.Bernoulli(Sigmoid(logit));
            action[axis] = drawn ? 1.F : 0.F;
            logProbability += BernoulliLogProbability(logit, drawn);
        }
        for (std::size_t component = 0; component < heads_.categorical.size(); ++component)
        {
            CategoricalComponent const& categorical = heads_.categorical[component];
            if (active_[categorical.axis] == 0)
            {
                continue;
            }
            float const* const logits = Logits(component);
            float const* const mask = RequireChoice(component);
            std::size_t const chosen =
                CategoricalSample<Scalar>(logits, mask, categorical.categories, random.Uniform());
            action[categorical.axis] = static_cast<float>(chosen);
            logProbability += CategoricalLogProbability<Scalar>(logits, mask, categorical.categories, chosen);
        }
        return logProbability;
    }

    /**
     * @brief Deterministic action: Gaussian means, 1 where a Bernoulli logit is positive
     *        (or zero on a one-on-tie axis), the most likely allowed category; 0 for the
     *        inactive components.
     * @throws std::runtime_error when a state forbids every category of an active
     *         categorical component.
     */
    void Mode(float* action) const
    {
        std::fill_n(action, actionSize_, 0.F);
        for (std::size_t component = 0; component < heads_.gaussianAxes.size(); ++component)
        {
            std::size_t const axis = heads_.gaussianAxes[component];
            if (active_[axis] != 0)
            {
                action[axis] = outputs_.gaussianMeans[component];
            }
        }
        for (std::size_t component = 0; component < heads_.bernoulliAxes.size(); ++component)
        {
            std::size_t const axis = heads_.bernoulliAxes[component];
            float const logit = outputs_.bernoulliLogits[component];
            if (active_[axis] != 0 && (logit > 0.F || (logit == 0.F && oneOnTie_[axis] != 0)))
            {
                action[axis] = 1.F;
            }
        }
        for (std::size_t component = 0; component < heads_.categorical.size(); ++component)
        {
            CategoricalComponent const& categorical = heads_.categorical[component];
            if (active_[categorical.axis] != 0)
            {
                float const* const mask = RequireChoice(component);
                action[categorical.axis] =
                    static_cast<float>(CategoricalMode(Logits(component), mask, categorical.categories));
            }
        }
    }

    /**
     * @brief Log-probability of a recorded action under the bound head outputs.
     * @throws std::invalid_argument when a categorical component of `action` is not the
     *         number of a category allowed in the bound state.
     */
    Scalar LogProbability(float const* action) const
    {
        Scalar logProbability{};
        for (std::size_t component = 0; component < heads_.gaussianAxes.size(); ++component)
        {
            std::size_t const axis = heads_.gaussianAxes[component];
            if (active_[axis] != 0)
            {
                logProbability +=
                    GaussianAxisLogDensity(static_cast<Scalar>(action[axis]), Mean(component), LogStd(component));
            }
        }
        for (std::size_t component = 0; component < heads_.bernoulliAxes.size(); ++component)
        {
            std::size_t const axis = heads_.bernoulliAxes[component];
            if (active_[axis] != 0)
            {
                logProbability += BernoulliLogProbability(BernoulliLogit(component), action[axis] > 0.5F);
            }
        }
        for (std::size_t component = 0; component < heads_.categorical.size(); ++component)
        {
            CategoricalComponent const& categorical = heads_.categorical[component];
            if (active_[categorical.axis] != 0)
            {
                logProbability += CategoricalLogProbability<Scalar>(Logits(component), Mask(component),
                    categorical.categories, ChosenCategory(component, action));
            }
        }
        return logProbability;
    }

    /**
     * @brief Derivatives, with respect to every head output, of
     *        (surrogateWeight * log p(action) - entropyWeight * entropy) / divisor.
     * @param surrogateWeight Derivative of the learner's loss with respect to log p(action).
     * @param entropyWeight Entropy coefficient: the loss subtracts entropyWeight * entropy.
     * @param divisor Number of samples the loss is averaged over (1 when the weights are
     *        already divided).
     * @param entropy Receives, added to its value, the entropy of the active components.
     * @details The results are read with MeanGradients, LogStdGradients, BernoulliGradients
     * and CategoricalGradients until the next call; an inactive component gives zeros.
     * @throws std::invalid_argument as LogProbability.
     */
    void Differentiate(float const* action, Scalar surrogateWeight, Scalar entropyWeight, Scalar divisor,
        Scalar& entropy)
    {
        DifferentiateGaussian(action, surrogateWeight, entropyWeight, divisor, entropy);
        entropy += DifferentiateBernoulli(action, surrogateWeight, entropyWeight, divisor);
        entropy += DifferentiateCategorical(action, surrogateWeight, entropyWeight, divisor);
    }

    /** @brief d loss / d mean of each Gaussian component, from the last Differentiate. */
    Scalar const* MeanGradients() const noexcept { return meanGradients_.data(); }
    /** @brief d loss / d log-std of each Gaussian component, from the last Differentiate. */
    Scalar const* LogStdGradients() const noexcept { return logStdGradients_.data(); }
    /** @brief d loss / d logit of each Bernoulli component, from the last Differentiate. */
    Scalar const* BernoulliGradients() const noexcept { return bernoulliGradients_.data(); }
    /** @brief d loss / d logit of every categorical logit, from the last Differentiate. */
    Scalar const* CategoricalGradients() const noexcept { return categoricalGradients_.data(); }

private:
    /** @brief Every action component is produced by exactly one head. */
    void CheckCoverage() const
    {
        std::vector<bool> covered(actionSize_, false);
        auto const cover = [this, &covered](std::size_t axis) {
            if (axis >= actionSize_ || covered[axis])
            {
                throw std::invalid_argument("PPOKit action distribution: action index " + std::to_string(axis)
                    + " is out of range or produced twice");
            }
            covered[axis] = true;
        };
        std::for_each(heads_.gaussianAxes.begin(), heads_.gaussianAxes.end(), cover);
        std::for_each(heads_.bernoulliAxes.begin(), heads_.bernoulliAxes.end(), cover);
        for (CategoricalComponent const& component : heads_.categorical)
        {
            cover(component.axis);
            if (component.categories < 2)
            {
                throw std::invalid_argument("PPOKit action distribution: categorical action "
                    + std::to_string(component.axis) + " needs at least two categories");
            }
        }
        if (actionSize_ == 0 || std::find(covered.begin(), covered.end(), false) != covered.end())
        {
            throw std::invalid_argument("PPOKit action distribution: some action components have no head");
        }
        for (std::size_t const axis : heads_.oneOnTie)
        {
            if (axis >= actionSize_)
            {
                throw std::invalid_argument("PPOKit action distribution: one-on-tie action "
                    + std::to_string(axis) + " is out of range");
            }
        }
    }

    /** @brief Activities and masks read inside the observation. */
    void CheckObservationReferences(std::size_t observationSize) const
    {
        for (ComponentActivity const& activity : heads_.activities)
        {
            if (activity.axis >= actionSize_ || activity.feature >= observationSize)
            {
                throw std::invalid_argument("PPOKit action distribution: an action activity refers to action "
                    + std::to_string(activity.axis) + " or observation " + std::to_string(activity.feature)
                    + ", out of range");
            }
        }
        for (CategoricalComponent const& component : heads_.categorical)
        {
            if (component.maskOffset
                && (*component.maskOffset > observationSize
                    || component.categories > observationSize - *component.maskOffset))
            {
                throw std::invalid_argument("PPOKit action distribution: the mask of categorical action "
                    + std::to_string(component.axis) + " ends past the observation");
            }
        }
    }

    std::size_t LargestCategoryCount() const noexcept
    {
        std::size_t largest = 0;
        for (CategoricalComponent const& component : heads_.categorical)
        {
            largest = std::max(largest, component.categories);
        }
        return largest;
    }

    Scalar Mean(std::size_t component) const noexcept
    {
        return static_cast<Scalar>(outputs_.gaussianMeans[component]);
    }
    Scalar LogStd(std::size_t component) const noexcept
    {
        return static_cast<Scalar>(outputs_.gaussianLogStd[component]);
    }
    Scalar BernoulliLogit(std::size_t component) const noexcept
    {
        return static_cast<Scalar>(outputs_.bernoulliLogits[component]);
    }
    float const* Logits(std::size_t component) const noexcept
    {
        return outputs_.categoricalLogits + logitOffsets_[component];
    }

    /** @brief Allowed-category flags of a categorical component in the bound state (null: all). */
    float const* Mask(std::size_t component) const noexcept
    {
        std::optional<std::size_t> const& offset = heads_.categorical[component].maskOffset;
        return offset ? observation_ + *offset : nullptr;
    }

    /** @brief Mask of a component, after checking that the state allows at least one category. */
    float const* RequireChoice(std::size_t component) const
    {
        float const* const mask = Mask(component);
        if (!CategoricalHasChoice(mask, heads_.categorical[component].categories))
        {
            throw std::runtime_error("PPOKit action distribution: the state allows no category of action "
                + std::to_string(heads_.categorical[component].axis));
        }
        return mask;
    }

    /** @brief Category recorded in `action` for a component, checked against its count and mask. */
    std::size_t ChosenCategory(std::size_t component, float const* action) const
    {
        CategoricalComponent const& categorical = heads_.categorical[component];
        float const stored = action[categorical.axis];
        bool const valid = stored >= 0.F && stored < static_cast<float>(categorical.categories)
            && stored == std::floor(stored);
        if (!valid || !CategoryAllowed(Mask(component), static_cast<std::size_t>(stored)))
        {
            throw std::invalid_argument("PPOKit action distribution: action " + std::to_string(categorical.axis)
                + " is not an allowed category");
        }
        return static_cast<std::size_t>(stored);
    }

    /** @brief Gaussian components: the entropy of each active one is added to `entropy` in turn. */
    void DifferentiateGaussian(float const* action, Scalar surrogateWeight, Scalar entropyWeight, Scalar divisor,
        Scalar& entropy)
    {
        for (std::size_t component = 0; component < heads_.gaussianAxes.size(); ++component)
        {
            std::size_t const axis = heads_.gaussianAxes[component];
            if (active_[axis] == 0)
            {
                meanGradients_[component] = Scalar(0);
                logStdGradients_[component] = Scalar(0);
                continue;
            }
            Scalar const logStd = LogStd(component);
            auto const gradient =
                GaussianAxisLogDensityGradient(static_cast<Scalar>(action[axis]), Mean(component), logStd);
            meanGradients_[component] = surrogateWeight * gradient.mean / divisor;
            // The entropy of an axis is its log-std plus a constant: its derivative is 1.
            logStdGradients_[component] = (surrogateWeight * gradient.logStd - entropyWeight) / divisor;
            entropy += GaussianAxisEntropy(logStd);
        }
    }

    /** @return Entropy of the active Bernoulli components. */
    Scalar DifferentiateBernoulli(float const* action, Scalar surrogateWeight, Scalar entropyWeight, Scalar divisor)
    {
        Scalar entropy{};
        for (std::size_t component = 0; component < heads_.bernoulliAxes.size(); ++component)
        {
            std::size_t const axis = heads_.bernoulliAxes[component];
            if (active_[axis] == 0)
            {
                bernoulliGradients_[component] = Scalar(0);
                continue;
            }
            Scalar const logit = BernoulliLogit(component);
            Scalar const surrogatePart =
                surrogateWeight * BernoulliLogProbabilityGradient(logit, action[axis] > 0.5F);
            Scalar const entropyPart = entropyWeight * BernoulliEntropyGradient(logit);
            bernoulliGradients_[component] = (surrogatePart - entropyPart) / divisor;
            entropy += BernoulliEntropy(logit);
        }
        return entropy;
    }

    /** @return Entropy of the active categorical components. */
    Scalar DifferentiateCategorical(float const* action, Scalar surrogateWeight, Scalar entropyWeight,
        Scalar divisor)
    {
        Scalar entropy{};
        for (std::size_t component = 0; component < heads_.categorical.size(); ++component)
        {
            CategoricalComponent const& categorical = heads_.categorical[component];
            Scalar* const gradients = categoricalGradients_.data() + logitOffsets_[component];
            if (active_[categorical.axis] == 0)
            {
                std::fill_n(gradients, categorical.categories, Scalar(0));
                continue;
            }
            float const* const logits = Logits(component);
            float const* const mask = Mask(component);
            std::size_t const chosen = ChosenCategory(component, action);
            // One normalization for the three formulas of the component.
            CategoricalNormalization const normalization =
                NormalizeCategorical(logits, mask, categorical.categories);
            double const componentEntropy =
                CategoricalEntropy(logits, mask, categorical.categories, normalization);
            CategoricalLogProbabilityGradient(logits, mask, categorical.categories, chosen, normalization,
                gradients);
            CategoricalEntropyGradient(logits, mask, categorical.categories, normalization, componentEntropy,
                categoryScratch_.data());
            for (std::size_t category = 0; category < categorical.categories; ++category)
            {
                gradients[category] =
                    (surrogateWeight * gradients[category] - entropyWeight * categoryScratch_[category]) / divisor;
            }
            entropy += static_cast<Scalar>(componentEntropy);
        }
        return entropy;
    }

    ActionHeads heads_;
    std::size_t actionSize_;
    /** @brief Active components for the bound observation, by action index. */
    std::vector<std::uint8_t> active_;
    std::vector<std::uint8_t> oneOnTie_;
    /** @brief First logit of each categorical component in the categorical logits. */
    std::vector<std::size_t> logitOffsets_;
    std::size_t categoricalLogits_ = 0;
    HeadOutputs outputs_;
    float const* observation_ = nullptr;
    std::vector<Scalar> meanGradients_;
    std::vector<Scalar> logStdGradients_;
    std::vector<Scalar> bernoulliGradients_;
    std::vector<Scalar> categoricalGradients_;
    /** @brief Entropy derivatives of the categorical component being differentiated. */
    std::vector<Scalar> categoryScratch_;
};

} // namespace ppokit::heads
