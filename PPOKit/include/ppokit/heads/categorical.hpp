/**
 * @file PPOKit/include/ppokit/heads/categorical.hpp
 * @brief Categorical action head: one choice among K categories, drawn from softmax(logits).
 * @details The actor outputs K logits per decision. PPO needs the log-probability of the
 * chosen category, the entropy of the decision and their derivatives with respect to the
 * logits. Every expression starts from the centered form
 *
 *     log p_i = (l_i - max) - log(sum_j exp(l_j - max))        over the allowed categories
 *
 * computed in double (CategoricalNormalization). The largest logit is subtracted before
 * anything else, so the result depends on the differences between logits only: the
 * normalizer log(sum) lies in [0, log K] and is never added to a large logit, where it
 * would be rounded away (two logits of 1e8 are 1/2 each, as two logits of 0). The
 * difference of two finite float logits is always finite in double, so finite logits give
 * finite probabilities, entropy and gradients, whatever their scale.
 * Example: a gear selector (reverse, neutral, drive) or a target choice.
 *
 * Probability zero: exp underflows to zero below about -745. Such a category takes its
 * mathematical limit everywhere: p log p = 0 in the entropy, zero gradients.
 *
 * Conversion to `Scalar`: probabilities, entropy and gradients fit any floating type. A
 * log-probability may not: the logits 3e38 and -3e38 give log p = -6e38, below the lowest
 * float. It is then returned as -infinity (never a clamped finite value, which would be a
 * false likelihood). The learners refuse it rather than learn from it: a rollout refuses to
 * record a non-finite log-probability, and during an update the clipped surrogate bounds
 * the log-ratio and gives such a sample a zero gradient (ppokit/core/ppo_surrogate.hpp).
 * A logit that is not finite gives NaN results, which the learners refuse as well.
 *
 * An optional mask forbids some categories for the current state: `mask[i] > 0.5` allows
 * category i, a null mask allows all of them. A forbidden category has probability zero:
 * it is never drawn, takes no part in the normalizer or the entropy and receives a zero
 * gradient. At least one category must be allowed (CategoricalHasChoice); the other
 * functions assume it.
 *
 * The logits are the raw float outputs of the head; results are returned in `Scalar`.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

namespace ppokit::heads {

/** @brief Whether category `category` may be chosen (a null mask allows every category). */
inline bool CategoryAllowed(float const* mask, std::size_t category) noexcept
{
    return mask == nullptr || mask[category] > 0.5F;
}

/** @brief Whether at least one of the `categories` categories is allowed. */
inline bool CategoricalHasChoice(float const* mask, std::size_t categories) noexcept
{
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (CategoryAllowed(mask, category))
        {
            return true;
        }
    }
    return false;
}

/**
 * @brief Allowed category of largest logit; the first one on a tie.
 * @details This is the deterministic decision used for evaluation and inference.
 */
inline std::size_t CategoricalMode(float const* logits, float const* mask, std::size_t categories) noexcept
{
    std::size_t best = categories;
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (CategoryAllowed(mask, category) && (best == categories || logits[category] > logits[best]))
        {
            best = category;
        }
    }
    return best;
}

/**
 * @brief What every formula of one decision shares: the largest allowed logit and the log of
 *        the sum of exp(l_j - largest) over the allowed categories, both in double.
 * @details Computed once per decision by NormalizeCategorical and passed to the functions
 * below, so that the log-probability, the entropy and their gradients of a decision do not
 * each walk the logits again for it.
 */
struct CategoricalNormalization final
{
    /** @brief Largest allowed logit. */
    double largest = 0.0;
    /** @brief log(sum_j exp(l_j - largest)): between 0 and log(number of allowed categories). */
    double logSum = 0.0;

    /** @brief log p of a category of logit `logit`, at most 0. */
    double LogProbability(float logit) const noexcept
    {
        return (static_cast<double>(logit) - largest) - logSum;
    }
};

/** @brief Normalization of the allowed categories of one decision. */
inline CategoricalNormalization NormalizeCategorical(float const* logits, float const* mask,
    std::size_t categories) noexcept
{
    CategoricalNormalization normalization;
    normalization.largest = static_cast<double>(logits[CategoricalMode(logits, mask, categories)]);
    double sum = 0.0;
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (CategoryAllowed(mask, category))
        {
            sum += std::exp(static_cast<double>(logits[category]) - normalization.largest);
        }
    }
    normalization.logSum = std::log(sum);
    return normalization;
}

/**
 * @brief A log-probability computed in double, in the scalar of the caller.
 * @return -infinity when it is below the lowest finite `Scalar` (see the file comment); NaN
 *         stays NaN.
 */
template<typename Scalar>
Scalar NarrowLogProbability(double logProbability) noexcept
{
    if (logProbability < -static_cast<double>(std::numeric_limits<Scalar>::max()))
    {
        return -std::numeric_limits<Scalar>::infinity();
    }
    return static_cast<Scalar>(logProbability);
}

/** @brief p log p of a category, with its limit 0 at p = 0 (where log p may be -infinity). */
inline double ProbabilityTimesLog(double probability, double logProbability) noexcept
{
    if (probability == 0.0)
    {
        return 0.0;
    }
    return probability * logProbability;
}

/** @brief log p(chosen | logits); `chosen` must be an allowed category. */
template<typename Scalar>
Scalar CategoricalLogProbability(float const* logits, float const* mask, std::size_t categories,
    std::size_t chosen) noexcept
{
    CategoricalNormalization const normalization = NormalizeCategorical(logits, mask, categories);
    return NarrowLogProbability<Scalar>(normalization.LogProbability(logits[chosen]));
}

/**
 * @brief Entropy of a normalized decision, in double: -sum_i p_i log p_i over the allowed
 *        categories.
 */
inline double CategoricalEntropy(float const* logits, float const* mask, std::size_t categories,
    CategoricalNormalization const& normalization) noexcept
{
    double entropy = 0.0;
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (CategoryAllowed(mask, category))
        {
            double const logProbability = normalization.LogProbability(logits[category]);
            entropy -= ProbabilityTimesLog(std::exp(logProbability), logProbability);
        }
    }
    return entropy;
}

/**
 * @brief Entropy of the decision: -sum_i p_i log p_i over the allowed categories.
 * @details Between 0 and log(number of allowed categories), reached for equal logits. A
 * category of probability zero contributes zero.
 */
template<typename Scalar>
Scalar CategoricalEntropy(float const* logits, float const* mask, std::size_t categories) noexcept
{
    return static_cast<Scalar>(
        CategoricalEntropy(logits, mask, categories, NormalizeCategorical(logits, mask, categories)));
}

/**
 * @brief d log p(chosen | logits) / d l_i = [i == chosen] - p_i of a normalized decision,
 *        zero for a forbidden category.
 * @param gradient Receives `categories` values; they sum to zero.
 */
template<typename Scalar>
void CategoricalLogProbabilityGradient(float const* logits, float const* mask, std::size_t categories,
    std::size_t chosen, CategoricalNormalization const& normalization, Scalar* gradient) noexcept
{
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (!CategoryAllowed(mask, category))
        {
            gradient[category] = Scalar(0);
            continue;
        }
        double const probability = std::exp(normalization.LogProbability(logits[category]));
        gradient[category] = static_cast<Scalar>((category == chosen ? 1.0 : 0.0) - probability);
    }
}

/**
 * @brief d log p(chosen | logits) / d l_i = [i == chosen] - p_i, zero for a forbidden category.
 * @param gradient Receives `categories` values.
 */
template<typename Scalar>
void CategoricalLogProbabilityGradient(float const* logits, float const* mask, std::size_t categories,
    std::size_t chosen, Scalar* gradient) noexcept
{
    CategoricalLogProbabilityGradient(logits, mask, categories, chosen,
        NormalizeCategorical(logits, mask, categories), gradient);
}

/**
 * @brief d entropy / d l_i = -p_i (log p_i + entropy) of a normalized decision, zero for a
 *        forbidden category and for a category of probability zero.
 * @param entropy Entropy of the decision (CategoricalEntropy of the same normalization).
 * @param gradient Receives `categories` values; they sum to zero (the entropy does not
 *        change when every logit moves by the same amount).
 */
template<typename Scalar>
void CategoricalEntropyGradient(float const* logits, float const* mask, std::size_t categories,
    CategoricalNormalization const& normalization, double entropy, Scalar* gradient) noexcept
{
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (!CategoryAllowed(mask, category))
        {
            gradient[category] = Scalar(0);
            continue;
        }
        double const logProbability = normalization.LogProbability(logits[category]);
        double const probability = std::exp(logProbability);
        // -p (log p + H) = -(p log p) - p H: the first term takes its limit 0 at p = 0.
        gradient[category] =
            static_cast<Scalar>(-ProbabilityTimesLog(probability, logProbability) - probability * entropy);
    }
}

/**
 * @brief d entropy / d l_i = -p_i (log p_i + entropy), zero for a forbidden category.
 * @param gradient Receives `categories` values; they sum to zero.
 */
template<typename Scalar>
void CategoricalEntropyGradient(float const* logits, float const* mask, std::size_t categories,
    Scalar* gradient) noexcept
{
    CategoricalNormalization const normalization = NormalizeCategorical(logits, mask, categories);
    double const entropy = CategoricalEntropy(logits, mask, categories, normalization);
    CategoricalEntropyGradient(logits, mask, categories, normalization, entropy, gradient);
}

/**
 * @brief Category drawn by inverting the cumulative distribution at `uniform`.
 * @param uniform A draw in [0, 1).
 * @details Walks the allowed categories until their cumulated probability exceeds the
 * draw. Rounding may leave the total slightly below one: the last allowed category of
 * non-zero probability then takes the remainder, so that neither a forbidden category nor
 * one of probability zero is ever returned.
 */
template<typename Scalar>
std::size_t CategoricalSample(float const* logits, float const* mask, std::size_t categories,
    Scalar uniform) noexcept
{
    CategoricalNormalization const normalization = NormalizeCategorical(logits, mask, categories);
    double const draw = static_cast<double>(uniform);
    double cumulated = 0.0;
    std::size_t last = categories;
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (!CategoryAllowed(mask, category))
        {
            continue;
        }
        double const probability = std::exp(normalization.LogProbability(logits[category]));
        if (probability == 0.0)
        {
            continue;
        }
        last = category;
        cumulated += probability;
        if (draw < cumulated)
        {
            return category;
        }
    }
    return last;
}

} // namespace ppokit::heads
