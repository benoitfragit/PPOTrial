/**
 * @file PPOKit/tests/action_distribution_tests.cpp
 * @brief Categorical head and joint action distribution: values, stability, masks,
 *        sampling and gradients against finite differences.
 */
#include "ppokit/heads/action_distribution.hpp"
#include "ppokit/heads/categorical.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using ppokit::heads::ActionDistribution;
using ppokit::heads::ActionHeads;
using ppokit::heads::CategoricalComponent;
using ppokit::heads::HeadOutputs;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void CheckText(bool condition, std::string const& description)
{
    Check(condition, description.c_str());
}

template<typename Call>
bool Throws(Call const& call)
{
    try
    {
        call();
    }
    catch (std::exception const&)
    {
        return true;
    }
    return false;
}

/** @brief Probability of each category, from the log-probabilities. */
std::vector<double> Probabilities(float const* logits, float const* mask, std::size_t categories)
{
    std::vector<double> probabilities(categories, 0.0);
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (ppokit::heads::CategoryAllowed(mask, category))
        {
            probabilities[category] =
                std::exp(ppokit::heads::CategoricalLogProbability<double>(logits, mask, categories, category));
        }
    }
    return probabilities;
}

void CategoricalValues()
{
    // Equal logits: a uniform choice of maximum entropy log K.
    std::array<float, 4> const equal{2.F, 2.F, 2.F, 2.F};
    Check(std::abs(ppokit::heads::CategoricalLogProbability<double>(equal.data(), nullptr, 4, 1) + std::log(4.0))
            < 1e-15,
        "equal logits give probability 1/K");
    Check(std::abs(ppokit::heads::CategoricalEntropy<double>(equal.data(), nullptr, 4) - std::log(4.0)) < 1e-15,
        "equal logits give entropy log K");

    // A known distribution: logits log(1), log(2), log(5) give 1/8, 2/8, 5/8.
    std::array<float, 3> const known{0.F, std::log(2.F), std::log(5.F)};
    std::vector<double> const probabilities = Probabilities(known.data(), nullptr, 3);
    Check(std::abs(probabilities[0] - 0.125) < 1e-7 && std::abs(probabilities[1] - 0.25) < 1e-7
            && std::abs(probabilities[2] - 0.625) < 1e-7,
        "softmax of log weights gives the normalized weights");
    double expectedEntropy = 0;
    for (double const probability : probabilities)
    {
        expectedEntropy -= probability * std::log(probability);
    }
    Check(std::abs(ppokit::heads::CategoricalEntropy<double>(known.data(), nullptr, 3) - expectedEntropy) < 1e-12,
        "entropy equals -sum p log p");
    Check(ppokit::heads::CategoricalMode(known.data(), nullptr, 3) == 2, "the mode is the largest logit");
    Check(ppokit::heads::CategoricalMode(equal.data(), nullptr, 4) == 0, "a tie keeps the first category");
}

void CategoricalStability()
{
    // Logits far beyond the range of exp: every result stays finite, in float and in double.
    std::array<float, 3> const extreme{3.0e38F, -3.0e38F, 2.9e38F};
    for (std::size_t chosen = 0; chosen < 3; ++chosen)
    {
        Check(!std::isnan(ppokit::heads::CategoricalLogProbability<float>(extreme.data(), nullptr, 3, chosen)),
            "log-probability of extreme logits is not NaN (float)");
    }
    Check(ppokit::heads::CategoricalLogProbability<double>(extreme.data(), nullptr, 3, 0) == 0.0,
        "a dominant logit has probability one");
    double const entropy = ppokit::heads::CategoricalEntropy<double>(extreme.data(), nullptr, 3);
    Check(std::isfinite(entropy) && entropy >= 0.0 && entropy < 1e-12, "entropy of a certain choice is zero");
    std::array<double, 3> gradient{};
    ppokit::heads::CategoricalLogProbabilityGradient(extreme.data(), nullptr, 3, 1, gradient.data());
    Check(std::isfinite(gradient[0]) && std::isfinite(gradient[1]) && std::isfinite(gradient[2]),
        "log-probability gradient of extreme logits is finite");
    ppokit::heads::CategoricalEntropyGradient(extreme.data(), nullptr, 3, gradient.data());
    Check(std::isfinite(gradient[0]) && std::isfinite(gradient[1]) && std::isfinite(gradient[2]),
        "entropy gradient of extreme logits is finite");

    std::array<float, 3> const large{1000.F, 999.F, -1000.F};
    std::vector<double> const probabilities = Probabilities(large.data(), nullptr, 3);
    Check(std::abs(probabilities[0] + probabilities[1] + probabilities[2] - 1.0) < 1e-12,
        "probabilities of large logits sum to one");
    Check(std::abs(probabilities[0] / probabilities[1] - std::exp(1.0)) < 1e-9,
        "only logit differences matter, even at 1000");
}

void CategoricalMask()
{
    std::array<float, 4> const logits{5.F, 1.F, 0.F, 9.F};
    std::array<float, 4> const mask{0.F, 1.F, 1.F, 0.F};
    std::vector<double> const probabilities = Probabilities(logits.data(), mask.data(), 4);
    Check(probabilities[0] == 0.0 && probabilities[3] == 0.0, "a forbidden category has probability zero");
    Check(std::abs(probabilities[1] + probabilities[2] - 1.0) < 1e-12, "allowed probabilities sum to one");
    Check(std::abs(probabilities[1] / probabilities[2] - std::exp(1.0)) < 1e-9,
        "the mask renormalizes over the allowed categories");
    Check(ppokit::heads::CategoricalMode(logits.data(), mask.data(), 4) == 1,
        "the mode ignores forbidden categories, whatever their logit");
    Check(ppokit::heads::CategoricalEntropy<double>(logits.data(), mask.data(), 4) <= std::log(2.0) + 1e-12,
        "the entropy is at most log of the allowed count");

    std::array<double, 4> gradient{};
    ppokit::heads::CategoricalLogProbabilityGradient(logits.data(), mask.data(), 4, 2, gradient.data());
    Check(gradient[0] == 0.0 && gradient[3] == 0.0, "a forbidden logit gets no likelihood gradient");
    ppokit::heads::CategoricalEntropyGradient(logits.data(), mask.data(), 4, gradient.data());
    Check(gradient[0] == 0.0 && gradient[3] == 0.0, "a forbidden logit gets no entropy gradient");

    for (double const uniform : {0.0, 0.25, 0.5, 0.75, 0.999999999})
    {
        std::size_t const drawn = ppokit::heads::CategoricalSample(logits.data(), mask.data(), 4, uniform);
        Check(drawn == 1 || drawn == 2, "a forbidden category is never drawn");
    }
    std::array<float, 4> const none{0.F, 0.F, 0.F, 0.F};
    Check(!ppokit::heads::CategoricalHasChoice(none.data(), 4), "an all-zero mask leaves no choice");
    Check(ppokit::heads::CategoricalHasChoice(nullptr, 4), "no mask allows every category");
}

void CategoricalGradientsMatchFiniteDifferences()
{
    constexpr float Step = 1e-2F;
    std::array<float, 4> const logits{0.3F, -1.2F, 2.0F, 0.5F};
    std::array<float, 4> const mask{1.F, 1.F, 0.F, 1.F};
    for (float const* const active : {static_cast<float const*>(nullptr), mask.data()})
    {
        std::array<double, 4> likelihood{};
        std::array<double, 4> entropy{};
        ppokit::heads::CategoricalLogProbabilityGradient(logits.data(), active, 4, 3, likelihood.data());
        ppokit::heads::CategoricalEntropyGradient(logits.data(), active, 4, entropy.data());
        double entropySum = 0;
        for (std::size_t logit = 0; logit < 4; ++logit)
        {
            std::array<float, 4> plus = logits;
            std::array<float, 4> minus = logits;
            plus[logit] += Step;
            minus[logit] -= Step;
            double const width = static_cast<double>(plus[logit]) - static_cast<double>(minus[logit]);
            double const numericalLikelihood =
                (ppokit::heads::CategoricalLogProbability<double>(plus.data(), active, 4, 3)
                    - ppokit::heads::CategoricalLogProbability<double>(minus.data(), active, 4, 3))
                / width;
            double const numericalEntropy = (ppokit::heads::CategoricalEntropy<double>(plus.data(), active, 4)
                                                - ppokit::heads::CategoricalEntropy<double>(minus.data(), active, 4))
                / width;
            Check(std::abs(likelihood[logit] - numericalLikelihood) < 1e-4,
                "d log p / d logit matches finite differences");
            Check(std::abs(entropy[logit] - numericalEntropy) < 1e-4, "d entropy / d logit matches finite differences");
            entropySum += entropy[logit];
        }
        Check(std::abs(entropySum) < 1e-12, "the entropy gradient sums to zero");
    }
}

void CategoricalSamplingFollowsProbabilities()
{
    std::array<float, 3> const logits{0.F, std::log(2.F), std::log(5.F)};
    std::mt19937 engine(2026);
    std::array<std::size_t, 3> counts{};
    constexpr std::size_t Draws = 200000;
    for (std::size_t draw = 0; draw < Draws; ++draw)
    {
        double const uniform = ppokit::heads::UnitUniform<double>(engine);
        Check(uniform >= 0.0 && uniform < 1.0, "a unit uniform draw lies in [0, 1)");
        ++counts[ppokit::heads::CategoricalSample(logits.data(), nullptr, 3, uniform)];
    }
    // Standard deviation of a frequency is below 0.0012 here: 0.006 is five of them.
    Check(std::abs(static_cast<double>(counts[0]) / Draws - 0.125) < 0.006
            && std::abs(static_cast<double>(counts[1]) / Draws - 0.25) < 0.006
            && std::abs(static_cast<double>(counts[2]) / Draws - 0.625) < 0.006,
        "sampled frequencies follow the softmax probabilities");
    std::mt19937 floatEngine(7);
    for (std::size_t draw = 0; draw < 100000; ++draw)
    {
        float const uniform = ppokit::heads::UnitUniform<float>(floatEngine);
        if (!(uniform >= 0.F && uniform < 1.F))
        {
            Check(false, "a float unit uniform draw lies in [0, 1)");
            break;
        }
    }
    Check(ppokit::heads::CategoricalSample(logits.data(), nullptr, 3, 0.0) == 0, "a draw of zero takes the first category");
    Check(ppokit::heads::CategoricalSample(logits.data(), nullptr, 3, 1.0) == 2,
        "a draw at the upper end takes the last allowed category");
}

/** @brief Whether every value is finite. */
template<typename Values>
bool AllFinite(Values const& values)
{
    for (auto const value : values)
    {
        if (!std::isfinite(value))
        {
            return false;
        }
    }
    return true;
}

/**
 * @brief Two equal logits are a fair coin at any scale: probabilities 1/2, entropy log 2,
 *        gradients +/- 1/2 and zero, in float and in double.
 * @details At 1e8 the spacing of float is 8: adding log 2 to the largest logit loses it, and
 * the log-probability came out as 0 instead of -log 2.
 */
template<typename Scalar>
void EqualLogitsAreAFairCoin(float logit, char const* scale)
{
    std::string const where = std::string(" (") + scale + ")";
    std::array<float, 2> const logits{logit, logit};
    Scalar const tolerance = std::is_same_v<Scalar, float> ? Scalar(1e-6) : Scalar(1e-14);
    Scalar const half = Scalar(-std::log(2.0));
    Scalar gradientSum{};
    for (std::size_t chosen = 0; chosen < 2; ++chosen)
    {
        Scalar const logProbability = ppokit::heads::CategoricalLogProbability<Scalar>(logits.data(), nullptr, 2, chosen);
        CheckText(std::abs(logProbability - half) <= tolerance, "two equal logits have log-probability -log 2" + where);
        std::array<Scalar, 2> gradient{};
        ppokit::heads::CategoricalLogProbabilityGradient(logits.data(), nullptr, 2, chosen, gradient.data());
        CheckText(std::abs(gradient[chosen] - Scalar(0.5)) <= tolerance
                && std::abs(gradient[1 - chosen] + Scalar(0.5)) <= tolerance,
            "two equal logits have likelihood gradients +1/2 and -1/2" + where);
        gradientSum += gradient[0] + gradient[1];
    }
    CheckText(std::abs(gradientSum) <= tolerance, "the likelihood gradients sum to zero" + where);
    Scalar const entropy = ppokit::heads::CategoricalEntropy<Scalar>(logits.data(), nullptr, 2);
    CheckText(std::abs(entropy + half) <= tolerance, "two equal logits have entropy log 2" + where);
    std::array<Scalar, 2> entropyGradient{};
    ppokit::heads::CategoricalEntropyGradient(logits.data(), nullptr, 2, entropyGradient.data());
    CheckText(std::abs(entropyGradient[0]) <= tolerance && std::abs(entropyGradient[1]) <= tolerance,
        "the entropy of a fair coin is at its maximum: zero gradient" + where);
    // Quantiles: below one half the first category, from one half on the second.
    CheckText(ppokit::heads::CategoricalSample<Scalar>(logits.data(), nullptr, 2, Scalar(0)) == 0
            && ppokit::heads::CategoricalSample<Scalar>(logits.data(), nullptr, 2, Scalar(0.25)) == 0
            && ppokit::heads::CategoricalSample<Scalar>(logits.data(), nullptr, 2, Scalar(0.75)) == 1
            && ppokit::heads::CategoricalSample<Scalar>(logits.data(), nullptr, 2, Scalar(0.999)) == 1,
        "a fair coin is drawn by its quantiles" + where);
}

void LargeEqualLogits()
{
    float const largest = std::numeric_limits<float>::max();
    for (float const logit : {0.F, 1e8F, -1e8F, 3e38F, largest, -largest})
    {
        std::string const scale = std::to_string(logit);
        EqualLogitsAreAFairCoin<float>(logit, scale.c_str());
        EqualLogitsAreAFairCoin<double>(logit, scale.c_str());
    }
}

/** @brief Moving every logit by the same amount changes nothing while the differences stay exact in float. */
void TranslationInvariance()
{
    std::array<float, 4> const base{0.F, -2.F, 1.F, 3.F};
    std::array<float, 4> const mask{1.F, 0.F, 1.F, 1.F};
    // 2^20: every sum below is an exact float.
    for (float const shift : {1048576.F, -1048576.F, 64.F})
    {
        std::array<float, 4> moved = base;
        for (float& logit : moved)
        {
            logit += shift;
        }
        for (float const* const active : {static_cast<float const*>(nullptr), mask.data()})
        {
            bool same = ppokit::heads::CategoricalEntropy<double>(base.data(), active, 4)
                == ppokit::heads::CategoricalEntropy<double>(moved.data(), active, 4);
            for (std::size_t chosen : {std::size_t{0}, std::size_t{2}, std::size_t{3}})
            {
                same = same
                    && ppokit::heads::CategoricalLogProbability<double>(base.data(), active, 4, chosen)
                        == ppokit::heads::CategoricalLogProbability<double>(moved.data(), active, 4, chosen)
                    && ppokit::heads::CategoricalLogProbability<float>(base.data(), active, 4, chosen)
                        == ppokit::heads::CategoricalLogProbability<float>(moved.data(), active, 4, chosen);
            }
            Check(same, "a common shift of the logits changes no log-probability and no entropy, bit for bit");
        }
    }
}

/**
 * @brief Finite logits at both ends of float: the difference overflows float (it was
 *        -infinity, then 0 x -infinity = NaN in the entropy and its gradient).
 */
template<typename Scalar>
void OppositeExtremeLogits(char const* scalar)
{
    std::string const where = std::string(" (") + scalar + ")";
    float const largest = std::numeric_limits<float>::max();
    Scalar const tolerance = std::is_same_v<Scalar, float> ? Scalar(1e-6) : Scalar(1e-14);
    std::vector<std::vector<float>> const cases{
        {3e38F, -3e38F}, {-3e38F, 3e38F}, {largest, -largest}, {largest, -largest, largest},
        {-largest, 0.F, largest, 0.F}, {3e38F, 2.9e38F, -3e38F}, {700.F, -700.F, 0.F}, {-800.F, 800.F}};
    for (std::vector<float> const& logits : cases)
    {
        std::size_t const categories = logits.size();
        Scalar const entropy = ppokit::heads::CategoricalEntropy<Scalar>(logits.data(), nullptr, categories);
        CheckText(std::isfinite(entropy) && entropy >= Scalar(0)
                && entropy <= Scalar(std::log(static_cast<double>(categories))) + tolerance,
            "the entropy of extreme finite logits lies in [0, log K]" + where);
        std::vector<Scalar> entropyGradient(categories);
        ppokit::heads::CategoricalEntropyGradient(logits.data(), nullptr, categories, entropyGradient.data());
        Scalar entropySum{};
        for (Scalar const value : entropyGradient)
        {
            entropySum += value;
        }
        CheckText(AllFinite(entropyGradient) && std::abs(entropySum) <= tolerance,
            "the entropy gradient of extreme finite logits is finite and sums to zero" + where);
        Scalar probabilitySum{};
        for (std::size_t chosen = 0; chosen < categories; ++chosen)
        {
            Scalar const logProbability =
                ppokit::heads::CategoricalLogProbability<Scalar>(logits.data(), nullptr, categories, chosen);
            // Never NaN, never positive: finite, or -infinity when the type cannot hold it.
            CheckText(logProbability <= Scalar(0), "the log-probability of extreme finite logits is at most 0" + where);
            probabilitySum += std::exp(logProbability);
            std::vector<Scalar> gradient(categories);
            ppokit::heads::CategoricalLogProbabilityGradient(logits.data(), nullptr, categories, chosen,
                gradient.data());
            Scalar sum{};
            for (Scalar const value : gradient)
            {
                sum += value;
            }
            CheckText(AllFinite(gradient) && std::abs(sum) <= tolerance,
                "the likelihood gradient of extreme finite logits is finite and sums to zero" + where);
        }
        CheckText(std::abs(probabilitySum - Scalar(1)) <= tolerance, "the probabilities of extreme logits sum to one" + where);
        std::size_t const mode = ppokit::heads::CategoricalMode(logits.data(), nullptr, categories);
        for (Scalar const uniform : {Scalar(0), Scalar(0.5), Scalar(0.999)})
        {
            std::size_t const drawn = ppokit::heads::CategoricalSample<Scalar>(logits.data(), nullptr, categories, uniform);
            CheckText(logits[drawn] == logits[mode], "only a category of non-zero probability is drawn" + where);
        }
    }
}

/** @brief What the scalar cannot hold is -infinity, not a clamped value; double holds every float difference. */
void UnrepresentableLogProbability()
{
    std::array<float, 2> const logits{3e38F, -3e38F};
    Check(ppokit::heads::CategoricalLogProbability<float>(logits.data(), nullptr, 2, 0) == 0.F,
        "the dominant logit has probability one (float)");
    Check(ppokit::heads::CategoricalLogProbability<float>(logits.data(), nullptr, 2, 1)
            == -std::numeric_limits<float>::infinity(),
        "a log-probability below the lowest float is -infinity, as documented");
    Check(ppokit::heads::CategoricalLogProbability<double>(logits.data(), nullptr, 2, 1)
            == -2.0 * static_cast<double>(logits[0]),
        "the same log-probability is exact in double: the difference of the two logits");
    Check(ppokit::heads::NarrowLogProbability<float>(-1e30) == -1e30F
            && std::isnan(ppokit::heads::NarrowLogProbability<float>(std::numeric_limits<double>::quiet_NaN())),
        "a representable log-probability is kept, an invalid one stays invalid");
    // A logit that is not finite is not a distribution: nothing finite is made up for it.
    std::array<float, 2> const invalid{std::numeric_limits<float>::infinity(), 0.F};
    Check(std::isnan(ppokit::heads::CategoricalLogProbability<double>(invalid.data(), nullptr, 2, 0))
            && std::isnan(ppokit::heads::CategoricalEntropy<double>(invalid.data(), nullptr, 2)),
        "an infinite logit gives NaN, for the learners to refuse");
    std::array<float, 2> const notANumber{std::numeric_limits<float>::quiet_NaN(), 0.F};
    Check(std::isnan(ppokit::heads::CategoricalLogProbability<float>(notANumber.data(), nullptr, 2, 1)),
        "a NaN logit gives NaN, for the learners to refuse");
}

/** @brief Masks at extreme logits: one allowed category is certain, a partial mask renormalizes. */
void MasksAtExtremeLogits()
{
    float const largest = std::numeric_limits<float>::max();
    std::array<float, 4> const logits{largest, -largest, 1e8F, 1e8F};
    std::array<float, 4> const single{0.F, 1.F, 0.F, 0.F};
    Check(ppokit::heads::CategoricalLogProbability<float>(logits.data(), single.data(), 4, 1) == 0.F
            && ppokit::heads::CategoricalEntropy<float>(logits.data(), single.data(), 4) == 0.F
            && ppokit::heads::CategoricalSample<float>(logits.data(), single.data(), 4, 0.7F) == 1,
        "a single allowed category is certain, whatever its logit");
    std::array<float, 4> gradient{1.F, 1.F, 1.F, 1.F};
    ppokit::heads::CategoricalLogProbabilityGradient(logits.data(), single.data(), 4, 1, gradient.data());
    Check(gradient == std::array<float, 4>{0.F, 0.F, 0.F, 0.F}, "a certain choice has no likelihood gradient");
    ppokit::heads::CategoricalEntropyGradient(logits.data(), single.data(), 4, gradient.data());
    Check(gradient == std::array<float, 4>{0.F, 0.F, 0.F, 0.F}, "a certain choice has no entropy gradient");

    std::array<float, 4> const pair{0.F, 0.F, 1.F, 1.F};
    Check(std::abs(ppokit::heads::CategoricalLogProbability<float>(logits.data(), pair.data(), 4, 2) + std::log(2.F))
                < 1e-6F
            && std::abs(ppokit::heads::CategoricalEntropy<double>(logits.data(), pair.data(), 4) - std::log(2.0)) < 1e-14,
        "a partial mask renormalizes two equal logits of 1e8 to one half each");
    ppokit::heads::CategoricalEntropyGradient(logits.data(), pair.data(), 4, gradient.data());
    Check(gradient[0] == 0.F && gradient[1] == 0.F && AllFinite(gradient),
        "forbidden categories keep a zero gradient next to extreme logits");
}

/** @brief Gradients against finite differences on logits around 1e4, where a float step is still exact. */
void LargeLogitGradientsMatchFiniteDifferences()
{
    constexpr float Step = 0.0625F;
    std::array<float, 3> const logits{10000.F, 10001.5F, 9999.25F};
    std::array<double, 3> likelihood{};
    std::array<double, 3> entropy{};
    ppokit::heads::CategoricalLogProbabilityGradient(logits.data(), nullptr, 3, 0, likelihood.data());
    ppokit::heads::CategoricalEntropyGradient(logits.data(), nullptr, 3, entropy.data());
    for (std::size_t logit = 0; logit < 3; ++logit)
    {
        std::array<float, 3> plus = logits;
        std::array<float, 3> minus = logits;
        plus[logit] += Step;
        minus[logit] -= Step;
        double const width = 2.0 * static_cast<double>(Step);
        double const numericalLikelihood = (ppokit::heads::CategoricalLogProbability<double>(plus.data(), nullptr, 3, 0)
                                               - ppokit::heads::CategoricalLogProbability<double>(minus.data(), nullptr, 3, 0))
            / width;
        double const numericalEntropy = (ppokit::heads::CategoricalEntropy<double>(plus.data(), nullptr, 3)
                                            - ppokit::heads::CategoricalEntropy<double>(minus.data(), nullptr, 3))
            / width;
        Check(std::abs(likelihood[logit] - numericalLikelihood) < 1e-3,
            "d log p / d logit matches finite differences around 1e4");
        Check(std::abs(entropy[logit] - numericalEntropy) < 1e-3,
            "d entropy / d logit matches finite differences around 1e4");
    }
}

/** @brief Deterministic generator that counts the draws of each kind. */
struct CountingRandom final
{
    std::mt19937 engine{99};
    std::size_t normals = 0;
    std::size_t bernoullis = 0;
    std::size_t uniforms = 0;

    double Normal(double mean, double deviation)
    {
        ++normals;
        std::normal_distribution<double> distribution(mean, deviation);
        return distribution(engine);
    }
    bool Bernoulli(double probability)
    {
        ++bernoullis;
        std::bernoulli_distribution distribution(probability);
        return distribution(engine);
    }
    double Uniform()
    {
        ++uniforms;
        return ppokit::heads::UnitUniform<double>(engine);
    }
};

/**
 * @brief A mixed action: two Gaussian axes, one Bernoulli, a 3-way and a masked 4-way choice.
 * @details Action layout: [gaussian, categorical3, bernoulli, gaussian, categorical4].
 * Observation: [activity of action 3, four mask flags of action 4, unused].
 */
ActionHeads MixedHeads()
{
    ActionHeads heads;
    heads.gaussianAxes = {0, 3};
    heads.bernoulliAxes = {2};
    CategoricalComponent three;
    three.axis = 1;
    three.categories = 3;
    CategoricalComponent four;
    four.axis = 4;
    four.categories = 4;
    four.maskOffset = 1;
    heads.categorical = {three, four};
    ppokit::heads::ComponentActivity activity;
    activity.axis = 3;
    activity.feature = 0;
    activity.threshold = 0.5;
    activity.above = true;
    heads.activities.push_back(activity);
    return heads;
}

struct MixedOutputs final
{
    std::array<float, 2> means{0.2F, -0.7F};
    std::array<float, 2> logStd{-0.3F, 0.4F};
    std::array<float, 1> bernoulli{0.6F};
    std::array<float, 7> categorical{0.1F, 1.3F, -0.4F, 0.9F, -0.2F, 0.5F, 2.0F};

    HeadOutputs View() const noexcept
    {
        HeadOutputs outputs;
        outputs.gaussianMeans = means.data();
        outputs.gaussianLogStd = logStd.data();
        outputs.bernoulliLogits = bernoulli.data();
        outputs.categoricalLogits = categorical.data();
        return outputs;
    }
};

void MixedDistributionSamplesAndScores()
{
    ActionDistribution<double> distribution(MixedHeads(), 5, 6);
    Check(distribution.GaussianSize() == 2 && distribution.BernoulliSize() == 1
            && distribution.CategoricalComponents() == 2 && distribution.CategoricalLogits() == 7
            && distribution.OutputSize() == 10,
        "sizes of a mixed distribution");
    MixedOutputs const outputs;
    std::array<float, 6> const allActive{1.F, 1.F, 0.F, 1.F, 0.F, 0.F};
    std::array<float, 6> const gaussianOff{0.F, 1.F, 0.F, 1.F, 0.F, 0.F};
    CountingRandom random;
    std::array<float, 5> action{};
    for (std::size_t draw = 0; draw < 200; ++draw)
    {
        distribution.Bind(outputs.View(), allActive.data());
        double const sampled = distribution.Sample(random, action.data());
        Check(std::abs(sampled - distribution.LogProbability(action.data())) < 1e-12,
            "the log-probability of a sample equals its score");
        Check(action[1] >= 0.F && action[1] <= 2.F && action[1] == std::floor(action[1]),
            "a categorical action is a category number");
        Check(action[4] == 0.F || action[4] == 2.F, "a masked categorical action is an allowed category");
        Check(action[2] == 0.F || action[2] == 1.F, "a Bernoulli action is 0 or 1");
    }
    Check(random.normals == 400 && random.bernoullis == 200 && random.uniforms == 400,
        "each active component draws exactly once");

    distribution.Bind(outputs.View(), gaussianOff.data());
    std::size_t const normalsBefore = random.normals;
    distribution.Sample(random, action.data());
    Check(random.normals == normalsBefore + 1 && action[3] == 0.F, "an inactive component draws nothing and is zero");

    distribution.Bind(outputs.View(), allActive.data());
    distribution.Mode(action.data());
    Check(action[0] == 0.2F && action[3] == -0.7F && action[2] == 1.F && action[1] == 1.F && action[4] == 0.F,
        "the mode takes means, the likelier decision and the most likely allowed category");

    std::array<float, 5> forbidden{0.F, 1.F, 1.F, 0.F, 3.F};
    Check(Throws([&] { distribution.LogProbability(forbidden.data()); }), "a recorded forbidden category is refused");
    std::array<float, 5> fractional{0.F, 1.5F, 1.F, 0.F, 0.F};
    Check(Throws([&] { distribution.LogProbability(fractional.data()); }), "a fractional category is refused");
    std::array<float, 6> const noChoice{1.F, 0.F, 0.F, 0.F, 0.F, 0.F};
    distribution.Bind(outputs.View(), noChoice.data());
    Check(Throws([&] { distribution.Sample(random, action.data()); }), "sampling without any allowed category fails");
    Check(Throws([&] { distribution.Mode(action.data()); }), "the mode without any allowed category fails");
}

/** @brief surrogateWeight * log p(action) - entropyWeight * entropy, the loss Differentiate derives. */
double MixedLoss(ActionDistribution<double>& distribution, MixedOutputs const& outputs, float const* observation,
    float const* action, double surrogateWeight, double entropyWeight)
{
    distribution.Bind(outputs.View(), observation);
    double entropy = 0;
    distribution.Differentiate(action, 0.0, 0.0, 1.0, entropy);
    return surrogateWeight * distribution.LogProbability(action) - entropyWeight * entropy;
}

void MixedDistributionGradientsMatchFiniteDifferences()
{
    constexpr float Step = 1e-2F;
    constexpr double SurrogateWeight = -1.7;
    constexpr double EntropyWeight = 0.3;
    constexpr double Divisor = 4.0;
    ActionDistribution<double> distribution(MixedHeads(), 5, 6);
    MixedOutputs const outputs;
    std::array<float, 5> const action{0.35F, 2.F, 1.F, -0.1F, 0.F};
    for (float const activity : {1.F, 0.F})
    {
        std::array<float, 6> const observation{activity, 1.F, 0.F, 1.F, 0.F, 0.F};
        distribution.Bind(outputs.View(), observation.data());
        double entropy = 0;
        distribution.Differentiate(action.data(), SurrogateWeight, EntropyWeight, Divisor, entropy);
        std::vector<double> const means(distribution.MeanGradients(), distribution.MeanGradients() + 2);
        std::vector<double> const logStds(distribution.LogStdGradients(), distribution.LogStdGradients() + 2);
        std::vector<double> const bernoulli(distribution.BernoulliGradients(), distribution.BernoulliGradients() + 1);
        std::vector<double> const categorical(distribution.CategoricalGradients(),
            distribution.CategoricalGradients() + 7);

        // Central difference of the loss when `select` picks the head output to move.
        auto const derivative = [&](auto const& select) {
            MixedOutputs plus = outputs;
            MixedOutputs minus = outputs;
            select(plus) += Step;
            select(minus) -= Step;
            double const width = static_cast<double>(select(plus)) - static_cast<double>(select(minus));
            double const high =
                MixedLoss(distribution, plus, observation.data(), action.data(), SurrogateWeight, EntropyWeight);
            double const low =
                MixedLoss(distribution, minus, observation.data(), action.data(), SurrogateWeight, EntropyWeight);
            return (high - low) / width / Divisor;
        };
        for (std::size_t index = 0; index < 2; ++index)
        {
            Check(std::abs(means[index] - derivative([index](MixedOutputs& o) -> float& { return o.means[index]; }))
                    < 1e-3,
                "mean gradient matches finite differences");
            Check(std::abs(logStds[index] - derivative([index](MixedOutputs& o) -> float& { return o.logStd[index]; }))
                    < 1e-3,
                "log-std gradient matches finite differences");
        }
        Check(std::abs(bernoulli[0] - derivative([](MixedOutputs& o) -> float& { return o.bernoulli[0]; })) < 1e-3,
            "Bernoulli gradient matches finite differences");
        for (std::size_t index = 0; index < 7; ++index)
        {
            Check(std::abs(categorical[index]
                      - derivative([index](MixedOutputs& o) -> float& { return o.categorical[index]; }))
                    < 1e-3,
                "categorical gradient matches finite differences");
        }
        Check(categorical[4] == 0.0 && categorical[6] == 0.0, "forbidden categories receive a zero gradient");
        if (activity == 0.F)
        {
            Check(means[1] == 0.0 && logStds[1] == 0.0, "an inactive component receives zero gradients");
        }
    }
}

void InvalidHeadsAreRefused()
{
    ActionHeads duplicate = MixedHeads();
    duplicate.bernoulliAxes = {0};
    Check(Throws([&] { ActionDistribution<double>(duplicate, 5, 6); }), "an action produced twice is refused");
    ActionHeads missing = MixedHeads();
    missing.bernoulliAxes.clear();
    Check(Throws([&] { ActionDistribution<double>(missing, 5, 6); }), "an action without head is refused");
    ActionHeads single = MixedHeads();
    single.categorical[0].categories = 1;
    Check(Throws([&] { ActionDistribution<double>(single, 5, 6); }), "a one-category choice is refused");
    Check(Throws([&] { ActionDistribution<double>(MixedHeads(), 5, 4); }), "a mask past the observation is refused");
    ActionHeads outside = MixedHeads();
    outside.gaussianAxes = {0, 9};
    Check(Throws([&] { ActionDistribution<double>(outside, 5, 6); }), "an action index out of range is refused");
    Check(!Throws([] { ActionDistribution<float>(ppokit::heads::GaussianActionHeads(3), 3, 1); }),
        "Gaussian heads of every action are accepted");
}

/** @brief A float generator for the team scalar. */
struct FloatRandom final
{
    std::mt19937 engine{5};

    float Normal(float mean, float deviation)
    {
        std::normal_distribution<float> distribution(mean, deviation);
        return distribution(engine);
    }
    bool Bernoulli(float probability) { return Uniform() < probability; }
    float Uniform() { return ppokit::heads::UnitUniform<float>(engine); }
};

/**
 * @brief Two categorical components side by side at extreme logits, in the scalar of each
 *        learner: finite entropy and gradients, zero for the forbidden categories, and a
 *        state without any allowed category refused by every operation.
 */
template<typename Scalar, typename Random>
void ExtremeCategoricalComponents(char const* scalar)
{
    std::string const where = std::string(" (") + scalar + ")";
    ActionHeads heads;
    CategoricalComponent pair;
    pair.axis = 0;
    pair.categories = 2;
    CategoricalComponent masked;
    masked.axis = 1;
    masked.categories = 3;
    masked.maskOffset = 0;
    heads.categorical = {pair, masked};
    ActionDistribution<Scalar> distribution(heads, 2, 3);
    float const largest = std::numeric_limits<float>::max();
    std::array<float, 5> const logits{1e8F, 1e8F, largest, -largest, largest};
    HeadOutputs outputs;
    outputs.categoricalLogits = logits.data();
    std::array<float, 3> const observation{1.F, 1.F, 0.F};
    distribution.Bind(outputs, observation.data());

    Random random;
    std::array<float, 2> action{};
    Scalar const tolerance = std::is_same_v<Scalar, float> ? Scalar(1e-6) : Scalar(1e-14);
    for (std::size_t draw = 0; draw < 64; ++draw)
    {
        Scalar const sampled = distribution.Sample(random, action.data());
        // Category 0 of the second component is certain; the first is a fair coin.
        CheckText(action[1] == 0.F && std::abs(sampled + Scalar(std::log(2.0))) <= tolerance,
            "a sample of two components scores -log 2 and never takes a zero-probability category" + where);
        CheckText(distribution.LogProbability(action.data()) == sampled,
            "the score of a sample equals its sampled log-probability" + where);
    }
    Scalar entropy{};
    action = {1.F, 0.F};
    distribution.Differentiate(action.data(), Scalar(-0.8), Scalar(0.05), Scalar(4), entropy);
    std::vector<Scalar> const gradients(distribution.CategoricalGradients(), distribution.CategoricalGradients() + 5);
    CheckText(std::abs(entropy - Scalar(std::log(2.0))) <= tolerance,
        "the entropy of the components is the fair coin's, the certain choice adds nothing" + where);
    CheckText(AllFinite(gradients) && gradients[4] == Scalar(0)
            && std::abs(gradients[0] + gradients[1]) <= tolerance
            && std::abs(gradients[2] + gradients[3]) <= tolerance,
        "gradients of extreme components are finite, zero where forbidden, and sum to zero per component" + where);
    CheckText(std::abs(gradients[1] - Scalar(-0.8 * 0.5 / 4.0)) <= tolerance,
        "the chosen category of the fair coin takes weight x (1 - 1/2) / divisor" + where);

    // The improbable category recorded as the action: its likelihood is finite in double and
    // -infinity in float, and no gradient is NaN either way.
    action = {0.F, 1.F};
    Scalar const improbable = distribution.LogProbability(action.data());
    CheckText(improbable < Scalar(0) && !std::isnan(improbable),
        "the likelihood of a zero-probability action is not NaN" + where);
    entropy = Scalar(0);
    distribution.Differentiate(action.data(), Scalar(0), Scalar(0.05), Scalar(1), entropy);
    CheckText(AllFinite(std::vector<Scalar>(distribution.CategoricalGradients(), distribution.CategoricalGradients() + 5))
            && std::isfinite(entropy),
        "the entropy gradient next to a zero-probability action is finite" + where);

    std::array<float, 3> const noChoice{0.F, 0.F, 0.F};
    distribution.Bind(outputs, noChoice.data());
    CheckText(Throws([&] { distribution.Sample(random, action.data()); })
            && Throws([&] { distribution.Mode(action.data()); })
            && Throws([&] { distribution.LogProbability(action.data()); })
            && Throws([&] { distribution.Differentiate(action.data(), Scalar(1), Scalar(0), Scalar(1), entropy); }),
        "a state that allows no category is refused by every operation" + where);
}

} // namespace

int main()
{
    CategoricalValues();
    CategoricalStability();
    CategoricalMask();
    CategoricalGradientsMatchFiniteDifferences();
    CategoricalSamplingFollowsProbabilities();
    LargeEqualLogits();
    TranslationInvariance();
    OppositeExtremeLogits<float>("float");
    OppositeExtremeLogits<double>("double");
    UnrepresentableLogProbability();
    MasksAtExtremeLogits();
    LargeLogitGradientsMatchFiniteDifferences();
    MixedDistributionSamplesAndScores();
    MixedDistributionGradientsMatchFiniteDifferences();
    InvalidHeadsAreRefused();
    ExtremeCategoricalComponents<double, CountingRandom>("double");
    ExtremeCategoricalComponents<float, FloatRandom>("float");
    if (failures != 0)
    {
        std::cerr << failures << " action distribution check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit action distribution tests passed\n";
    return EXIT_SUCCESS;
}
