/**
 * @file paired_duels.hpp
 * @brief Two legs on the same initial world, interleaved with independent scripted checks.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ppo::examples::cloudbreak {

/** @brief One-sided exact sign test on decisive pairs. Equal scores carry no evidence. */
inline double PairedSignProbability(std::uint32_t wins, std::uint32_t losses) noexcept
{
    if (wins == 0)
    {
        return 1.0;
    }
    // Sum the smaller tail, starting at its largest term to avoid underflow for long suites.
    double const n = static_cast<double>(wins) + losses;
    bool const complement = wins <= losses;
    std::uint32_t const last = complement ? wins - 1 : losses;
    double term = std::exp(std::lgamma(n + 1.0) - std::lgamma(last + 1.0)
        - std::lgamma(n - last + 1.0) - n * std::log(2.0));
    double probability = term;
    for (std::uint32_t k = last; k > 0; --k)
    {
        term *= k / (n - k + 1.0);
        probability += term;
    }
    return std::clamp(complement ? 1.0 - probability : probability, 0.0, 1.0);
}

/** @brief Evaluation only. A complete block plays Blue, Red, then the script. */
class PairedDuels final
{
public:
    /** @brief A trailing single episode is scripted. Only continuous campaigns can qualify. */
    void Start(std::uint32_t index, std::uint32_t total, std::uint32_t draw) noexcept
    {
        if (index == 0)
        {
            *this = PairedDuels{};
            continuous_ = true;
        }
        continuous_ = continuous_ && index == completed_;
        last_ = index + 1 == total;
        returning_ = continuous_ && index % BlockSize == 1;
        duel_ = returning_ || (index % BlockSize == 0 && !last_);
        // A single match is useful for a replay but never provides promotion evidence.
        if (total == 1)
        {
            duel_ = true;
        }
        if (!returning_)
        {
            draw_ = draw;
        }
    }

    /** @brief Record exactly once at termination, from the candidate's perspective. */
    void Finish(double score) noexcept
    {
        ++completed_;
        if (returning_)
        {
            double const points = firstScore_ + score;
            if (points > 1.0)
            {
                ++wins_;
            }
            else if (points < 1.0)
            {
                ++losses_;
            }
        }
        else if (duel_)
        {
            firstScore_ = score;
        }
    }

    bool Active() const noexcept { return continuous_; }
    bool Duel() const noexcept { return duel_; }
    bool ReturnLeg() const noexcept { return returning_; }
    std::uint32_t Draw() const noexcept { return draw_; }
    bool Last() const noexcept { return last_; }
    double Probability() const noexcept { return continuous_ ? PairedSignProbability(wins_, losses_) : 1.0; }

private:
    static constexpr std::uint32_t BlockSize = 3;
    std::uint32_t draw_ = 0;
    std::uint32_t completed_ = 0;
    std::uint32_t wins_ = 0;
    std::uint32_t losses_ = 0;
    double firstScore_ = 0.0;
    bool continuous_ = false;
    bool returning_ = false;
    bool duel_ = false;
    bool last_ = false;
};

} // namespace ppo::examples::cloudbreak
