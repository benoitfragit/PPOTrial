/**
 * @file PPOKit/include/ppokit/editor/run_health.hpp
 * @brief "Is my run going well?": a few health cards read from a run journal.
 * @details Each card is one quantity of the latest updates (episode return, explained
 * variance, policy change, clipping, skipped actor steps), its trend over the last ten
 * updates and a verdict in plain words. The thresholds are rules of thumb that say where
 * to look, not proofs: only an evaluation on independent seeds says a policy learned.
 * No GUI: the studio draws the cards, the tests check the verdicts.
 */
#pragma once

#include "ppokit/runtime/run_log.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief Verdict of a card. */
enum class Health : std::uint8_t
{
    Good,
    Watch,
    Problem,
    /** @brief Not enough updates yet to say. */
    Unknown,
};

/** @brief Direction of a quantity over the last ten updates. */
enum class Trend : std::uint8_t
{
    Up,
    Flat,
    Down,
    Unknown,
};

struct HealthCard final
{
    /** @brief Short title, e.g. "Episode return". */
    std::string title;
    /** @brief Latest value, formatted for display. */
    std::string value;
    Trend trend = Trend::Unknown;
    Health health = Health::Unknown;
    /** @brief What it means, in one sentence. */
    std::string message;
    /** @brief Journal metric behind the card (help entry), empty for the episode return. */
    std::string metric;
};

/** @brief Updates averaged for the latest value, and distance of the trend comparison. */
inline constexpr std::size_t HealthWindow = 5;
inline constexpr std::size_t TrendDistance = 10;

/** @brief The cards of a run, in display order; quantities the run does not journal have no card. */
std::vector<HealthCard> RunHealth(runtime::RunLog const& log);

/** @brief "45 s", "12 min", "3 h 05", "2 d 4 h". */
std::string FormatDuration(double seconds);

/** @brief The worst verdict of `cards` (Good for none). */
Health OverallHealth(std::vector<HealthCard> const& cards) noexcept;

/** @brief The whole run in one line: how it goes, and what the cards say about it. */
struct RunSummary final
{
    Health health = Health::Unknown;
    /** @brief "Going well.", "Worth a look: policy change.", "Needs attention: critic accuracy.", "Too early to say." */
    std::string headline;
    /** @brief One or two sentences: what holds, or what to look at first. */
    std::string sentence;
};

/**
 * @brief Sums the cards of a run up in one line.
 * @param cards The cards of RunHealth.
 * @return Green when every card is, amber with the titles of the cards to look at otherwise,
 *         and "too early" while the return has no trend yet.
 */
RunSummary SummariseRun(std::vector<HealthCard> const& cards);

/** @brief One statistic behind a learning question: its latest value and what it means. */
struct LearningFigure final
{
    /** @brief Journal metric ("approx_kl"): the key of its curve and of its help entry. */
    std::string metric;
    /** @brief The value with its meaning: "0.009 · within target 0.02". */
    std::string text;
    /** @brief A level the curve is compared with (the target KL, zero for the critic), if any. */
    std::optional<double> reference;
    /** @brief Name of that level on the curve ("target KL"). */
    std::string referenceLabel;
};

/** @brief One question a training statistic answers, with its verdict. */
struct LearningQuestion final
{
    /** @brief "Is the policy changing at a safe pace?" */
    std::string question;
    /** @brief The technical name of what answers it: "approximate KL, clip fraction". */
    std::string technical;
    Health health = Health::Unknown;
    /** @brief The answer first: "Within target.", "Too large: lower the learning rate." */
    std::string verdict;
    /** @brief PPO parameter the verdict says to change ("actor_learning_rate"); empty when there is none. */
    std::string setting;
    /** @brief The statistics of the journal behind the answer, in display order. */
    std::vector<LearningFigure> figures;
};

/**
 * @brief The questions the PPO statistics of a run answer, at most three: the pace of the
 *        policy (approximate KL, clip fraction), exploration (entropy) and the critic
 *        (explained variance, value loss).
 * @details Same rules of thumb as the cards: values are means over the last HealthWindow
 * updates, trends compare with TrendDistance updates earlier.
 * @param log A run journal.
 * @return The questions whose statistics the run journals, in display order.
 */
std::vector<LearningQuestion> LearningQuestions(runtime::RunLog const& log);

} // namespace ppokit::editor
