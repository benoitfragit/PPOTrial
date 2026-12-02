/**
 * @file PPOKit/src/editor/run_health.cpp
 * @brief Health cards of a run journal: latest values, trends and plain-word verdicts.
 */
#include "ppokit/editor/run_health.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <optional>

namespace ppokit::editor {
namespace {

/** @brief Relative change below which a trend is flat. */
constexpr double FlatShare = 0.05;
/** @brief Explained variance under which the critic is still far from the returns. */
constexpr double LearningCritic = 0.3;
/** @brief Clip fraction above which updates are mostly clipped. */
constexpr double HighClipFraction = 0.3;
/** @brief Approximate KL considered large when the run has no target. */
constexpr double DefaultKlLimit = 0.05;

std::optional<double> Value(runtime::NamedValues const& values, std::string const& name)
{
    for (auto const& [key, value] : values)
    {
        if (key == name)
        {
            return value;
        }
    }
    return std::nullopt;
}

/** @brief Values of one quantity per update, in update order (only the updates that have it). */
template<typename Read>
std::vector<double> Collect(runtime::RunLog const& log, Read read)
{
    std::vector<double> values;
    for (runtime::UpdateRecord const& update : log.updates)
    {
        if (std::optional<double> const value = read(update))
        {
            values.push_back(*value);
        }
    }
    return values;
}

/** @brief Mean of `count` values ending `fromEnd` values before the last one. */
std::optional<double> WindowMean(std::vector<double> const& values, std::size_t fromEnd, std::size_t count)
{
    if (values.size() < fromEnd + 1)
    {
        return std::nullopt;
    }
    std::size_t const end = values.size() - fromEnd;
    std::size_t const begin = end > count ? end - count : 0;
    double sum = 0.0;
    for (std::size_t index = begin; index < end; ++index)
    {
        sum += values[index];
    }
    return sum / static_cast<double>(end - begin);
}

Trend TrendOf(std::vector<double> const& values)
{
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    std::optional<double> const earlier = WindowMean(values, TrendDistance, HealthWindow);
    if (!recent || !earlier)
    {
        return Trend::Unknown;
    }
    double const scale = std::max({std::abs(*recent), std::abs(*earlier), 1e-9});
    double const change = (*recent - *earlier) / scale;
    if (change > FlatShare)
    {
        return Trend::Up;
    }
    if (change < -FlatShare)
    {
        return Trend::Down;
    }
    return Trend::Flat;
}

std::string Format(double value)
{
    char text[32];
    std::snprintf(text, sizeof text, "%.3g", value);
    return text;
}

/** @brief A card for a quantity whose latest value is not finite: always a problem. */
bool RejectNonFinite(HealthCard& card, double value)
{
    if (std::isfinite(value))
    {
        return false;
    }
    card.value = "not a number";
    card.health = Health::Problem;
    card.message = "The run produced a non-finite value: training has diverged. Restart from the last good "
                   "checkpoint with a lower learning rate.";
    return true;
}

/** @brief Returns per update, for the updates that ended episodes. */
std::vector<double> Returns(runtime::RunLog const& log)
{
    return Collect(log, [](runtime::UpdateRecord const& update) {
        return update.rewards.episodes > 0 ? std::optional<double>(update.rewards.episodeReturnMean) : std::nullopt;
    });
}

HealthCard ReturnCard(runtime::RunLog const& log)
{
    HealthCard card;
    card.title = "Episode return";
    std::vector<double> const returns = Returns(log);
    std::optional<double> const recent = WindowMean(returns, 0, HealthWindow);
    bool const recentEpisodes = std::any_of(
        log.updates.end() - static_cast<std::ptrdiff_t>(std::min(log.updates.size(), HealthWindow)),
        log.updates.end(), [](runtime::UpdateRecord const& update) { return update.rewards.episodes > 0; });
    if (!recent || !recentEpisodes)
    {
        card.value = "-";
        card.health = Health::Watch;
        card.message = "No episode ended in the last updates: episodes may be longer than a rollout, or the "
                       "task never ends them.";
        return card;
    }
    card.value = Format(*recent);
    if (RejectNonFinite(card, *recent))
    {
        return card;
    }
    card.trend = TrendOf(returns);
    switch (card.trend)
    {
    case Trend::Up:
        card.health = Health::Good;
        card.message = "Rising over the last 10 updates.";
        break;
    case Trend::Flat:
        card.health = Health::Good;
        card.message = "Stable over the last 10 updates: a plateau, or a curriculum stage being learned.";
        break;
    case Trend::Down:
        card.health = Health::Watch;
        card.message = "Falling over the last 10 updates: a harder curriculum stage, a weight change, or "
                       "updates that are too large (see the policy change).";
        break;
    case Trend::Unknown:
        card.health = Health::Unknown;
        card.message = "Needs about 15 updates to show a trend.";
        break;
    }
    return card;
}

std::vector<double> Metric(runtime::RunLog const& log, std::string const& name)
{
    return Collect(log, [&](runtime::UpdateRecord const& update) { return Value(update.ppo, name); });
}

std::optional<HealthCard> ExplainedVarianceCard(runtime::RunLog const& log)
{
    std::vector<double> const values = Metric(log, "explained_variance");
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    if (!recent)
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Critic accuracy";
    card.metric = "explained_variance";
    card.value = Format(*recent);
    if (RejectNonFinite(card, *recent))
    {
        return card;
    }
    card.trend = TrendOf(values);
    if (*recent < 0.0)
    {
        card.health = Health::Problem;
        card.message = "The critic predicts returns worse than a constant would: lower the critic learning "
                       "rate, or check the scale of the rewards.";
    }
    else if (*recent < LearningCritic)
    {
        card.health = Health::Watch;
        card.message = "The critic explains little of the returns yet: normal early on, a concern if it stays.";
    }
    else
    {
        card.health = Health::Good;
        card.message = "The critic follows the returns well.";
    }
    return card;
}

std::optional<HealthCard> PolicyChangeCard(runtime::RunLog const& log)
{
    // Owned learners journal the mean KL, Flight its largest minibatch KL.
    std::string name = "approx_kl";
    std::vector<double> values = Metric(log, name);
    if (values.empty())
    {
        name = "max_approx_kl";
        values = Metric(log, name);
    }
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    if (!recent)
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Policy change";
    card.metric = name;
    card.value = Format(*recent);
    if (RejectNonFinite(card, *recent))
    {
        return card;
    }
    card.trend = TrendOf(values);
    double const target = Value(log.header.settings, "target_kl").value_or(0.0);
    double const limit = target > 0.0 ? target : DefaultKlLimit;
    std::string const reference = target > 0.0 ? "the target KL (" + Format(target) + ")" : "0.05";
    if (*recent > 2.0 * limit)
    {
        card.health = Health::Problem;
        card.message = "Updates move the policy far more than " + reference + ": lower the actor learning rate "
                       "or the epochs.";
    }
    else if (*recent > limit)
    {
        card.health = Health::Watch;
        card.message = "Updates move the policy a little more than " + reference + ".";
    }
    else
    {
        card.health = Health::Good;
        card.message = "Updates move the policy by a healthy amount (below " + reference + ").";
    }
    return card;
}

std::optional<HealthCard> ClipCard(runtime::RunLog const& log)
{
    std::vector<double> const values = Metric(log, "clip_fraction");
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    if (!recent)
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Clipped samples";
    card.metric = "clip_fraction";
    char text[32];
    std::snprintf(text, sizeof text, "%.0f %%", 100.0 * *recent);
    card.value = text;
    if (RejectNonFinite(card, *recent))
    {
        return card;
    }
    card.trend = TrendOf(values);
    if (*recent > HighClipFraction)
    {
        card.health = Health::Watch;
        card.message = "Many samples hit the clip range: the policy outruns its data. Lower the actor learning "
                       "rate or the epochs.";
    }
    else
    {
        card.health = Health::Good;
        card.message = "Few samples hit the clip range.";
    }
    return card;
}

std::optional<HealthCard> SkipCard(runtime::RunLog const& log)
{
    std::vector<double> const values = Metric(log, "actor_kl_skips");
    if (values.empty())
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Skipped actor steps";
    card.metric = "actor_kl_skips";
    double const last = values.back();
    card.value = Format(last);
    card.trend = TrendOf(values);
    if (last > 0.0)
    {
        card.health = Health::Watch;
        card.message = "The KL guard skipped actor steps in the last update: the policy tried to move too far.";
    }
    else
    {
        card.health = Health::Good;
        card.message = "No actor step skipped by the KL guard in the last update.";
    }
    return card;
}

char const* TrendWords(Trend trend) noexcept
{
    switch (trend)
    {
    case Trend::Up:
        return "rising over the last 10 updates";
    case Trend::Flat:
        return "steady over the last 10 updates";
    case Trend::Down:
        return "falling over the last 10 updates";
    case Trend::Unknown:
        break;
    }
    return "too early for a trend";
}

/** @brief A question whose statistic is not finite: training has diverged, whatever the question. */
void SayDiverged(LearningQuestion& question)
{
    question.health = Health::Problem;
    question.verdict = "Diverged: restart from the last good checkpoint with a lower learning rate.";
    question.setting = "actor_learning_rate";
}

std::optional<LearningQuestion> PaceQuestion(runtime::RunLog const& log)
{
    std::string klName = "approx_kl";
    std::vector<double> klValues = Metric(log, klName);
    if (klValues.empty())
    {
        klName = "max_approx_kl";
        klValues = Metric(log, klName);
    }
    std::optional<double> const kl = WindowMean(klValues, 0, HealthWindow);
    std::optional<double> const clip = WindowMean(Metric(log, "clip_fraction"), 0, HealthWindow);
    if (!kl && !clip)
    {
        return std::nullopt;
    }
    LearningQuestion question;
    question.question = "Is the policy changing at a safe pace?";
    question.technical = kl && clip ? "approximate KL, clip fraction" : kl ? "approximate KL" : "clip fraction";
    double const target = Value(log.header.settings, "target_kl").value_or(0.0);
    double const limit = target > 0.0 ? target : DefaultKlLimit;
    char const* const limitName = target > 0.0 ? "target " : "the usual limit ";
    if (kl)
    {
        LearningFigure figure;
        figure.metric = klName;
        figure.text = Format(*kl) + " \xC2\xB7 " + (*kl <= limit ? "within " : "above ") + limitName + Format(limit);
        figure.reference = limit;
        figure.referenceLabel = target > 0.0 ? "target KL" : "usual limit";
        question.figures.push_back(std::move(figure));
    }
    if (clip)
    {
        char text[48];
        std::snprintf(text, sizeof text, "%.0f %% \xC2\xB7 %s 30 %%", 100.0 * *clip, *clip <= HighClipFraction ? "under" : "above");
        LearningFigure figure;
        figure.metric = "clip_fraction";
        figure.text = text;
        figure.reference = HighClipFraction;
        figure.referenceLabel = "30 %";
        question.figures.push_back(std::move(figure));
    }
    bool const finite = (!kl || std::isfinite(*kl)) && (!clip || std::isfinite(*clip));
    if (!finite)
    {
        SayDiverged(question);
    }
    else if (kl && *kl > 2.0 * limit)
    {
        question.health = Health::Problem;
        question.verdict = "Too large: lower the learning rate.";
        question.setting = "actor_learning_rate";
    }
    else if (kl && *kl > limit)
    {
        question.health = Health::Watch;
        question.verdict = "A little large: lower the learning rate if it lasts.";
        question.setting = "actor_learning_rate";
    }
    else if (clip && *clip > HighClipFraction)
    {
        question.health = Health::Watch;
        question.verdict = "Many samples are clipped: lower the learning rate.";
        question.setting = "actor_learning_rate";
    }
    else
    {
        question.health = Health::Good;
        question.verdict = !kl ? "Few samples are clipped." : target > 0.0 ? "Within target." : "Within the usual limit.";
    }
    return question;
}

std::optional<LearningQuestion> ExplorationQuestion(runtime::RunLog const& log)
{
    std::vector<double> const values = Metric(log, "entropy");
    std::optional<double> const entropy = WindowMean(values, 0, HealthWindow);
    if (!entropy)
    {
        return std::nullopt;
    }
    LearningQuestion question;
    question.question = "Is it still exploring?";
    question.technical = "entropy";
    Trend const trend = TrendOf(values);
    LearningFigure figure;
    figure.metric = "entropy";
    figure.text = Format(*entropy) + " \xC2\xB7 " + TrendWords(trend);
    question.figures.push_back(std::move(figure));
    if (!std::isfinite(*entropy))
    {
        SayDiverged(question);
        return question;
    }
    switch (trend)
    {
    case Trend::Up:
        question.health = Health::Good;
        question.verdict = "Yes: it explores more than ten updates ago.";
        break;
    case Trend::Flat:
        question.health = Health::Good;
        question.verdict = "Yes: exploration is steady.";
        break;
    case Trend::Down:
        // Less exploration is the normal course of a policy that improves, and a concern for one that does not.
        if (TrendOf(Returns(log)) == Trend::Up)
        {
            question.health = Health::Good;
            question.verdict = "Less, as the return rises: the policy is getting sure of itself.";
        }
        else
        {
            question.health = Health::Watch;
            question.verdict = "Less and less, while the return does not rise: raise the exploration.";
            question.setting = "entropy_coefficient";
        }
        break;
    case Trend::Unknown:
        question.health = Health::Unknown;
        question.verdict = "Too early to say: a trend needs about 15 updates.";
        break;
    }
    return question;
}

std::optional<LearningQuestion> CriticQuestion(runtime::RunLog const& log)
{
    std::optional<double> const explained = WindowMean(Metric(log, "explained_variance"), 0, HealthWindow);
    std::vector<double> const losses = Metric(log, "value_loss");
    std::optional<double> const loss = WindowMean(losses, 0, HealthWindow);
    if (!explained && !loss)
    {
        return std::nullopt;
    }
    LearningQuestion question;
    question.question = "Does the critic predict the return?";
    question.technical = explained && loss ? "explained variance, value loss" : explained ? "explained variance" : "value loss";
    if (explained)
    {
        LearningFigure figure;
        figure.metric = "explained_variance";
        char share[48];
        std::snprintf(share, sizeof share, "explains %.0f %% of the return", 100.0 * *explained);
        figure.text = Format(*explained) + " \xC2\xB7 " + (*explained < 0.0 ? "worse than a constant" : share);
        figure.reference = 0.0;
        figure.referenceLabel = "zero";
        question.figures.push_back(std::move(figure));
    }
    if (loss)
    {
        LearningFigure figure;
        figure.metric = "value_loss";
        figure.text = Format(*loss) + " \xC2\xB7 " + TrendWords(TrendOf(losses));
        question.figures.push_back(std::move(figure));
    }
    bool const finite = (!explained || std::isfinite(*explained)) && (!loss || std::isfinite(*loss));
    if (!finite)
    {
        SayDiverged(question);
    }
    else if (!explained)
    {
        question.health = Health::Unknown;
        question.verdict = "This run journals no explained variance: the value loss should fall.";
    }
    else if (*explained < 0.0)
    {
        question.health = Health::Problem;
        question.verdict = "No, worse than a constant would: lower the critic learning rate.";
        question.setting = "critic_learning_rate";
    }
    else if (*explained < LearningCritic)
    {
        question.health = Health::Watch;
        question.verdict = "Not yet: normal early on, a concern if it stays.";
    }
    else
    {
        question.health = Health::Good;
        question.verdict = "Yes.";
    }
    return question;
}

/** @brief "policy change, clipped samples": the titles of the cards with this verdict, in lower case. */
std::string TitlesWith(std::vector<HealthCard> const& cards, Health health)
{
    std::string titles;
    for (HealthCard const& card : cards)
    {
        if (card.health != health)
        {
            continue;
        }
        std::string title = card.title;
        if (!title.empty())
        {
            title[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(title[0])));
        }
        titles += (titles.empty() ? "" : ", ") + title;
    }
    return titles;
}

} // namespace

std::vector<HealthCard> RunHealth(runtime::RunLog const& log)
{
    std::vector<HealthCard> cards;
    if (log.updates.empty())
    {
        return cards;
    }
    cards.push_back(ReturnCard(log));
    for (auto const& card : {ExplainedVarianceCard(log), PolicyChangeCard(log), ClipCard(log), SkipCard(log)})
    {
        if (card)
        {
            cards.push_back(*card);
        }
    }
    return cards;
}

std::string FormatDuration(double seconds)
{
    char text[32];
    if (!std::isfinite(seconds) || seconds < 0.0)
    {
        return "-";
    }
    auto const total = static_cast<long long>(seconds + 0.5);
    if (total < 60)
    {
        std::snprintf(text, sizeof text, "%lld s", total);
    }
    else if (total < 3600)
    {
        std::snprintf(text, sizeof text, "%lld min", total / 60);
    }
    else if (total < 86400)
    {
        std::snprintf(text, sizeof text, "%lld h %02lld", total / 3600, (total % 3600) / 60);
    }
    else
    {
        std::snprintf(text, sizeof text, "%lld d %lld h", total / 86400, (total % 86400) / 3600);
    }
    return text;
}

Health OverallHealth(std::vector<HealthCard> const& cards) noexcept
{
    Health overall = Health::Good;
    for (HealthCard const& card : cards)
    {
        if (card.health == Health::Problem)
        {
            return Health::Problem;
        }
        if (card.health == Health::Watch)
        {
            overall = Health::Watch;
        }
    }
    return overall;
}

RunSummary SummariseRun(std::vector<HealthCard> const& cards)
{
    RunSummary summary;
    if (cards.empty())
    {
        summary.headline = "Too early to say.";
        summary.sentence = "The run has not finished an update yet.";
        return summary;
    }
    Health const overall = OverallHealth(cards);
    if (overall != Health::Good)
    {
        // The first card of the worst verdict says what to look at first.
        auto const worst = std::find_if(cards.begin(), cards.end(),
            [overall](HealthCard const& card) { return card.health == overall; });
        summary.health = overall;
        summary.headline = std::string(overall == Health::Problem ? "Needs attention: " : "Worth a look: ")
            + TitlesWith(cards, overall) + ".";
        summary.sentence = worst->message;
        return summary;
    }
    // The return is the first card: without its trend nothing says yet that the run learns.
    HealthCard const& first = cards.front();
    if (first.health == Health::Unknown)
    {
        summary.headline = "Too early to say.";
        summary.sentence = first.message;
        return summary;
    }
    summary.health = Health::Good;
    summary.headline = "Going well.";
    summary.sentence = first.trend == Trend::Up
        ? "The return keeps rising and every check is green. Nothing to change."
        : "The return is stable and every check is green: a plateau, or a curriculum stage being learned.";
    return summary;
}

std::vector<LearningQuestion> LearningQuestions(runtime::RunLog const& log)
{
    std::vector<LearningQuestion> questions;
    for (auto const& question : {PaceQuestion(log), ExplorationQuestion(log), CriticQuestion(log)})
    {
        if (question)
        {
            questions.push_back(*question);
        }
    }
    return questions;
}

} // namespace ppokit::editor
