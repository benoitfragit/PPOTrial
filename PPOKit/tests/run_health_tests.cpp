/**
 * @file PPOKit/tests/run_health_tests.cpp
 * @brief Health cards of a run journal: verdicts, trends, missing data, durations; the
 *        summary line of a run and the questions its PPO statistics answer.
 */
#include "ppokit/editor/run_health.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief A journal of `updates` updates where `metric(update)` gives each PPO value. */
template<typename Metric>
runtime::RunLog Journal(std::size_t updates, Metric metric, double targetKl = 0.02)
{
    runtime::RunLog log;
    log.header.task = "health";
    log.header.settings = {{"target_kl", targetKl}};
    for (std::size_t update = 1; update <= updates; ++update)
    {
        runtime::UpdateRecord record;
        record.update = update;
        record.rewards.episodes = 3;
        metric(update, record);
        log.updates.push_back(record);
    }
    return log;
}

editor::HealthCard const* Card(std::vector<editor::HealthCard> const& cards, std::string const& title)
{
    for (editor::HealthCard const& card : cards)
    {
        if (card.title == title)
        {
            return &card;
        }
    }
    return nullptr;
}

void HealthyRun()
{
    auto const log = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"explained_variance", 0.8}, {"approx_kl", 0.01}, {"clip_fraction", 0.1},
            {"actor_kl_skips", 0.0}};
    });
    auto const cards = editor::RunHealth(log);
    Check(cards.size() == 5, "a run with every statistic has five cards");
    editor::HealthCard const* const reward = Card(cards, "Episode return");
    Check(reward != nullptr && reward->trend == editor::Trend::Up && reward->health == editor::Health::Good,
        "a rising return is good");
    Check(reward != nullptr && reward->value == "28", "the return shown is the mean of the last 5 updates");
    Check(editor::OverallHealth(cards) == editor::Health::Good, "a healthy run is good overall");
    editor::HealthCard const* const kl = Card(cards, "Policy change");
    Check(kl != nullptr && kl->message.find("target KL (0.02)") != std::string::npos, "the KL verdict names the target");
}

void ProblemRun()
{
    auto const log = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 100.0 - static_cast<double>(update);
        record.ppo = {{"explained_variance", -0.5}, {"approx_kl", 0.09}, {"clip_fraction", 0.45},
            {"actor_kl_skips", 3.0}};
    });
    auto const cards = editor::RunHealth(log);
    Check(Card(cards, "Episode return")->health == editor::Health::Watch, "a falling return is worth a look");
    Check(Card(cards, "Critic accuracy")->health == editor::Health::Problem,
        "a negative explained variance is a problem");
    Check(Card(cards, "Policy change")->health == editor::Health::Problem, "a KL above twice the target is a problem");
    Check(Card(cards, "Clipped samples")->health == editor::Health::Watch, "heavy clipping is worth a look");
    Check(Card(cards, "Skipped actor steps")->health == editor::Health::Watch, "skipped actor steps are worth a look");
    Check(editor::OverallHealth(cards) == editor::Health::Problem, "the worst card decides overall");
}

void EdgeCases()
{
    Check(editor::RunHealth(runtime::RunLog{}).empty(), "no update: no card");

    auto noEpisodes = Journal(8, [](std::size_t, runtime::UpdateRecord& record) {
        record.rewards.episodes = 0;
        record.ppo = {{"max_approx_kl", 0.001}};
    });
    auto const cards = editor::RunHealth(noEpisodes);
    Check(cards.size() == 2, "only the quantities the run journals get a card");
    Check(Card(cards, "Episode return")->health == editor::Health::Watch, "no finished episode is worth a look");
    Check(Card(cards, "Policy change") != nullptr && Card(cards, "Policy change")->metric == "max_approx_kl",
        "Flight's largest KL stands in for the mean KL");

    auto const young = Journal(4, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
    });
    Check(editor::RunHealth(young).front().trend == editor::Trend::Unknown, "a trend needs enough updates");

    auto const diverged = Journal(6, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"explained_variance", std::numeric_limits<double>::quiet_NaN()}};
    });
    Check(Card(editor::RunHealth(diverged), "Critic accuracy")->health == editor::Health::Problem,
        "a non-finite value is a problem");

    auto const noTarget = Journal(6, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"approx_kl", 0.04}};
    }, 0.0);
    Check(Card(editor::RunHealth(noTarget), "Policy change")->health == editor::Health::Good,
        "without a target, 0.05 is the reference");
}

editor::LearningQuestion const* Question(std::vector<editor::LearningQuestion> const& questions, std::string const& start)
{
    for (editor::LearningQuestion const& question : questions)
    {
        if (question.question.find(start) == 0)
        {
            return &question;
        }
    }
    return nullptr;
}

/** @brief The summary line: green with nothing to do, the cards to look at, or too early. */
void Summaries()
{
    auto const healthy = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"explained_variance", 0.8}, {"approx_kl", 0.01}, {"clip_fraction", 0.1}};
    });
    editor::RunSummary const good = editor::SummariseRun(editor::RunHealth(healthy));
    Check(good.health == editor::Health::Good && good.headline == "Going well."
            && good.sentence == "The return keeps rising and every check is green. Nothing to change.",
        "a healthy run goes well, with nothing to change: " + good.headline + " " + good.sentence);

    auto const plateau = Journal(30, [](std::size_t, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 12.0;
        record.ppo = {{"approx_kl", 0.01}};
    });
    editor::RunSummary const flat = editor::SummariseRun(editor::RunHealth(plateau));
    Check(flat.health == editor::Health::Good && flat.sentence.find("The return is stable") == 0,
        "a stable return goes well too, and the sentence says it is a plateau");

    auto const troubled = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"explained_variance", -0.5}, {"approx_kl", 0.09}, {"clip_fraction", 0.45}};
    });
    auto const cards = editor::RunHealth(troubled);
    editor::RunSummary const bad = editor::SummariseRun(cards);
    Check(bad.health == editor::Health::Problem && bad.headline == "Needs attention: critic accuracy, policy change."
            && bad.sentence == Card(cards, "Critic accuracy")->message,
        "the worst cards are named and the first one speaks: " + bad.headline);

    auto const clipped = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"approx_kl", 0.01}, {"clip_fraction", 0.45}};
    });
    editor::RunSummary const watch = editor::SummariseRun(editor::RunHealth(clipped));
    Check(watch.health == editor::Health::Watch && watch.headline == "Worth a look: clipped samples.",
        "a card worth a look is named: " + watch.headline);

    auto const young = Journal(4, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
    });
    editor::RunSummary const early = editor::SummariseRun(editor::RunHealth(young));
    Check(early.health == editor::Health::Unknown && early.headline == "Too early to say."
            && early.sentence.find("15 updates") != std::string::npos,
        "a run without a trend yet says it is too early");
    editor::RunSummary const none = editor::SummariseRun({});
    Check(none.health == editor::Health::Unknown && none.headline == "Too early to say.", "no card: too early");
}

/** @brief The three questions of Learning: verdict first, the value with its meaning, the setting to change. */
void Questions()
{
    auto const healthy = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"explained_variance", 0.82}, {"approx_kl", 0.009}, {"clip_fraction", 0.12}, {"entropy", 1.4},
            {"value_loss", 0.5}, {"policy_loss", -0.01}};
    });
    auto const questions = editor::LearningQuestions(healthy);
    Check(questions.size() == 3, "a run with every statistic answers three questions");
    editor::LearningQuestion const* const pace = Question(questions, "Is the policy changing");
    Check(pace != nullptr && pace->health == editor::Health::Good && pace->verdict == "Within target."
            && pace->setting.empty() && pace->technical == "approximate KL, clip fraction",
        "a KL under the target is within target, with nothing to change");
    Check(pace != nullptr && pace->figures.size() == 2 && pace->figures[0].metric == "approx_kl"
            && pace->figures[0].text == "0.009 \xC2\xB7 within target 0.02" && pace->figures[0].reference == 0.02
            && pace->figures[0].referenceLabel == "target KL"
            && pace->figures[1].text == "12 % \xC2\xB7 under 30 %" && pace->figures[1].reference == 0.3,
        "every number comes with its meaning and its threshold");
    editor::LearningQuestion const* const exploring = Question(questions, "Is it still exploring");
    Check(exploring != nullptr && exploring->health == editor::Health::Good
            && exploring->verdict == "Yes: exploration is steady."
            && exploring->figures[0].text == "1.4 \xC2\xB7 steady over the last 10 updates",
        "a steady entropy still explores");
    editor::LearningQuestion const* const critic = Question(questions, "Does the critic");
    Check(critic != nullptr && critic->health == editor::Health::Good && critic->verdict == "Yes."
            && critic->figures.size() == 2
            && critic->figures[0].text == "0.82 \xC2\xB7 explains 82 % of the return" && critic->figures[0].reference == 0.0
            && critic->figures[1].metric == "value_loss",
        "a critic that explains the return answers yes");

    auto const troubled = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 50.0;
        record.ppo = {{"explained_variance", -0.5}, {"approx_kl", 0.09}, {"clip_fraction", 0.45},
            {"entropy", 3.0 - 0.1 * static_cast<double>(update)}};
    });
    auto const bad = editor::LearningQuestions(troubled);
    Check(Question(bad, "Is the policy changing")->health == editor::Health::Problem
            && Question(bad, "Is the policy changing")->verdict == "Too large: lower the learning rate."
            && Question(bad, "Is the policy changing")->setting == "actor_learning_rate"
            && Question(bad, "Is the policy changing")->figures[0].text == "0.09 \xC2\xB7 above target 0.02",
        "a KL above twice the target is too large, and the verdict names the setting to lower");
    Check(Question(bad, "Is it still exploring")->health == editor::Health::Watch
            && Question(bad, "Is it still exploring")->setting == "entropy_coefficient",
        "entropy falling while the return does not rise points at the exploration setting");
    Check(Question(bad, "Does the critic")->health == editor::Health::Problem
            && Question(bad, "Does the critic")->setting == "critic_learning_rate"
            && Question(bad, "Does the critic")->figures[0].text == "-0.5 \xC2\xB7 worse than a constant",
        "a critic worse than a constant points at its learning rate");

    auto const narrowing = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"entropy", 3.0 - 0.1 * static_cast<double>(update)}};
    });
    auto const sure = editor::LearningQuestions(narrowing);
    Check(sure.size() == 1 && sure[0].health == editor::Health::Good && sure[0].setting.empty()
            && sure[0].verdict.find("as the return rises") != std::string::npos,
        "entropy falling as the return rises is the normal course; only the journaled statistics get a question");

    auto const slightly = Journal(30, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"max_approx_kl", 0.03}, {"clip_fraction", 0.1}};
    });
    auto const little = editor::LearningQuestions(slightly);
    Check(little.size() == 1 && little[0].health == editor::Health::Watch && little[0].figures[0].metric == "max_approx_kl"
            && little[0].verdict == "A little large: lower the learning rate if it lasts.",
        "a KL a little above the target is worth a look; Flight's largest KL stands in for the mean");

    auto const clipped = Journal(30, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"approx_kl", 0.04}, {"clip_fraction", 0.45}};
    }, 0.0);
    auto const many = editor::LearningQuestions(clipped);
    Check(many[0].health == editor::Health::Watch && many[0].verdict == "Many samples are clipped: lower the learning rate."
            && many[0].figures[0].text == "0.04 \xC2\xB7 within the usual limit 0.05"
            && many[0].figures[1].text == "45 % \xC2\xB7 above 30 %",
        "without a target 0.05 is the limit, and heavy clipping alone is worth a look");

    auto const young = Journal(4, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"entropy", 1.0}, {"explained_variance", 0.1}};
    });
    auto const early = editor::LearningQuestions(young);
    Check(Question(early, "Is it still exploring")->health == editor::Health::Unknown
            && Question(early, "Does the critic")->health == editor::Health::Watch
            && Question(early, "Does the critic")->verdict == "Not yet: normal early on, a concern if it stays.",
        "a young run: no trend for the entropy yet, a critic still learning");

    auto const diverged = Journal(6, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"approx_kl", std::numeric_limits<double>::quiet_NaN()}};
    });
    Check(editor::LearningQuestions(diverged)[0].health == editor::Health::Problem
            && editor::LearningQuestions(diverged)[0].verdict.find("Diverged") == 0,
        "a non-finite statistic says the training diverged");
    Check(editor::LearningQuestions(runtime::RunLog{}).empty(), "no update: no question");
}

void Durations()
{
    Check(editor::FormatDuration(42.4) == "42 s", "seconds");
    Check(editor::FormatDuration(125.0) == "2 min", "minutes");
    Check(editor::FormatDuration(3.0 * 3600.0 + 5.0 * 60.0) == "3 h 05", "hours and minutes");
    Check(editor::FormatDuration(2.0 * 86400.0 + 4.0 * 3600.0) == "2 d 4 h", "days and hours");
    Check(editor::FormatDuration(-1.0) == "-", "a negative duration is not shown");
}

} // namespace

int main()
{
    HealthyRun();
    ProblemRun();
    EdgeCases();
    Summaries();
    Questions();
    Durations();
    if (failures != 0)
    {
        std::cerr << failures << " run health check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "run health checks passed\n";
    return EXIT_SUCCESS;
}
