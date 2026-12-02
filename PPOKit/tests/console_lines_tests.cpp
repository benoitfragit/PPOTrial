/**
 * @file PPOKit/tests/console_lines_tests.cpp
 * @brief Sorting of the console lines: evaluations, warnings, good news, the studio's own
 *        lines, and the search.
 */
#include "ppokit/editor/console_lines.hpp"

#include <iostream>
#include <string>

namespace {

using ppokit::editor::ClassifyConsoleLine;
using ppokit::editor::ConsoleLine;
using ppokit::editor::ConsoleLineContains;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void Sorting()
{
    // The lines ppokit-run writes for a campaign (PrintCampaign) and for the BEST.
    ConsoleLine const promoted = ClassifyConsoleLine(
        "evaluation 'validation' at update 4200: 20 episodes, passed, new BEST  [stopped.rate 0.95 ok]");
    Check(promoted.evaluation && promoted.good && !promoted.warning && !promoted.command,
        "a campaign that passed and promoted its policy is an evaluation and good news");
    ConsoleLine const passed = ClassifyConsoleLine("evaluation 'validation': 20 episodes, passed  [stopped.rate 0.93 ok]");
    Check(passed.evaluation && passed.good, "a campaign that passed is good news");
    ConsoleLine const missed = ClassifyConsoleLine(
        "evaluation 'validation' at update 4000: 20 episodes, not passed  [stopped.rate 0.89 not met]");
    Check(missed.evaluation && !missed.good && !missed.warning,
        "a campaign that did not pass is an evaluation, neither good news nor a warning");
    ConsoleLine const best = ClassifyConsoleLine("BEST of 'validation': update 4200.");
    Check(best.evaluation && !best.good, "the line that names the BEST is about evaluations");
    Check(!ClassifyConsoleLine("the best return so far is 12").evaluation, "\"best\" in a sentence is not the BEST policy");

    ConsoleLine const update = ClassifyConsoleLine("update 4210  return 29.1  kl 0.009  entropy -3.14");
    Check(!update.evaluation && !update.warning && !update.good && !update.command, "an update line is a plain line");

    Check(ClassifyConsoleLine("Warning: the rollout was truncated").warning, "a warning is one, whatever its case");
    Check(ClassifyConsoleLine("error: network.json: unknown block").warning, "an error is a warning to look at");
    Check(ClassifyConsoleLine("the task has no Gaussian action: training refused").warning, "a refusal is a warning");
    Check(ClassifyConsoleLine("! scenario.json: parse error at line 3").warning, "what the studio reports itself is a warning");
    ConsoleLine const failedCampaign = ClassifyConsoleLine("evaluation 'validation': failed to load the policy, passed 0");
    Check(failedCampaign.warning && !failedCampaign.good, "a line that says both failed and passed is not good news");

    ConsoleLine const started = ClassifyConsoleLine("> ppokit-run train --project T6");
    Check(started.command && !started.warning, "the command the studio started is its own line");
    ConsoleLine const ended = ClassifyConsoleLine("< exit code 0");
    Check(ended.command && !ended.warning, "a program that ended well is not a warning");
    ConsoleLine const crashed = ClassifyConsoleLine("< exit code 3");
    Check(crashed.command && crashed.warning, "a program that ended with a failure code is a warning");
    ConsoleLine const nothing = ClassifyConsoleLine("");
    Check(!nothing.command && !nothing.evaluation && !nothing.warning && !nothing.good, "an empty line is nothing");
}

void Search()
{
    Check(ConsoleLineContains("update 4210  return 29.1", ""), "an empty search matches every line");
    Check(ConsoleLineContains("Evaluation 'validation': passed", "VALIDATION"), "the search ignores the case");
    Check(!ConsoleLineContains("update 4210", "update 4211"), "a text the line does not hold does not match");
    Check(!ConsoleLineContains("", "x"), "an empty line holds no text");
}

} // namespace

int main()
{
    Sorting();
    Search();
    if (failures != 0)
    {
        std::cerr << failures << " console line check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit console lines tests passed\n";
    return 0;
}
