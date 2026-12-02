/**
 * @file PPOKit/tests/loaded_model_tests.cpp
 * @brief The studio's "model loaded" line: read from ppokit-run's own report, never guessed.
 */
#include "ppokit/editor/loaded_model.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using ppokit::editor::LoadedModelTracker;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void ReadsTheReportedIdentity()
{
    LoadedModelTracker tracker;
    Check(!tracker.Model(), "no model before the program reports one");
    tracker.Read("> ppokit-run eval --project . --model BEST");
    tracker.Read("BEST of 'validation': update 870.");
    tracker.Read("Model BEST  C:\\My Projects\\t6\\checkpoints\\best\\validation\\policy.ppokit");
    Check(!tracker.Model(), "the model line alone is not an identity");
    tracker.Read("SHA-256 00d13803d680a3f36b2b620889bf15e87c6855524bd471ef96b083567024ade7  update 870  contract "
                 "t6texan2@8-centreline1200");
    Check(tracker.Model().has_value(), "the two lines give the loaded model");
    auto const& model = *tracker.Model();
    Check(model.role == "BEST" && model.update == "870"
            && model.file == "C:\\My Projects\\t6\\checkpoints\\best\\validation\\policy.ppokit"
            && model.sha256 == "00d13803d680a3f36b2b620889bf15e87c6855524bd471ef96b083567024ade7",
        "role, file (spaces kept), digest and update are those the program printed");
    tracker.Read("Environment /build/flight_environment.so");
    Check(tracker.Model().has_value() && tracker.Model()->role == "BEST", "later lines keep the model");

    LoadedModelTracker unknownUpdate;
    unknownUpdate.Read("Model CUSTOM  /tmp/policy.ppokit");
    unknownUpdate.Read("SHA-256 abcdef  update unknown  contract x");
    Check(unknownUpdate.Model() && unknownUpdate.Model()->update == "unknown" && unknownUpdate.Model()->role == "CUSTOM",
        "an unknown update is reported as such");
    Check(ppokit::editor::DescribeLoadedModel(*unknownUpdate.Model())
            == "CUSTOM, update unknown, SHA-256 abcdef  policy.ppokit",
        "a short digest is shown whole");
    Check(ppokit::editor::DescribeLoadedModel(model) == "BEST, update 870, SHA-256 00d13803d680...  policy.ppokit",
        "the status line names the role, the update, the digest start and the file");
}

void NeverShowsAStaleOrPartialModel()
{
    LoadedModelTracker tracker;
    tracker.Read("Model BEST  /models/best/policy.ppokit");
    tracker.Read("SHA-256 1111  update 5  contract x");
    Check(tracker.Model() && tracker.Model()->role == "BEST", "first run reports BEST");
    tracker.StartRun();
    Check(!tracker.Model(), "a new run forgets the model of the previous one");
    tracker.Read("Model LATEST  /models/latest/policy.ppokit");
    tracker.Read("resolved policy SHA-256 mismatch at /models/latest/policy.ppokit");
    Check(!tracker.Model(), "a model whose digest line never came is not shown");
    tracker.Read("SHA-256 2222  update 6  contract x");
    Check(!tracker.Model(), "a digest line without its model line is ignored");
    tracker.Read("Modelling the scene");
    tracker.Read("Model   ");
    tracker.Read("SHA-256 3333  update 7");
    Check(!tracker.Model(), "lines that only look like the report are ignored");
}

} // namespace

int main()
{
    ReadsTheReportedIdentity();
    NeverShowsAStaleOrPartialModel();
    if (failures != 0)
    {
        std::cerr << failures << " loaded model check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit loaded model tests passed\n";
    return EXIT_SUCCESS;
}
