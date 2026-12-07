/**
 * @file PPOKit/tests/live_weights_tests.cpp
 * @brief Live reward weights: the studio's draft, the request it builds for the control
 *        channel, the run's answer (applied, refused, or meant for another request) and the
 *        weights in force read back from the journal.
 */
#include "ppokit/editor/live_weights.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/weight_request.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>

namespace {

using namespace ppokit;
using State = editor::LiveWeights::State;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

runtime::RunHeader Header()
{
    runtime::RunHeader header;
    header.task = "flight";
    header.channels = {{"Path", "Path", 1.0}, {"Crash", "Crash", -10.0}};
    return header;
}

void RoundTrip(std::filesystem::path const& journal)
{
    runtime::RunLogWriter writer(journal, Header());

    editor::LiveWeights weights;
    Check(!weights.SendLive().has_value() && weights.Status() == State::Idle, "no journal yet: nothing to send");
    weights.Sync(runtime::LoadRunLog(journal));
    Check(weights.Channels() == 2 && weights.Current(1) == -10.0 && !weights.AnyEdited(), "starts from the journal");
    Check(!weights.SendLive().has_value() && weights.Status() == State::Idle, "no edited channel: nothing to send");
    weights.SetDraft(1, -20.0);
    weights.SetDraft(0, 1.0);
    Check(weights.Edited(1) && !weights.Edited(0), "only a changed weight counts as edited");

    std::optional<runtime::WeightRequest> const request = weights.SendLive();
    Check(request && request->weights.size() == 1 && request->weights[0].first == 1
            && request->weights[0].second == -20.0 && weights.Status() == State::Pending,
        "the request lists only the edited channel, and waits for the run");
    if (!request)
    {
        return;
    }

    // An answer to another request is not ours.
    weights.Receive({request->id + 1, true, "Applied to another request."});
    Check(weights.Status() == State::Pending, "an answer with another id does not answer the request");

    // The run, at its next update boundary.
    writer.WriteWeights({4, {1.0, -10.0}, {1.0, -20.0}});
    weights.Receive({request->id, true, "Applied from update 4."});
    weights.Sync(runtime::LoadRunLog(journal));
    Check(weights.Status() == State::Applied && weights.Message() == "Applied from update 4.", "the answer is read");
    Check(weights.Current(1) == -20.0 && !weights.AnyEdited(), "the applied weight is now the one in force");

    // A late copy of the answer changes nothing once the request is answered.
    weights.Receive({request->id, false, "Refused."});
    Check(weights.Status() == State::Applied, "a request is answered once");

    // A request the run refuses keeps the draft, and the next request has its own id.
    weights.SetDraft(0, 3.0);
    std::optional<runtime::WeightRequest> const second = weights.SendLive();
    Check(second && second->id != request->id && second->weights.size() == 1 && second->weights[0].first == 0,
        "the next request has a new id");
    if (!second)
    {
        return;
    }
    weights.Receive({second->id, false, "The run is stopping."});
    Check(weights.Status() == State::Refused && weights.Message() == "The run is stopping."
            && weights.Edited(0) && weights.Draft(0) == 3.0 && weights.Current(0) == 1.0,
        "a refusal says why and keeps the edit");
    weights.Discard();
    Check(!weights.AnyEdited() && weights.Draft(0) == 1.0, "Discard goes back to the weights in force");
}

} // namespace

int main()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_live_weights_tests";
    std::error_code ignored;
    std::filesystem::remove_all(folder, ignored);
    std::filesystem::create_directories(folder);
    try
    {
        RoundTrip(folder / "metrics.jsonl");
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::filesystem::remove_all(folder, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " live weights check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit live weights tests passed\n";
    return EXIT_SUCCESS;
}
