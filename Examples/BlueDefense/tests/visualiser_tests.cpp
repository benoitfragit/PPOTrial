// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/visualiser_tests.cpp
 * @brief The BlueDefense Visualiseur end to end: play and training send world frames to BlueView.
 * @details Copies of the BluePatrol project whose observer sends to this test's port: the
 * production actor plays one episode while the test receives the frames, then renders the
 * last one on a recording canvas; a separate fresh graph-backend training also sends frames.
 */
#include "check.hpp"
#include "end_to_end.hpp"
#include "recording_canvas.hpp"

#include "ppokit/view/view_library.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

namespace {

namespace fs = std::filesystem;
using namespace ppo::shared::testing;
using Library = std::shared_ptr<ppokit::view::ViewLibrary const>;

/**
 * @brief A copy of BluePatrol and of the shared settings it reads (at the same relative place),
 *        whose Visualiseur sends to `port` at its highest rate.
 * @return The project folder.
 */
fs::path CopyProject(fs::path const& root, int port)
{
    fs::path const project = root / "Examples" / "BlueDefense" / "projects" / "BluePatrol";
    fs::create_directories(project);
    fs::create_directories(root / "Examples" / "Shared");
    fs::copy(PPO_BLUEDEFENSE_PROJECT, project, fs::copy_options::recursive);
    fs::copy(PPO_SHARED_SETTINGS, root / "Examples" / "Shared" / "settings", fs::copy_options::recursive);
    EditJson(project / "network.json", [port](Json& network) {
        network["observers"]["nodes"]["watch"]["config"] = {{"port", port}, {"rate", 240}};
    });
    EditJson(project / "project.json", [](Json& document) {
        document["libraries"] = {{"environment", BLUE_ENVIRONMENT_LIBRARY}, {"network", BLUE_GRAPH_NETWORK_LIBRARY}};
    });
    return project;
}

/** @brief Checks that the view draws the world of `scenario`: its teams, its zones and its limits. */
void CheckScene(Recording const& drawn, Json const& scenario)
{
    Json const& defense = scenario.at("blueDefense");
    std::size_t const blues = defense.at("blueTeam").at("activeCount").get<std::size_t>();
    std::size_t const reds = defense.at("redTeam").at("activeCount").get<std::size_t>();
    std::string const counts = TextStartingWith(drawn, "blues ");
    Check(counts.find("/" + std::to_string(blues) + "   reds ") != std::string::npos
            && counts.find("/" + std::to_string(reds) + "   objective") != std::string::npos,
        "the view counts the scenario's blues and reds: " + counts);
    Check(drawn.circles >= 1 + blues, "the view draws the objective and the blues");
    auto const drew = [&drawn](std::string const& text) {
        return std::find(drawn.texts.begin(), drawn.texts.end(), text) != drawn.texts.end();
    };
    Check(drew("DEFENDED AREA"), "the view draws the defended area");
    Check(drew("L") && (blues < 2 || drew("W1")), "the view draws the role badges (L, W1...)");

    // The enabled restricted zones of the scenario, at least (a friendly one may be spawned).
    std::size_t zones = 0;
    for (Json const& item : defense.at("restrictedZones").at("items"))
    {
        zones += item.value("enabled", true) ? 1U : 0U;
    }
    std::size_t const at = counts.find("zones ");
    Check(at != std::string::npos && std::stoul(counts.substr(at + 6)) >= zones,
        "the view counts the world's restricted zones: " + counts);

    // Until moved, the view fits the outer failure rectangle (95 % of the limiting side).
    bool const fitted = std::any_of(drawn.outlines.begin(), drawn.outlines.end(),
        [](std::array<float, 2> const& outline) {
            return Near(outline[0], 0.95F * 1280.F, 1.0) || Near(outline[1], 0.95F * 720.F, 1.0);
        });
    Check(fitted, "the view fits the outer failure rectangle");
}

/** @brief The production actor plays an episode and the view draws its last frame. */
void TestPlay(Library const& library, fs::path const& root)
{
    ppokit::view::ViewerSession session(library, "", 0);
    Check(std::string(session.ViewName()) == "blue", "the BlueDefense view is the DLL's view");
    Recording const waiting = Rendered(session);
    Check(!waiting.texts.empty() && waiting.texts[0].find("waiting") == 0, "the view says it waits");

    fs::path const project = CopyProject(root, session.Port());
    // Paced (5 ms a step): the watch sends at most `rate` frames a second of wall time,
    // and an episode played as fast as possible lasts a fraction of a second.
    int const code = RunWhileReceiving("play --episodes 1 --realtime --step-seconds 0.005"
        " --policy checkpoints/shared/best/policy.ppokit --project \"" + project.string() + "\"", session);
    Check(code == 0, "ppokit-run plays BluePatrol with its Visualiseur");
    Check(session.Received() > 100, "the frames of the episode arrive in UDP");

    CheckScene(Rendered(session), ReadJson(project / "config" / "scenario.json"));
}

/** @brief A fresh training of the graph network publishes the frames of its world. */
void TestTraining(Library const& library, fs::path const& root)
{
    ppokit::view::ViewerSession session(library, "", 0);
    fs::path const project = CopyProject(root, session.Port());
    EditJson(project / "training.json", [](Json& training) {
        training["ppo"]["rollout_steps"] = 256;
        training["ppo"]["minibatch"] = 256;
        training["ppo"]["epochs"] = 1;
    });
    int const code = RunWhileReceiving("train --fresh --updates 1 --project \"" + project.string() + "\"", session);
    Check(code == 0, "fresh graph training completes");
    Check(session.Received() > 0 && Rendered(session).circles > 0,
        "BluePatrol training sends world frames that the view renders");
}

} // namespace

int main()
{
    return Run("BlueDefense Visualiseur", [] {
        ScratchFolder const scratch("blue-visualiser");
        Library const library = ppokit::view::ViewLibrary::Open(BLUE_VISUALISER_LIBRARY);
        TestPlay(library, scratch.Path() / "play");
        TestTraining(library, scratch.Path() / "train");
    });
}
