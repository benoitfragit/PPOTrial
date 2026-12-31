// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/tests/visualiser_tests.cpp
 * @brief The Airspace Visualiseur end to end: ppokit-run plays RLSNA and RLMission, the world
 *        row reaches airspace_watch, its frames arrive in UDP and AirspaceView draws the scene.
 * @details Copies of the projects (with their versioned models) whose observer sends to this
 * test's port; the production policy plays one episode while the test receives the frames,
 * then renders the last one on a recording canvas: the work area, the aircraft of the scene
 * (triangles), the controlled aircraft's rings and the line of data.
 */
#include "check.hpp"
#include "end_to_end.hpp"
#include "recording_canvas.hpp"

#include "ppokit/view/view_library.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

namespace {

namespace fs = std::filesystem;
using namespace ppo::shared::testing;

/** @brief The environment and network DLLs of a project, by family. */
struct Libraries final
{
    char const* environment;
    char const* network;
};

/**
 * @brief A copy of the family's project (with its versioned models) and of the shared
 *        settings it reads (at the same relative place), whose Visualiseur sends to `port`.
 * @return The project folder.
 */
fs::path CopyProject(fs::path const& root, std::string const& family, Libraries const& libraries, int port)
{
    fs::path const airspace(PPO_AIRSPACE_FOLDER);
    fs::path const folder = root / "Examples" / "Airspace" / "projects" / family;
    fs::create_directories(folder);
    fs::create_directories(root / "Examples" / "Shared");
    fs::copy(airspace / "projects" / family, folder, fs::copy_options::recursive);
    fs::copy(PPO_SHARED_SETTINGS, root / "Examples" / "Shared" / "settings", fs::copy_options::recursive);
    EditJson(folder / "network.json", [port](Json& network) {
        network["observers"]["nodes"]["watch"]["config"] = {{"port", port}, {"rate", 240}};
    });
    EditJson(folder / "project.json", [&libraries](Json& project) {
        project["libraries"] = {{"environment", libraries.environment}, {"network", libraries.network}};
    });
    return folder;
}

/**
 * @brief Plays episodes of a family's project with a policy and checks the view of the last frame.
 * @param episodes Episodes to play (the Playground's random episodes can be short).
 * @param aircraft Aircraft of the scene (the view draws a glyph and its shadow for each).
 */
void CheckFamily(std::shared_ptr<ppokit::view::ViewLibrary const> const& library, fs::path const& root,
    std::string const& family, Libraries const& libraries, std::string const& policy, int episodes,
    std::size_t aircraft)
{
    ppokit::view::ViewerSession session(library, "", 0);
    Check(std::string(session.ViewName()) == "airspace", "the Airspace view is the DLL's view");
    Recording const waiting = Rendered(session);
    Check(!waiting.texts.empty() && waiting.texts[0].find("waiting") == 0, "the view says it waits");

    fs::path const project = CopyProject(root / family, family, libraries, session.Port());
    // Paced: the watch sends at most `rate` frames a second of wall time.
    int const code = RunWhileReceiving("play --episodes " + std::to_string(episodes)
        + " --realtime --step-seconds 0.002 --policy \"" + policy + "\" --project \"" + project.string() + "\"", session);
    Check(code == 0, "ppokit-run plays " + family + " with its Visualiseur");
    Check(session.Received() > 10, family + ": the frames of the episodes arrive in UDP");

    Recording const drawn = Rendered(session);
    Check(Drew(drawn, "Work Area"), family + ": the view draws the work area");
    Check(Drew(drawn, "aircraft alive: "), family + ": the view counts the aircraft");
    Check(Drew(drawn, "controlled: Pk "), family + ": the view shows the controlled aircraft's data");
    Check(drawn.triangles2d >= 2 * aircraft, family + ": the view draws the scene's aircraft (shadow and glyph)");
    Check(drawn.circles >= 2, family + ": the view rings the controlled aircraft");
}

} // namespace

int main()
{
    return Run("Airspace Visualiseur", [] {
        ScratchFolder const scratch("airspace-visualiser");
        fs::path const& root = scratch.Path();
        auto const library = ppokit::view::ViewLibrary::Open(AIRSPACE_VISUALISER_LIBRARY);
        // RLSNA plays the evaluator's first case: the interceptor and its target.
        CheckFamily(library, root, "RLSNA", {RLSNA_ENVIRONMENT_LIBRARY, NETWORK_LIBRARY},
            (root / "RLSNA/Examples/Airspace/projects/RLSNA/checkpoints/best/policy.ppokit").string(), 1, 2);
        // RLMission plays Playground episodes with its latest policy: its aircraft and a red one.
        CheckFamily(library, root, "RLMission", {RLMISSION_ENVIRONMENT_LIBRARY, NETWORK_LIBRARY},
            (root / "RLMission/Examples/Airspace/projects/RLMission/checkpoints/latest/policy.ppokit").string(), 3, 2);
    });
}
