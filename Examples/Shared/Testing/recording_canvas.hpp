// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Testing/recording_canvas.hpp
 * @brief The viewer's drawing table without a window: a test reads what a view drew.
 * @details Header-only; the test links PPOKit::View.
 */
#pragma once

#include "ppokit/view/view_abi.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ppo::shared::testing {

/** @brief What a view drew in one frame. */
struct Recording final
{
    std::vector<std::string> texts;
    std::vector<std::array<float, 2>> textPlaces; /**< x and y of each text, in pixels. */
    std::vector<std::array<float, 2>> outlines;   /**< Width and height of each rectangle that is not filled. */
    std::size_t circles = 0;
    std::size_t triangles2d = 0;
    std::size_t scenes = 0;                /**< Calls of begin3d. */
    std::array<float, 3> cameraPosition{}; /**< Of the last scene. */
    std::array<float, 3> cameraTarget{};
    std::size_t lines3d = 0;
    std::size_t triangles3d = 0;
    std::map<PpokitColor, std::vector<std::array<float, 3>>> corners3d; /**< Of the 3D triangles, by colour. */
    std::size_t modelLoads = 0;
    std::size_t modelsDrawn = 0;

    /** @brief The recording a drawing function is called for. */
    static Recording& Of(void* context) { return *static_cast<Recording*>(context); }
};

/** @brief The table of a 1280 x 720 window whose functions fill `recording`; every function is present. */
inline PpokitDraw RecordingDraw(Recording& recording)
{
    PpokitDraw draw{};
    draw.context = &recording;
    draw.width = 1280.F;
    draw.height = 720.F;
    draw.clear = [](void*, PpokitColor) {};
    draw.line2d = [](void*, float, float, float, float, float, PpokitColor) {};
    draw.circle2d = [](void* context, float, float, float, int, PpokitColor) { ++Recording::Of(context).circles; };
    draw.rectangle2d = [](void* context, float, float, float width, float height, int filled, PpokitColor) {
        if (filled == 0)
        {
            Recording::Of(context).outlines.push_back({width, height});
        }
    };
    draw.text2d = [](void* context, char const* text, float x, float y, float, PpokitColor) {
        Recording::Of(context).texts.emplace_back(text);
        Recording::Of(context).textPlaces.push_back({x, y});
    };
    draw.begin3d = [](void* context, float const* position, float const* target, float const*, float) {
        ++Recording::Of(context).scenes;
        std::copy_n(position, 3, Recording::Of(context).cameraPosition.begin());
        std::copy_n(target, 3, Recording::Of(context).cameraTarget.begin());
    };
    draw.end3d = [](void*) {};
    draw.line3d = [](void* context, float const*, float const*, PpokitColor) { ++Recording::Of(context).lines3d; };
    draw.sphere3d = [](void*, float const*, float, PpokitColor) {};
    draw.box3d = [](void*, float const*, float const*, PpokitColor) {};
    draw.grid3d = [](void*, int, float) {};
    draw.loadModel = [](void* context, char const*) {
        ++Recording::Of(context).modelLoads;
        return std::int32_t{0};
    };
    draw.drawModel = [](void* context, std::int32_t, float const*, PpokitColor) {
        ++Recording::Of(context).modelsDrawn;
    };
    draw.triangle2d = [](void* context, float, float, float, float, float, float, PpokitColor) {
        ++Recording::Of(context).triangles2d;
    };
    draw.triangle3d = [](void* context, float const* a, float const* b, float const* c, PpokitColor color) {
        ++Recording::Of(context).triangles3d;
        for (float const* corner : {a, b, c})
        {
            Recording::Of(context).corners3d[color].push_back({corner[0], corner[1], corner[2]});
        }
    };
    // A fixed-width font: a character is half as wide as its size.
    draw.measureText = [](void*, char const* text, float size) {
        return static_cast<float>(std::string(text).size()) * size * 0.5F;
    };
    return draw;
}

/** @brief What the view of a ppokit::view::ViewerSession draws now. */
template<typename Session>
Recording Rendered(Session& session)
{
    Recording recording;
    session.Render(RecordingDraw(recording));
    return recording;
}

/** @brief The first text that starts with `prefix`; empty when there is none. */
inline std::string TextStartingWith(Recording const& recording, std::string const& prefix)
{
    auto const text = std::find_if(recording.texts.begin(), recording.texts.end(),
        [&prefix](std::string const& candidate) { return candidate.compare(0, prefix.size(), prefix) == 0; });
    return text == recording.texts.end() ? std::string{} : *text;
}

/** @brief Whether a text starts with `prefix`. */
inline bool Drew(Recording const& recording, std::string const& prefix)
{
    return !TextStartingWith(recording, prefix).empty();
}

} // namespace ppo::shared::testing
