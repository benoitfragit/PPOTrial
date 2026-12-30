// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/Visualiser/cloudbreak_visualiser.cpp
 * @brief The Cloudbreak Visualiseur: an observer block of network.json that sends the world
 *        ports, and the 3D view ppokit-viewer draws them with.
 * @details The view reads the world ports only (RL/Environment/world_ports.hpp): it never sees the
 * game's internal state. The scene is in the first row of a frame, and each row carries the
 * lidar of its own Blue. It shows the arena, the aircraft of both camps with their hit
 * points, the patrols' racetracks, the objectives, the hostile zones, the tracers and the
 * missiles, and, when it follows a Blue with the chase camera, that Blue's lidar.
 *
 * A frame is drawn in three passes: the 3D world (arena, patrols, zones, objectives, bullets,
 * missiles, aircraft, lidar), then the text labels, placed by projecting each aircraft with the
 * same camera, then the head-up text. Aircraft and projectiles are drawn larger than life,
 * otherwise they would be invisible at the scale of the arena.
 *
 * Three cameras, changed with the right mouse button:
 * - overview: the whole arena from above its south edge;
 * - chase: behind the aircraft chosen with a left click (drag to look around it);
 * - free: an orbit around the centre of the arena (drag to turn, wheel to zoom).
 *
 * Axes of the viewer: x = east, y = north, z = up. They are the world frame of the game
 * (north, east, up) with its first two axes swapped, because the viewer's 3D camera is
 * right-handed: east is then to the right of someone looking north, as it should be.
 *
 * The view also plays replays (ppokit-viewer --replay): a replay's ports carry the names of
 * the world groups, the names this observer sends them under.
 */
#include "world_ports.hpp"

#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace world = ppo::examples::cloudbreak::world;
using ppokit::sdk::Call;
using ppokit::sdk::Config;
using ppokit::sdk::Manifest;
using ppokit::sdk::Shapes;

constexpr float Pi = 3.14159265F; ///< Pi, single precision.

/** @brief Sends the world ports it is wired to, under the names of task.json's world groups. */
class CloudbreakWatch final : public ppokit::sdk::Component
{
public:
    /** @brief Declares one input per world group, the observer role and the "port" and "rate" settings. */
    static Manifest Describe()
    {
        Manifest manifest("cloudbreak_watch", 1);
        manifest.Input("scene", {world::SceneValues})
            .Input("aircraft", {world::AircraftValues})
            .Input("patrols", {world::PatrolValues})
            .Input("objectives", {world::ObjectiveValues})
            .Input("zones", {world::ZoneValues})
            .Input("tracers", {world::TracerValues})
            .Input("missiles", {world::MissileValues})
            .Input("lidar", {world::LidarValues});
        manifest.Observer();
        manifest.Integer("port", 47002, 1024, 65535).Number("rate", 30.0, 1.0, 240.0);
        return manifest;
    }

    /** @brief Opens the sender of the frames with the sizes of the world groups. */
    CloudbreakWatch(Config const& config, Shapes const&, std::uint64_t)
        : sender_(config,
              {{"scene", world::SceneValues}, {"aircraft", world::AircraftValues},
                  {"patrols", world::PatrolValues}, {"objectives", world::ObjectiveValues},
                  {"zones", world::ZoneValues}, {"tracers", world::TracerValues}, {"missiles", world::MissileValues},
                  {"lidar", world::LidarValues}})
    {
    }

    /** @brief Sends the inputs of this call as a frame. */
    void Forward(Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_; ///< Frames towards the viewer.
};

/** @brief A point or a direction in the viewer's axes (east, north, up). */
struct Point final
{
    float east = 0.F; ///< Metres east.
    float north = 0.F; ///< Metres north.
    float up = 0.F; ///< Metres up.
};

/** @brief Sum of two vectors. */
Point operator+(Point a, Point b) noexcept
{
    return {a.east + b.east, a.north + b.north, a.up + b.up};
}

/** @brief Difference of two vectors. */
Point operator-(Point a, Point b) noexcept
{
    return {a.east - b.east, a.north - b.north, a.up - b.up};
}

/** @brief Vector times a scalar. */
Point operator*(Point a, float scale) noexcept
{
    return {a.east * scale, a.north * scale, a.up * scale};
}

/** @brief Scalar product. */
float Dot(Point a, Point b) noexcept
{
    return a.east * b.east + a.north * b.north + a.up * b.up;
}

/** @brief Vector product, right-handed in (east, north, up). */
Point Cross(Point a, Point b) noexcept
{
    return {a.north * b.up - a.up * b.north, a.up * b.east - a.east * b.up, a.east * b.north - a.north * b.east};
}

/** @brief Unit vector; north for a vector too short to have a direction. */
Point Normalized(Point a) noexcept
{
    float const length = std::sqrt(Dot(a, a));
    if (length < 1e-6F)
    {
        return {0.F, 1.F, 0.F};
    }
    return a * (1.F / length);
}

/** @brief The camera of a frame, and the projection the view uses to pick and to label. */
struct Camera final
{
    Point position{};          ///< Eye, m.
    Point target{};            ///< Point looked at, m.
    float fovyDegrees = 55.F;  ///< Vertical field of view, degrees.

    /** @brief Pixel of a point; false when it is behind the camera. */
    bool Project(Point point, float width, float height, float& x, float& y) const noexcept
    {
        constexpr float NearPlane = 1.F;
        Point const forward = Normalized(target - position);
        Point const right = Normalized(Cross(forward, Point{0.F, 0.F, 1.F}));
        Point const upward = Cross(right, forward);
        Point const offset = point - position;
        float const depth = Dot(offset, forward);
        if (depth < NearPlane)
        {
            return false;
        }
        float const halfHeight = std::tan(0.5F * fovyDegrees * Pi / 180.F);
        float const aspect = width / height;
        x = 0.5F * width * (1.F + Dot(offset, right) / (depth * halfHeight * aspect));
        y = 0.5F * height * (1.F - Dot(offset, upward) / (depth * halfHeight));
        return true;
    }
};

/** @brief Camera in use; the right button cycles in this order. */
enum class CameraMode : int
{
    Overview, ///< Whole arena, from the south.
    Chase, ///< Behind the followed aircraft.
    Free, ///< Orbit around the centre.
};

/** @brief Name shown in the head-up text. */
char const* CameraName(CameraMode mode) noexcept
{
    switch (mode)
    {
    case CameraMode::Overview: return "overview";
    case CameraMode::Chase: return "chase";
    case CameraMode::Free: return "free";
    }
    return "overview";
}

/** @brief One aircraft of the frame shown (angles in radians, position in the viewer's axes, m). */
struct ShownAircraft final
{
    bool present = false; ///< The slot holds an aircraft.
    bool alive = false; ///< Not lost.
    bool red = false; ///< Red camp.
    bool leader = false; ///< Leads its patrol.
    bool firing = false; ///< Fired at this step.
    Point position{}; ///< Position, m.
    float roll = 0.F; ///< Bank, rad.
    float pitch = 0.F; ///< Pitch, rad.
    float heading = 0.F; ///< Heading clockwise from north, rad.
    int hitPoints = 0; ///< Hit points left.
};

/** @brief Colours of the view, RGBA. */
constexpr PpokitColor Sky = 0x101820FFU;
constexpr PpokitColor Ground = 0x2C3A2CFFU; ///< Grid and height lines.
constexpr PpokitColor ArenaEdge = 0x8090A0FFU; ///< Edges of the arena box.
constexpr PpokitColor BlueColor = 0x4DA3FFFFU; ///< Blue camp.
constexpr PpokitColor RedColor = 0xFF5A4DFFU; ///< Red camp.
constexpr PpokitColor LostColor = 0x707070FFU; ///< Lost aircraft or objective.
constexpr PpokitColor LeaderColor = 0xFFD84DFFU; ///< Fin of a leader.
constexpr PpokitColor PatrolTrack = 0x5F8FBFFFU; ///< Racetracks.
constexpr PpokitColor ZoneColor = 0xC04060FFU; ///< Hostile zones.
constexpr PpokitColor TracerColor = 0xFFF0A0FFU; ///< Bullets and gun flashes.
constexpr PpokitColor MissileColor = 0xFF9030FFU; ///< Missiles.
constexpr PpokitColor LidarColor = 0x60E0A0FFU; ///< Lidar rays.
constexpr PpokitColor TextColor = 0xE8E8E8FFU; ///< Head-up text.
constexpr PpokitColor SelectionColor = 0xFFFFFFFFU; ///< Followed aircraft.

/** @brief The 3D view of a Cloudbreak game. */
class CloudbreakView final
{
public:
    /** @brief Name under which the view is registered. */
    static char const* Name() { return "cloudbreak"; }

    /** @brief No setting. */
    explicit CloudbreakView(std::string const& /*configJson*/) {}

    /** @brief Keeps the scene (the first row) and the lidar of the Blue followed (its own row). */
    void Receive(ppokit::view::Frame const& frame)
    {
        ppokit::view::Frame::Port const* const scene = frame.Find("scene");
        ppokit::view::Frame::Port const* const aircraft = frame.Find("aircraft");
        if (scene == nullptr || aircraft == nullptr || scene->size != world::SceneValues
            || aircraft->size != world::AircraftValues || frame.agents == 0)
        {
            return;
        }
        CopyRow(*scene, 0, scene_);
        CopyRow(*aircraft, 0, aircraft_);
        CopyPort(frame, "patrols", 0, patrols_);
        CopyPort(frame, "objectives", 0, objectives_);
        CopyPort(frame, "zones", 0, zones_);
        CopyPort(frame, "tracers", 0, tracers_);
        CopyPort(frame, "missiles", 0, missiles_);
        received_ = true;
        if (selected_ < 0)
        {
            SelectFirstLiving();
        }
        lidar_.fill(0.F);
        if (selected_ >= 0 && static_cast<std::uint32_t>(selected_) < std::min<std::uint32_t>(frame.agents, world::BlueSlots))
        {
            CopyPort(frame, "lidar", static_cast<std::uint32_t>(selected_), lidar_);
        }
    }

    /** @brief Right button: next camera. Left click: follow the nearest aircraft. Drag and wheel: look around. */
    void Input(PpokitViewInput const& input)
    {
        // A press released after little travel is a click; otherwise it was a drag.
        constexpr float ClickTravel = 4.F;
        constexpr float TurnPerPixel = 0.006F;
        constexpr float ZoomPerNotch = 0.1F;
        bool const left = (input.buttons & 1U) != 0U;
        bool const right = (input.buttons & 2U) != 0U;
        if (right && !rightDown_)
        {
            camera_ = static_cast<CameraMode>((static_cast<int>(camera_) + 1) % 3);
        }
        rightDown_ = right;
        if (left)
        {
            dragTravel_ = leftDown_ ? dragTravel_ + std::fabs(input.dragX) + std::fabs(input.dragY) : 0.F;
            azimuth_ -= input.dragX * TurnPerPixel;
            elevation_ = std::clamp(elevation_ + input.dragY * TurnPerPixel, 0.05F, 1.45F);
        }
        else if (leftDown_ && dragTravel_ < ClickTravel)
        {
            SelectNear(input.mouseX, input.mouseY);
        }
        leftDown_ = left;
        zoom_ = std::clamp(zoom_ * (1.F - ZoomPerNotch * input.wheel), 0.1F, 4.F);
    }

    /** @brief Draws the last frame received: 3D world, then labels, then head-up text. */
    void Render(ppokit::view::Canvas const& canvas)
    {
        width_ = canvas.Width();
        height_ = canvas.Height();
        canvas.Clear(Sky);
        if (!received_)
        {
            canvas.Text("Cloudbreak: waiting for a frame", 20.F, 20.F, 20.F, TextColor);
            return;
        }
        ReadAircraft();
        lastCamera_ = MakeCamera();
        PpokitDraw const& draw = canvas.Raw();
        float const position[3] = {lastCamera_.position.east, lastCamera_.position.north, lastCamera_.position.up};
        float const target[3] = {lastCamera_.target.east, lastCamera_.target.north, lastCamera_.target.up};
        float const up[3] = {0.F, 0.F, 1.F};
        draw.begin3d(draw.context, position, target, up, lastCamera_.fovyDegrees);
        DrawArena(draw);
        DrawPatrols(draw);
        DrawZones(draw);
        DrawObjectives(draw);
        DrawTracers(draw);
        DrawMissiles(draw);
        for (std::size_t index = 0; index < shown_.size(); ++index)
        {
            DrawAircraft(draw, shown_[index], static_cast<int>(index) == selected_);
        }
        if (camera_ == CameraMode::Chase)
        {
            DrawLidar(draw);
        }
        draw.end3d(draw.context);
        DrawLabels(canvas);
        DrawHud(canvas);
    }

private:
    /** @brief Copies row `row` of a port; the caller checked the size. */
    template<std::size_t Count>
    static void CopyRow(ppokit::view::Frame::Port const& port, std::uint32_t row, std::array<float, Count>& values)
    {
        std::copy_n(port.values.begin() + static_cast<std::ptrdiff_t>(std::size_t{row} * port.size), Count,
            values.begin());
    }

    /** @brief Copies a port's row when the frame has it at the expected size; zeros otherwise. */
    template<std::size_t Count>
    static void CopyPort(ppokit::view::Frame const& frame, char const* name, std::uint32_t row,
        std::array<float, Count>& values)
    {
        ppokit::view::Frame::Port const* const port = frame.Find(name);
        if (port != nullptr && port->size == Count)
        {
            CopyRow(*port, row, values);
        }
        else
        {
            values.fill(0.F);
        }
    }

    /** @brief One value of the scene. */
    float Scene(world::scene::Field field) const noexcept { return scene_[field]; }

    /** @brief Decodes the "aircraft" port into the aircraft shown. */
    void ReadAircraft()
    {
        for (std::size_t index = 0; index < world::AircraftSlots; ++index)
        {
            float const* const entry = aircraft_.data() + index * world::aircraft::Size;
            ShownAircraft& aircraft = shown_[index];
            aircraft.present = entry[world::aircraft::Present] > 0.5F;
            aircraft.alive = entry[world::aircraft::Alive] > 0.5F;
            aircraft.red = entry[world::aircraft::Side] > 0.5F;
            aircraft.leader = entry[world::aircraft::Leader] > 0.5F;
            aircraft.firing = entry[world::aircraft::Firing] > 0.5F;
            aircraft.position = {entry[world::aircraft::East], entry[world::aircraft::North], entry[world::aircraft::Up]};
            aircraft.roll = entry[world::aircraft::Roll];
            aircraft.pitch = entry[world::aircraft::Pitch];
            aircraft.heading = entry[world::aircraft::Heading];
            aircraft.hitPoints = static_cast<int>(entry[world::aircraft::HitPoints]);
        }
    }

    /** @brief Follows the first living aircraft of the frame, blue slots first. */
    void SelectFirstLiving()
    {
        for (std::size_t index = 0; index < world::AircraftSlots; ++index)
        {
            float const* const entry = aircraft_.data() + index * world::aircraft::Size;
            if (entry[world::aircraft::Present] > 0.5F && entry[world::aircraft::Alive] > 0.5F)
            {
                selected_ = static_cast<int>(index);
                return;
            }
        }
    }

    /** @brief Follows the present aircraft drawn nearest to a pixel, within a few dozen pixels. */
    void SelectNear(float x, float y)
    {
        constexpr float PickRadius = 40.F;
        float best = PickRadius * PickRadius;
        for (std::size_t index = 0; index < shown_.size(); ++index)
        {
            float pixelX = 0.F;
            float pixelY = 0.F;
            if (!shown_[index].present || !lastCamera_.Project(shown_[index].position, width_, height_, pixelX, pixelY))
            {
                continue;
            }
            float const distance = (pixelX - x) * (pixelX - x) + (pixelY - y) * (pixelY - y);
            if (distance < best)
            {
                best = distance;
                selected_ = static_cast<int>(index);
                camera_ = CameraMode::Chase;
            }
        }
    }

    /** @brief The camera of the mode in use; chase falls back to the overview without an aircraft. */
    Camera MakeCamera() const
    {
        float const halfNorth = Scene(world::scene::ArenaHalfNorth);
        float const halfEast = Scene(world::scene::ArenaHalfEast);
        float const reach = std::max(halfNorth, halfEast);
        Camera camera{};
        if (camera_ == CameraMode::Chase && selected_ >= 0 && shown_[static_cast<std::size_t>(selected_)].present)
        {
            constexpr float ChaseDistance = 260.F;
            ShownAircraft const& followed = shown_[static_cast<std::size_t>(selected_)];
            // Behind the aircraft along its heading, turned by the drag, raised by the elevation.
            float const bearing = followed.heading + Pi + azimuth_;
            float const distance = ChaseDistance * zoom_ * 4.F;
            camera.target = followed.position;
            camera.position = followed.position
                + Point{std::sin(bearing) * std::cos(elevation_), std::cos(bearing) * std::cos(elevation_),
                      std::sin(elevation_)} * distance;
            return camera;
        }
        if (camera_ == CameraMode::Free)
        {
            float const distance = 2.2F * reach * zoom_;
            camera.target = {0.F, 0.F, 0.5F * Scene(world::scene::ArenaCeiling)};
            camera.position = camera.target
                + Point{std::sin(azimuth_) * std::cos(elevation_), -std::cos(azimuth_) * std::cos(elevation_),
                      std::sin(elevation_)} * distance;
            return camera;
        }
        // Overview: from the south, high enough to see the whole arena.
        camera.target = {0.F, 0.F, 0.F};
        camera.position = {0.F, -1.6F * reach, 1.7F * reach};
        return camera;
    }

    /** @brief One 3D segment. */
    static void Line(PpokitDraw const& draw, Point from, Point to, PpokitColor color)
    {
        float const a[3] = {from.east, from.north, from.up};
        float const b[3] = {to.east, to.north, to.up};
        draw.line3d(draw.context, a, b, color);
    }

    /** @brief A horizontal circle of `segments` lines. */
    static void Ring(PpokitDraw const& draw, Point center, float radius, PpokitColor color)
    {
        constexpr int Segments = 32;
        Point previous = center + Point{radius, 0.F, 0.F};
        for (int segment = 1; segment <= Segments; ++segment)
        {
            float const angle = 2.F * Pi * static_cast<float>(segment) / static_cast<float>(Segments);
            Point const next = center + Point{radius * std::cos(angle), radius * std::sin(angle), 0.F};
            Line(draw, previous, next, color);
            previous = next;
        }
    }

    /** @brief The ground square with a grid, and the arena's box from its floor to its ceiling. */
    void DrawArena(PpokitDraw const& draw) const
    {
        constexpr int GridLines = 10;
        float const halfNorth = Scene(world::scene::ArenaHalfNorth);
        float const halfEast = Scene(world::scene::ArenaHalfEast);
        for (int line = 0; line <= GridLines; ++line)
        {
            float const share = -1.F + 2.F * static_cast<float>(line) / static_cast<float>(GridLines);
            Line(draw, {share * halfEast, -halfNorth, 0.F}, {share * halfEast, halfNorth, 0.F}, Ground);
            Line(draw, {-halfEast, share * halfNorth, 0.F}, {halfEast, share * halfNorth, 0.F}, Ground);
        }
        std::array<Point, 4> const corners{Point{-halfEast, -halfNorth, 0.F}, Point{halfEast, -halfNorth, 0.F},
            Point{halfEast, halfNorth, 0.F}, Point{-halfEast, halfNorth, 0.F}};
        for (float const height : {Scene(world::scene::ArenaFloor), Scene(world::scene::ArenaCeiling)})
        {
            for (std::size_t corner = 0; corner < corners.size(); ++corner)
            {
                Point from = corners[corner];
                Point to = corners[(corner + 1) % corners.size()];
                from.up = height;
                to.up = height;
                Line(draw, from, to, ArenaEdge);
            }
        }
        for (Point corner : corners)
        {
            Point top = corner;
            top.up = Scene(world::scene::ArenaCeiling);
            Line(draw, corner, top, ArenaEdge);
        }
    }

    /** @brief Each present patrol's racetrack, two straights and two half circles, in one colour. */
    void DrawPatrols(PpokitDraw const& draw) const
    {
        constexpr int TurnSegments = 12;
        for (std::size_t index = 0; index < world::PatrolSlots; ++index)
        {
            float const* const entry = patrols_.data() + index * world::patrol::Size;
            if (entry[world::patrol::Present] < 0.5F)
            {
                continue;
            }
            PpokitColor const color = PatrolTrack;
            float const heading = entry[world::patrol::Heading];
            float const half = 0.5F * entry[world::patrol::Straight];
            float const radius = entry[world::patrol::TurnRadius];
            Point const center{entry[world::patrol::CentreEast], entry[world::patrol::CentreNorth],
                entry[world::patrol::Altitude]};
            // Axes of the track in the viewer's frame: along its heading, and to its right.
            Point const along{std::sin(heading), std::cos(heading), 0.F};
            Point const right{std::cos(heading), -std::sin(heading), 0.F};
            auto const at = [&](float u, float v) { return center + along * u + right * v; };
            Line(draw, at(-half, -radius), at(half, -radius), color);
            Line(draw, at(half, radius), at(-half, radius), color);
            for (int segment = 0; segment < TurnSegments; ++segment)
            {
                float const first = Pi * static_cast<float>(segment) / static_cast<float>(TurnSegments);
                float const second = Pi * static_cast<float>(segment + 1) / static_cast<float>(TurnSegments);
                Line(draw, at(half + radius * std::sin(first), -radius * std::cos(first)),
                    at(half + radius * std::sin(second), -radius * std::cos(second)), color);
                Line(draw, at(-half - radius * std::sin(first), radius * std::cos(first)),
                    at(-half - radius * std::sin(second), radius * std::cos(second)), color);
            }
        }
    }

    /** @brief Hostile zones: rings from the floor to the ceiling. */
    void DrawZones(PpokitDraw const& draw) const
    {
        constexpr int Rings = 4;
        auto const count = static_cast<std::size_t>(zones_[world::ZoneSlots * world::zone::Size]);
        for (std::size_t index = 0; index < std::min(count, world::ZoneSlots); ++index)
        {
            float const* const entry = zones_.data() + index * world::zone::Size;
            for (int ring = 0; ring <= Rings; ++ring)
            {
                float const height = Scene(world::scene::ArenaFloor)
                    + (Scene(world::scene::ArenaCeiling) - Scene(world::scene::ArenaFloor)) * static_cast<float>(ring)
                        / static_cast<float>(Rings);
                Ring(draw, {entry[world::zone::East], entry[world::zone::North], height}, entry[world::zone::Radius],
                    ZoneColor);
            }
        }
    }

    /** @brief Objectives: a box on the ground in its camp's colour. */
    void DrawObjectives(PpokitDraw const& draw) const
    {
        constexpr float BoxSize = 200.F;
        for (std::size_t index = 0; index < world::ObjectiveSlots; ++index)
        {
            float const* const entry = objectives_.data() + index * world::objective::Size;
            if (entry[world::objective::Present] < 0.5F)
            {
                continue;
            }
            float const center[3] = {entry[world::objective::East], entry[world::objective::North],
                entry[world::objective::Up] + 0.5F * BoxSize};
            float const size[3] = {BoxSize, BoxSize, BoxSize};
            PpokitColor color = index == 0 ? BlueColor : RedColor;
            if (entry[world::objective::HitPoints] < 0.5F)
            {
                color = LostColor;
            }
            draw.box3d(draw.context, center, size, color);
        }
    }

    /** @brief Each bullet in flight, as a small ball larger than life. */
    void DrawTracers(PpokitDraw const& draw) const
    {
        constexpr float TracerRadius = 8.F;
        for (std::size_t index = 0; index < world::TracerSlots; ++index)
        {
            float const* const entry = tracers_.data() + index * world::tracer::Size;
            if (entry[world::tracer::Active] < 0.5F)
            {
                continue;
            }
            float const center[3] = {entry[world::tracer::East], entry[world::tracer::North], entry[world::tracer::Up]};
            draw.sphere3d(draw.context, center, TracerRadius, TracerColor);
        }
    }

    /** @brief Each missile in flight, as a ball larger than a bullet's. */
    void DrawMissiles(PpokitDraw const& draw) const
    {
        constexpr float MissileRadius = 20.F;
        for (std::size_t index = 0; index < world::MissileSlots; ++index)
        {
            float const* const entry = missiles_.data() + index * world::missile::Size;
            if (entry[world::missile::Active] < 0.5F)
            {
                continue;
            }
            float const center[3] = {entry[world::missile::East], entry[world::missile::North], entry[world::missile::Up]};
            draw.sphere3d(draw.context, center, MissileRadius, MissileColor);
        }
    }

    /** @brief World direction of a body axis (forward, right, up) of an aircraft, in the viewer's axes. */
    static Point BodyAxis(ShownAircraft const& aircraft, float forward, float right, float up)
    {
        float const sinRoll = std::sin(aircraft.roll);
        float const cosRoll = std::cos(aircraft.roll);
        float const sinPitch = std::sin(aircraft.pitch);
        float const cosPitch = std::cos(aircraft.pitch);
        float const sinHeading = std::sin(aircraft.heading);
        float const cosHeading = std::cos(aircraft.heading);
        // Body to world (north, east, up), the matrix of Math3D; then (east, north, up) for the viewer.
        float const north = cosPitch * cosHeading * forward + (sinRoll * sinPitch * cosHeading - cosRoll * sinHeading) * right
            - (cosRoll * sinPitch * cosHeading + sinRoll * sinHeading) * up;
        float const east = cosPitch * sinHeading * forward + (sinRoll * sinPitch * sinHeading + cosRoll * cosHeading) * right
            - (cosRoll * sinPitch * sinHeading - sinRoll * cosHeading) * up;
        float const upward = sinPitch * forward - sinRoll * cosPitch * right + cosRoll * cosPitch * up;
        return {east, north, upward};
    }

    /** @brief An aircraft as a dart: fuselage, wings and fin, drawn larger than life to be seen. */
    void DrawAircraft(PpokitDraw const& draw, ShownAircraft const& aircraft, bool selected) const
    {
        constexpr float Length = 60.F;
        constexpr float Span = 50.F;
        constexpr float Fin = 18.F;
        if (!aircraft.present)
        {
            return;
        }
        PpokitColor color = aircraft.red ? RedColor : BlueColor;
        if (!aircraft.alive)
        {
            color = LostColor;
        }
        Point const nose = aircraft.position + BodyAxis(aircraft, 0.6F * Length, 0.F, 0.F);
        Point const tail = aircraft.position + BodyAxis(aircraft, -0.4F * Length, 0.F, 0.F);
        Point const leftWing = aircraft.position + BodyAxis(aircraft, -0.1F * Length, -0.5F * Span, 0.F);
        Point const rightWing = aircraft.position + BodyAxis(aircraft, -0.1F * Length, 0.5F * Span, 0.F);
        Point const fin = tail + BodyAxis(aircraft, 0.F, 0.F, Fin);
        Line(draw, nose, tail, color);
        Line(draw, nose, leftWing, color);
        Line(draw, nose, rightWing, color);
        Line(draw, leftWing, rightWing, color);
        Line(draw, tail, fin, aircraft.leader ? LeaderColor : color);
        // A line down to the ground gives the height and the place at a glance.
        Point ground = aircraft.position;
        ground.up = 0.F;
        Line(draw, aircraft.position, ground, selected ? SelectionColor : Ground);
        if (aircraft.firing && aircraft.alive)
        {
            Line(draw, nose, nose + BodyAxis(aircraft, 4.F * Length, 0.F, 0.F), TracerColor);
        }
    }

    /** @brief The rays of the followed Blue's lidar that stop on something, on the grid the scene gives. */
    void DrawLidar(PpokitDraw const& draw) const
    {
        auto const azimuthRays = static_cast<std::size_t>(Scene(world::scene::LidarAzimuthRays));
        auto const elevationRays = static_cast<std::size_t>(Scene(world::scene::LidarElevationRays));
        float const elevationSpan = Scene(world::scene::LidarElevationSpan);
        float const reach = Scene(world::scene::LidarRange);
        if (selected_ < 0 || selected_ >= static_cast<int>(world::BlueSlots) || elevationRays == 0
            || azimuthRays * elevationRays != world::LidarRays)
        {
            return;
        }
        ShownAircraft const& carrier = shown_[static_cast<std::size_t>(selected_)];
        if (!carrier.alive)
        {
            return;
        }
        for (std::size_t row = 0; row < elevationRays; ++row)
        {
            // The rows of Lidar3D: from -span to +span, a single row along the horizon. The lidar
            // scans in the level frame of the carrier's heading (the copilot's frame), not its body axes.
            float const elevation = elevationRays > 1
                ? (2.F * static_cast<float>(row) / static_cast<float>(elevationRays - 1) - 1.F) * elevationSpan
                : 0.F;
            for (std::size_t column = 0; column < azimuthRays; ++column)
            {
                float const range = lidar_[row * azimuthRays + column];
                if (range >= 1.F)
                {
                    continue;
                }
                float const azimuth = -Pi + 2.F * Pi * static_cast<float>(column) / static_cast<float>(azimuthRays);
                ShownAircraft level = carrier;
                level.roll = 0.F;
                level.pitch = 0.F;
                Point const direction = BodyAxis(level, std::cos(elevation) * std::cos(azimuth),
                    std::cos(elevation) * std::sin(azimuth), std::sin(elevation));
                Line(draw, carrier.position, carrier.position + direction * (range * reach), LidarColor);
            }
        }
    }

    /** @brief Each present aircraft's label: camp and slot, one + per hit point or "lost", and L for a leader. */
    void DrawLabels(ppokit::view::Canvas const& canvas) const
    {
        constexpr float LabelSize = 14.F;
        for (std::size_t index = 0; index < shown_.size(); ++index)
        {
            ShownAircraft const& aircraft = shown_[index];
            float x = 0.F;
            float y = 0.F;
            if (!aircraft.present || !lastCamera_.Project(aircraft.position, width_, height_, x, y))
            {
                continue;
            }
            std::size_t const slot = aircraft.red ? index - world::BlueSlots : index;
            char label[48];
            std::snprintf(label, sizeof(label), "%c%zu %s%s", aircraft.red ? 'R' : 'B', slot + 1,
                aircraft.alive ? std::string(static_cast<std::size_t>(std::max(aircraft.hitPoints, 0)), '+').c_str()
                               : "lost",
                aircraft.leader ? " L" : "");
            PpokitColor color = aircraft.red ? RedColor : BlueColor;
            if (static_cast<int>(index) == selected_)
            {
                color = SelectionColor;
            }
            canvas.Text(label, x + 8.F, y - 8.F, LabelSize, color);
        }
    }

    /** @brief The episode's clock and state, the teams, the camera and its keys. */
    void DrawHud(ppokit::view::Canvas const& canvas) const
    {
        constexpr float Left = 16.F;
        constexpr float LineHeight = 22.F;
        constexpr float Size = 18.F;
        // In the order the game numbers them (Simulation/Game/state.hpp).
        static constexpr std::array<char const*, 3> Missions{"fly", "patrol", "combat"};
        static constexpr std::array<char const*, 5> Outcomes{"running", "mission accomplished", "victory", "defeat",
            "time limit"};
        auto const mission = static_cast<std::size_t>(Scene(world::scene::Mission));
        auto const outcome = static_cast<std::size_t>(Scene(world::scene::Outcome));
        std::size_t blueAlive = 0;
        std::size_t redAlive = 0;
        for (ShownAircraft const& aircraft : shown_)
        {
            if (aircraft.present && aircraft.alive)
            {
                ++(aircraft.red ? redAlive : blueAlive);
            }
        }
        char text[160];
        std::snprintf(text, sizeof(text), "Cloudbreak  %s  %.0f / %.0f s  %s",
            mission < Missions.size() ? Missions[mission] : "?", Scene(world::scene::EpisodeSeconds),
            Scene(world::scene::EpisodeLimit), outcome < Outcomes.size() ? Outcomes[outcome] : "?");
        canvas.Text(text, Left, 12.F, Size, TextColor);
        std::snprintf(text, sizeof(text), "Blue %zu/%d   Red %zu/%d", blueAlive,
            static_cast<int>(Scene(world::scene::BlueCount)), redAlive, static_cast<int>(Scene(world::scene::RedCount)));
        canvas.Text(text, Left, 12.F + LineHeight, Size, TextColor);
        std::snprintf(text, sizeof(text), "camera: %s (right button: next, left click: follow, drag, wheel)",
            CameraName(camera_));
        canvas.Text(text, Left, canvas.Height() - 52.F, 16.F, TextColor);
    }

    /** @brief Last values received, group by group (RL/Environment/world_ports.hpp). */
    std::array<float, world::SceneValues> scene_{};
    std::array<float, world::AircraftValues> aircraft_{}; ///< Port "aircraft".
    std::array<float, world::PatrolValues> patrols_{}; ///< Port "patrols".
    std::array<float, world::ObjectiveValues> objectives_{}; ///< Port "objectives".
    std::array<float, world::ZoneValues> zones_{}; ///< Port "zones".
    std::array<float, world::TracerValues> tracers_{}; ///< Port "tracers".
    std::array<float, world::MissileValues> missiles_{}; ///< Port "missiles".
    std::array<float, world::LidarValues> lidar_{}; ///< Lidar of the followed Blue.
    std::array<ShownAircraft, world::AircraftSlots> shown_{}; ///< Aircraft decoded from aircraft_.
    bool received_ = false;                                    ///< A frame has arrived.
    /** @brief Aircraft followed (index in the "aircraft" port), or -1 before the first frame. */
    int selected_ = -1;
    CameraMode camera_ = CameraMode::Overview; ///< Camera in use.
    /** @brief Camera of the last frame drawn: a click picks with it. */
    Camera lastCamera_{};
    float width_ = 1280.F;    ///< Canvas size of the last frame drawn, pixels.
    float height_ = 720.F;    ///< Canvas height, pixels.
    float azimuth_ = 0.F;     ///< Turn asked by dragging, rad.
    float elevation_ = 0.35F; ///< Camera elevation, rad.
    float zoom_ = 1.F;        ///< Distance factor set by the wheel.
    bool leftDown_ = false;   ///< Left button at the last input.
    bool rightDown_ = false;  ///< Right button at the last input.
    float dragTravel_ = 0.F;  ///< Pixels travelled since the left press.
};

} // namespace

PPOKIT_COMPONENTS(CloudbreakWatch)
PPOKIT_VIEWS(CloudbreakView)
