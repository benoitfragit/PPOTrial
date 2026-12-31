// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/View2D/view2d.hpp
 * @brief What the top-down 2D views of Airspace and BlueDefense share: the camera, the trails,
 *        the explosions and the marks they draw the same way.
 * @details North is up. Positions are north and east in metres, headings are clockwise from
 * north in radians, sizes are in pixels. Header only: a view is a DLL without a common library.
 */
#pragma once

#include "ppokit/view/sdk.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <string>

namespace ppo::shared::view2d {

/** @brief The colour of the texts of data. */
constexpr PpokitColor TextColor = 0xC8D2DCFFU;

/** @brief A point of the plane, north and east in metres. */
struct GroundPoint final
{
    float north = 0.F;
    float east = 0.F;
};

/** @brief The last positions of a mobile, oldest first once full. */
class Trail final
{
public:
    void Clear() noexcept { count_ = 0; }

    /** @brief Adds a position, unless it is where the trail already ends. */
    void Add(GroundPoint point) noexcept
    {
        if (count_ > 0)
        {
            GroundPoint const& last = At(count_ - 1);
            if (last.north == point.north && last.east == point.east)
            {
                return;
            }
        }
        points_[(start_ + count_) % Length] = point;
        if (count_ < Length)
        {
            ++count_;
        }
        else
        {
            start_ = (start_ + 1) % Length;
        }
    }

    std::size_t Count() const noexcept { return count_; }
    GroundPoint const& At(std::size_t index) const noexcept { return points_[(start_ + index) % Length]; }

private:
    /** @brief Positions kept. */
    static constexpr std::size_t Length = 240;

    std::array<GroundPoint, Length> points_{};
    std::size_t start_ = 0;
    std::size_t count_ = 0;
};

/** @brief From the plane to the screen: north up, a scale in pixels per metre, a centre. */
struct ScreenFrame final
{
    float centreNorth;
    float centreEast;
    float scale;
    float width;
    float height;

    float X(GroundPoint point) const noexcept { return width * 0.5F + (point.east - centreEast) * scale; }
    float Y(GroundPoint point) const noexcept { return height * 0.5F - (point.north - centreNorth) * scale; }
};

/** @brief What part of the plane is on the screen: it fits an area until the user drags or zooms. */
class Camera final
{
public:
    /**
     * @param scale Pixels per metre before the first fit.
     * @param smallestScale The zoom does not go below it.
     */
    Camera(float scale, float smallestScale) noexcept : scale_(scale), smallestScale_(smallestScale) {}

    /** @brief Dragging moves the view, the wheel zooms. */
    void Input(PpokitViewInput const& input) noexcept
    {
        if (input.dragX != 0.F || input.dragY != 0.F || input.wheel != 0.F)
        {
            moved_ = true;
        }
        panEast_ -= input.dragX / scale_;
        panNorth_ += input.dragY / scale_;
        scale_ = std::fmax(smallestScale_, std::fmin(20.F, scale_ * (1.F + 0.1F * input.wheel)));
    }

    /** @brief A new run: the view fits again, unless the user has moved it. */
    void Refit() noexcept { fitted_ = false; }

    /** @brief Fits an area of these half sizes in metres, once, and unless the user has moved the view. */
    void Fit(ppokit::view::Canvas const& canvas, float halfNorth, float halfEast) noexcept
    {
        if (moved_ || fitted_ || halfNorth <= 0.F || halfEast <= 0.F)
        {
            return;
        }
        scale_ = 0.95F * std::fmin(canvas.Width() / (2.F * halfEast), canvas.Height() / (2.F * halfNorth));
        panNorth_ = 0.F;
        panEast_ = 0.F;
        fitted_ = true;
    }

    /** @brief The plane on the canvas; `centre` is in its middle until the user drags. */
    ScreenFrame Screen(ppokit::view::Canvas const& canvas, GroundPoint centre) const noexcept
    {
        return {centre.north + panNorth_, centre.east + panEast_, scale_, canvas.Width(), canvas.Height()};
    }

private:
    float panNorth_ = 0.F;
    float panEast_ = 0.F;
    /** @brief The user moved or zoomed the view: it no longer fits itself. */
    bool moved_ = false;
    bool fitted_ = false;
    /** @brief Pixels per metre. */
    float scale_;
    float smallestScale_;
};

/** @brief The wall clock, in seconds: it drives the animations. */
inline double Seconds() noexcept
{
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

/** @brief The explosions of `Count` things: each where it was destroyed, for two seconds. */
template<std::size_t Count>
class Explosions final
{
public:
    /**
     * @brief Follows a thing: called for each frame received.
     * @param index The thing.
     * @param position Its position.
     * @param present Whether the frame holds it.
     * @param alive Whether it is not destroyed.
     * @param restart The frame starts a run or an episode: nothing explodes between the two.
     */
    void Follow(std::size_t index, GroundPoint position, bool present, bool alive, bool restart) noexcept
    {
        if (!restart && present && wasAlive_[index] && !alive)
        {
            explosions_[index] = {position, Seconds(), true};
        }
        wasAlive_[index] = present && alive;
    }

    /** @brief A growing, fading fireball and shock ring for each explosion. */
    void Draw(ppokit::view::Canvas const& canvas, ScreenFrame const& screen) const
    {
        double const now = Seconds();
        for (Explosion const& explosion : explosions_)
        {
            double const age = now - explosion.start;
            if (!explosion.active || age < 0.0 || age > Duration)
            {
                continue;
            }
            float const t = static_cast<float>(age / Duration);
            auto const alpha = static_cast<PpokitColor>(std::lround(230.F * (1.F - t)));
            float const x = screen.X(explosion.position);
            float const y = screen.Y(explosion.position);
            canvas.Circle(x, y, 6.F + 14.F * t, true, 0xFF8C2800U | alpha);
            canvas.Circle(x, y, 3.F + 8.F * t, true, 0xFFE6A000U | alpha);
            canvas.Circle(x, y, 10.F + 30.F * t, false, 0xFFDCB400U | (alpha / 2U));
        }
    }

private:
    /** @brief Seconds an explosion lasts on the wall clock. */
    static constexpr double Duration = 2.0;

    /** @brief An explosion: where and when (Seconds). */
    struct Explosion final
    {
        GroundPoint position{};
        double start = 0.0;
        bool active = false;
    };

    std::array<Explosion, Count> explosions_{};
    std::array<bool, Count> wasAlive_{};
};

/** @brief The message shown until the first frame of the Visualiseur `name`. */
inline void DrawWaiting(ppokit::view::Canvas const& canvas, std::string const& name)
{
    canvas.Text("waiting for the " + name + " Visualiseur", 20.F, 20.F, 22.F, TextColor);
}

/** @brief The two lines of data, top left. */
inline void DrawData(ppokit::view::Canvas const& canvas, std::string const& first, std::string const& second)
{
    canvas.Text(first, 16.F, 16.F, 20.F, TextColor);
    canvas.Text(second, 16.F, 42.F, 18.F, TextColor);
}

/** @brief North and east arrows, bottom left. */
inline void DrawCompass(ppokit::view::Canvas const& canvas)
{
    float const x = 18.F;
    float const y = canvas.Height() - 28.F;
    canvas.Line(x, y, x, y - 20.F, 2.F, 0xFFFFFFFFU);
    canvas.Text("N", x + 6.F, y - 26.F, 14.F, 0xFFFFFFFFU);
    canvas.Line(x, y, x + 20.F, y, 2.F, 0xFFFFFFFFU);
    canvas.Text("E", x + 24.F, y - 8.F, 14.F, 0xFFFFFFFFU);
}

/** @brief A trail as a broken line. */
inline void DrawTrail(ppokit::view::Canvas const& canvas, ScreenFrame const& screen, Trail const& trail, float width,
    PpokitColor color)
{
    for (std::size_t index = 1; index < trail.Count(); ++index)
    {
        GroundPoint const& from = trail.At(index - 1);
        GroundPoint const& to = trail.At(index);
        canvas.Line(screen.X(from), screen.Y(from), screen.X(to), screen.Y(to), width, color);
    }
}

/** @brief The cross on what is destroyed, `half` pixels each way. */
inline void DrawCross(ppokit::view::Canvas const& canvas, float x, float y, float half, float width, PpokitColor color)
{
    canvas.Line(x - half, y - half, x + half, y + half, width, color);
    canvas.Line(x - half, y + half, x + half, y - half, width, color);
}

/**
 * @brief An engagement cone: the no-escape arc over the firing angle, both edges, a faint fill.
 * @param position Whose cone.
 * @param heading Its heading.
 * @param radius No-escape radius in metres.
 * @param halfAngle Half of the firing angle in radians. Nothing is drawn without a radius or an angle.
 */
inline void DrawCone(ppokit::view::Canvas const& canvas, ScreenFrame const& screen, GroundPoint position,
    float heading, float radius, float halfAngle)
{
    if (radius <= 0.F || halfAngle <= 0.F)
    {
        return;
    }
    constexpr int Segments = 28;
    float const x = screen.X(position);
    float const y = screen.Y(position);
    float const pixels = radius * screen.scale;
    float previousX = 0.F;
    float previousY = 0.F;
    for (int index = 0; index <= Segments; ++index)
    {
        float const t = static_cast<float>(index) / static_cast<float>(Segments);
        float const angle = heading - halfAngle + t * 2.F * halfAngle;
        float const ax = x + pixels * std::sin(angle);
        float const ay = y - pixels * std::cos(angle);
        canvas.Line(x, y, ax, ay, 1.F, 0xFF484814U);  // the fill: radial strokes
        if (index > 0)
        {
            canvas.Line(previousX, previousY, ax, ay, 1.5F, 0xFFC4AAAAU);
        }
        if (index == 0 || index == Segments)
        {
            canvas.Line(x, y, ax, ay, 1.1F, 0xFFC4AA87U);
        }
        previousX = ax;
        previousY = ay;
    }
}

} // namespace ppo::shared::view2d
