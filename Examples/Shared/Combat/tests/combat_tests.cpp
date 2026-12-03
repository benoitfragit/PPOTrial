/**
 * @file Examples/Shared/Combat/tests/combat_tests.cpp
 * @brief Regressions of the bullet's path against spheres: hit, miss, nearest first, a
 *        target crossed within one step, a start inside a sphere.
 */
#include "combat.hpp"

#include "check.hpp"

#include <array>

namespace {

using namespace ppo::shared::combat;
using ppo::shared::testing::Check;

void HitAndMiss()
{
    std::array<HitSphere, 1> const target{HitSphere{{100.0, 0.0, 1000.0}, 15.0}};
    Check(FirstSphereHit({0.0, 0.0, 1000.0}, {90.0, 0.0, 1000.0}, target.data(), 1) == 0, "the path enters the sphere");
    Check(FirstSphereHit({0.0, 0.0, 1000.0}, {80.0, 0.0, 1000.0}, target.data(), 1) == NoHit, "the path stops short");
    Check(FirstSphereHit({0.0, 20.0, 1000.0}, {200.0, 20.0, 1000.0}, target.data(), 1) == NoHit, "the path passes beside");
    Check(FirstSphereHit({0.0, 14.0, 1000.0}, {200.0, 14.0, 1000.0}, target.data(), 1) == 0, "the path grazes inside the radius");
    Check(FirstSphereHit({0.0, 0.0, 1000.0}, {-200.0, 0.0, 1000.0}, target.data(), 1) == NoHit, "the path goes the other way");
    Check(FirstSphereHit({0.0, 0.0, 1000.0}, {0.0, 0.0, 1000.0}, target.data(), 1) == NoHit, "no path, no hit");
    Check(FirstSphereHit({0.0, 0.0, 1000.0}, {200.0, 0.0, 1000.0}, target.data(), 0) == NoHit, "nothing to hit");
}

/** @brief A fast bullet crosses a whole sphere in one step: the segment still hits it. */
void CrossedWithinOneStep()
{
    std::array<HitSphere, 1> const target{HitSphere{{100.0, 0.0, 1000.0}, 1.0}};
    Check(FirstSphereHit({0.0, 0.0, 1000.0}, {500.0, 0.0, 1000.0}, target.data(), 1) == 0,
        "a sphere jumped over between two positions is hit");
    Check(FirstSphereHit({100.5, 0.0, 1000.0}, {500.0, 0.0, 1000.0}, target.data(), 1) == 0, "a start inside the sphere is a hit");
}

void NearestFirst()
{
    std::array<HitSphere, 3> const targets{HitSphere{{300.0, 0.0, 0.0}, 15.0}, HitSphere{{100.0, 0.0, 0.0}, 15.0},
        HitSphere{{200.0, 0.0, 0.0}, 15.0}};
    Check(FirstSphereHit({0.0, 0.0, 0.0}, {400.0, 0.0, 0.0}, targets.data(), targets.size()) == 1,
        "the nearest sphere along the path is the one hit");
    Check(FirstSphereHit({150.0, 0.0, 0.0}, {400.0, 0.0, 0.0}, targets.data(), targets.size()) == 2,
        "from further on, the next one");
    std::array<HitSphere, 2> const same{HitSphere{{100.0, 0.0, 0.0}, 15.0}, HitSphere{{100.0, 0.0, 0.0}, 15.0}};
    Check(FirstSphereHit({0.0, 0.0, 0.0}, {400.0, 0.0, 0.0}, same.data(), same.size()) == 0, "a tie goes to the lowest index");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("Combat", [] {
        HitAndMiss();
        CrossedWithinOneStep();
        NearestFirst();
    });
}
