/**
 * @file Examples/Shared/Combat/src/combat.cpp
 * @brief Segment against spheres, with the ray queries of World3D.
 */
#include "combat.hpp"

namespace ppo::shared::combat {

int FirstSphereHit(Vec3 from, Vec3 to, HitSphere const* spheres, std::size_t count) noexcept
{
    Vec3 const path = to - from;
    double const length = math3d::Norm(path);
    if (length <= 0.0)
    {
        return NoHit;
    }
    Vec3 const direction = path * (1.0 / length);
    int first = NoHit;
    double nearest = length;
    for (std::size_t index = 0; index < count; ++index)
    {
        // RayToSphere answers the range it was given when the ray misses: only a strictly
        // nearer distance is a hit, and a nearer one replaces the hit found so far.
        double const distance = world3d::RayToSphere(spheres[index].center, spheres[index].radius, from, direction, nearest);
        if (distance < nearest)
        {
            nearest = distance;
            first = static_cast<int>(index);
        }
    }
    return first;
}

} // namespace ppo::shared::combat
