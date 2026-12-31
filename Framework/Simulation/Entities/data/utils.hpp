// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Framework/Simulation/Entities/data/utils.hpp
* @brief Angles, random draws and constants of the 2D world.
*/
#pragma once

#include <cstdint>
#include <type_traits>
#include <functional>
#include <random>
#include <vector>

#include "entt/entt.hpp"

namespace ppo::model {

/**
* @brief Pi constant in radians.
*/
constexpr double PI = 3.1415926536;
/**
* @brief Full turn angle in radians.
*/
constexpr double TWOPI = 2.0 * PI;
/**
* @brief Half-turn angle in radians.
*/
constexpr double HALFPI = PI / 2.0;

/**
* @brief Constant fuel-consumption term.
*/
constexpr float C0 = 0.6F;
/**
* @brief Cubic-speed fuel-consumption coefficient.
*/
constexpr float CV3 = 8e-6F;
/**
* @brief Rotational fuel-consumption coefficient.
*/
constexpr float CROT = 1.5F;

/**
* @brief Wraps an angle to the range [-pi, pi].
* @param az Input angle in radians.
* @return Wrapped angle in radians.
*/
double wrapMinusPi2Pi(double az);

/**
* @brief The engine the entity initializers of `registry` draw from (sInitializationRandom).
* @details Created from the system's entropy when the registry has none yet; a caller seeds
* it for reproducible episodes (Environment::SeedInitialization).
* @param registry The world.
* @return The registry's initialization engine.
*/
std::mt19937_64& InitializationEngine(entt::registry& registry);

/**
* @brief Utility random generator with persistent registered attributes.
*/
class RandomGenerator
{
private:
    /**
    * @brief Underlying Mersenne Twister engine.
    */
    std::mt19937 m_rng;
    /**
    * @brief Deferred generators used to refresh registered attributes.
    */
    std::vector<std::function<void()>> m_generators;

public:
    /**
    * @brief Seeds the generator from `source` (the world's initialization engine).
    * @param source Engine whose next draws seed this generator.
    */
    explicit RandomGenerator(std::mt19937_64& source)
    {
        std::seed_seq seq{
            static_cast<std::uint32_t>(source()), static_cast<std::uint32_t>(source()),
            static_cast<std::uint32_t>(source()), static_cast<std::uint32_t>(source())
        };
        m_rng.seed(seq);
    }

    /**
    * @brief Registers a floating-point attribute for random generation.
    * @tparam T Floating-point attribute type.
    * @param attr Attribute to mutate.
    * @param min Minimum generated value.
    * @param max Maximum generated value.
    */
    template<typename T>
    std::enable_if_t<std::is_floating_point_v<T>>
    registerAttr(T& attr, T min = 0.0, T max = 1.0)
    {
        m_generators.push_back([this, &attr, min, max]()
        {
            std::uniform_real_distribution<T> dist(min, max);
            attr = dist(m_rng);
        });
    }

    /**
    * @brief Registers a boolean attribute for Bernoulli generation.
    * @tparam T Boolean attribute type.
    * @param attr Attribute to mutate.
    * @param probability Probability of generating true.
    */
    template<typename T>
    std::enable_if_t<std::is_same_v<T, bool>>
    registerAttr(T& attr, double probability = 0.5)
    {
        m_generators.push_back([this, &attr, probability]()
        {
            std::bernoulli_distribution dist(probability);
            attr = dist(m_rng);
        });
    }

    /**
    * @brief Regenerates every registered attribute once.
    */
    void generate()
    {
        for (auto& gen : m_generators)
            gen();
    }
};

} /* ppo::model */
