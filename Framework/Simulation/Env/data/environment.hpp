// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Framework/Simulation/Env/data/environment.hpp
* @brief The ECS world of the 2D examples, stepped by its caller (an environment DLL).
*/
#pragma once
#include "components.hpp"
#include "entity.hpp"
#include "ppo/runtime/iagent.hpp"
#include "worldrules.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

namespace ppo::model {

/**
* @brief The ECS world: its entities, agents and rules, stepped by its caller.
*
* Each step has two halves: BeginStep (rules before the step, the re-initialization after an
* ended episode) and EndStep (agents choose, entities advance, rules resolve, agents read the
* new state). The caller observes the world between them (SteppedWorld).
*/
class Environment final
{
public:
    /**
    * @brief Creates a world without entities, with the default limits and time step (sEnvironmentState).
    */
    Environment(void);

    // The entities hold the address of the world.
    Environment(Environment const&) = delete;
    Environment& operator=(Environment const&) = delete;

    /**
    * @brief Adds an entity created in World(): the environment initializes and steps it, after those it has.
    * @param entity The entity.
    */
    void AddEntity(std::shared_ptr<Entity> entity);

    /**
    * @brief Adds an agent, called after those the environment has.
    * @param agent The agent.
    */
    void AddAgent(std::shared_ptr<IAgent> agent);

    /**
    * @brief Creates and adds one agent.
    * @tparam Ag Agent type.
    * @param args Constructor arguments.
    * @return The agent.
    */
    template<typename Ag, typename... Args>
    std::shared_ptr<Ag>
    CreateAgent(Args&&... args)
    {
        auto agent{ std::make_shared<Ag>(std::forward<Args>(args)...) };
        AddAgent(agent);
        return agent;
    }

    /**
    * @brief Installs the scenario's outcome rules.
    * @return False when the rules are null.
    */
    bool SetWorldRules(std::unique_ptr<IWorldRules> rules);

    /**
    * @brief Sets the initializer given to the entities added next (episode resets).
    * @return Always true.
    */
    bool SetEntityInitializer(Entity::InitializerSystem initializer) noexcept;

    /**
    * @brief First half of one step: the rules before the step, and the re-initialization of
    *        the entities and agents when the last step ended an episode (or one was requested).
    *        The world is then ready to be observed.
    */
    void BeginStep(void);
    /**
    * @brief Second half of the step begun by BeginStep: agents choose, entities advance, the
    *        rules resolve, agents read the new state; then the rules after the step.
    * @return True when an agent ended the episode: the next BeginStep re-initializes.
    */
    bool EndStep(void);
    /**
    * @brief The live world, read only: the state its agents read.
    * @return The world's registry.
    */
    entt::registry const& SteppedWorld(void) const noexcept;
    /**
    * @brief The world, to create its entities in.
    * @return The world's registry.
    */
    entt::registry& World(void) noexcept;
    /**
    * @brief The next BeginStep re-initializes the entities and agents, as after an episode
    *        an agent ended (a caller that starts a new episode in the middle of one).
    */
    void RequestReinitialization(void) noexcept;
    /**
    * @brief Seeds the engine the entity initializers draw from (sInitializationRandom): the
    *        same seed gives the same episodes. Unseeded, it draws from the system's entropy.
    * @param seed Seed of the initializations that follow.
    */
    void SeedInitialization(std::uint64_t seed);
    /**
    * @brief Applies an Environment.json: the world's limits and time step.
    * @param file The settings file.
    * @throws std::runtime_error naming the file, the key and the value it refuses.
    */
    void LoadSettings(std::filesystem::path const& file);

private:
    entt::registry                       m_world{};
    std::vector<std::shared_ptr<Entity>> m_entities{};
    std::vector<std::shared_ptr<IAgent>> m_agents{};
    std::unique_ptr<IWorldRules>         m_worldRules{};
    Entity::InitializerSystem            m_entityInitializer{ nullptr };
    /** @brief An agent ended the episode: the next step re-initializes entities and agents. */
    bool                                 m_reinitRequest{ false };
};

} /* ppo::model */
