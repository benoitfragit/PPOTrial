// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Framework/Simulation/Env/tests/stepping_tests.cpp
 * @brief The world driven step by step by its caller (Environment::BeginStep / EndStep), as
 *        an environment DLL drives it: agents choose then read the new state in each step,
 *        an episode ended by an agent re-initializes the agents at the next step, and the
 *        seed given to the world draws the initializations of its entities.
 */
#include "check.hpp"
#include "environment.hpp"
#include "utils.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using ppo::shared::testing::Check;

static_assert(std::has_virtual_destructor_v<ppo::model::Entity>, "a world destroys its entities by their base class");

/** @brief Counts its calls and ends the episode every `episodeSteps` steps. */
class CountingAgent final : public ppo::model::IAgent
{
public:
    explicit CountingAgent(int episodeSteps) : episodeSteps_(episodeSteps) {}

    void Init() override
    {
        ++inits;
        step = 0;
    }
    void ChooseAction() override { ++choices; }
    bool SetNewState() override
    {
        ++feedbacks;
        ++step;
        return step == episodeSteps_;
    }

    int inits = 0;
    int choices = 0;
    int feedbacks = 0;
    int step = 0;

private:
    int episodeSteps_;
};

/** @brief A step chooses then observes; the episode an agent ends, or a request, starts a new one at the next step. */
void TestEpisodes()
{
    ppo::model::Environment environment;
    auto const agent = environment.CreateAgent<CountingAgent>(3);

    environment.BeginStep();
    Check(agent->choices == 0 && agent->inits == 0, "BeginStep prepares the step without choosing");
    Check(!environment.EndStep() && agent->choices == 1 && agent->feedbacks == 1,
        "EndStep runs the choice and the feedback of the step");
    environment.BeginStep();
    Check(!environment.EndStep(), "the second step of the episode goes on");
    environment.BeginStep();
    Check(environment.EndStep(), "the agent ends the episode at its third step");
    Check(agent->inits == 0, "the end of an episode re-initializes nothing yet");
    environment.BeginStep();
    Check(agent->inits == 1 && agent->step == 0, "the next BeginStep re-initializes the agents");
    Check(!environment.EndStep() && agent->choices == 4, "and the new episode steps");
    environment.RequestReinitialization();
    environment.BeginStep();
    Check(agent->inits == 2 && agent->step == 0, "a requested re-initialization starts a new episode");
    environment.EndStep();
}

/** @brief What happened during a step, in order. */
std::vector<std::string> events;

/** @brief Logs its calls; ends the episode at each step when asked to. */
class LoggingAgent final : public ppo::model::IAgent
{
public:
    LoggingAgent(std::string name, bool ends) : name_(std::move(name)), ends_(ends) {}

    void Init() override { events.push_back(name_ + " init"); }
    void ChooseAction() override { events.push_back(name_ + " acts"); }
    bool SetNewState() override
    {
        events.push_back(name_ + " observes");
        return ends_;
    }

private:
    std::string name_;
    bool ends_;
};

/** @brief Logs its steps. */
class LoggingEntity final : public ppo::model::Entity
{
public:
    LoggingEntity(entt::registry& world, std::string name)
        : Entity(&world, ppo::model::eEntitySide::Friend, ppo::model::eEntityType::Mobile), name_(std::move(name))
    {
    }

    void Run() noexcept override { events.push_back(name_ + " moves"); }

private:
    std::string name_;
};

/** @brief Logs its calls. */
class LoggingRules final : public ppo::model::IWorldRules
{
public:
    void BeforeStep(ppo::model::WorldEntities&) override { events.push_back("rules begin"); }
    void Resolve(ppo::model::WorldEntities&) override { events.push_back("rules resolve"); }
    void AfterStep() override { events.push_back("rules end"); }
};

/** @brief All agents act, then the living entities move, the rules resolve, and all agents observe. */
void TestStepOrder()
{
    ppo::model::Environment environment;
    environment.SetWorldRules(std::make_unique<LoggingRules>());
    environment.CreateAgent<LoggingAgent>("first", true);
    environment.CreateAgent<LoggingAgent>("second", false);
    environment.AddEntity(std::make_shared<LoggingEntity>(environment.World(), "alive"));
    auto const destroyed = std::make_shared<LoggingEntity>(environment.World(), "destroyed");
    environment.AddEntity(destroyed);
    auto [state] = destroyed->get<ppo::model::sEntityState>();
    state.m_destroyed = true;

    events.clear();
    environment.BeginStep();
    Check(environment.EndStep(), "one agent is enough to end the episode");
    std::vector<std::string> const step{ "rules begin", "first acts", "second acts", "alive moves", "rules resolve",
        "first observes", "second observes", "rules end" };
    Check(events == step, "the phases of a step keep their order, and a destroyed entity does not move");

    events.clear();
    environment.BeginStep();
    Check(events == std::vector<std::string>{ "rules begin", "first init", "second init" },
        "the next step starts a new episode");
}

/** @brief The draws of DrawFromWorld, in the order the entities were initialized. */
std::vector<std::uint64_t> draws;

/** @brief Entity initializer: one draw of the world's initialization engine. */
void DrawFromWorld(ppo::model::Entity& entity)
{
    draws.push_back(ppo::model::InitializationEngine(*entity.registry())());
}

/** @brief The draws of two initializations of one entity, in a world seeded `seed`. */
std::vector<std::uint64_t> DrawsOfSeed(std::uint64_t seed)
{
    draws.clear();
    ppo::model::Environment environment;
    environment.SeedInitialization(seed);
    environment.SetEntityInitializer(&DrawFromWorld);
    environment.AddEntity(std::make_shared<ppo::model::Entity>(
        &environment.World(), ppo::model::eEntitySide::Friend, ppo::model::eEntityType::Mobile));
    for (int episode = 0; episode < 2; ++episode)
    {
        environment.RequestReinitialization();
        environment.BeginStep();
    }
    return draws;
}

/** @brief The same seed gives the same initializations, another seed other ones. */
void TestSeedInitialization()
{
    std::vector<std::uint64_t> const first = DrawsOfSeed(7);
    Check(first.size() == 2 && first[0] != first[1], "each initialization draws anew from the world's engine");
    Check(DrawsOfSeed(7) == first, "the same seed gives the same initializations");
    Check(DrawsOfSeed(8) != first, "another seed gives other initializations");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("environment stepping", []
        {
            TestEpisodes();
            TestStepOrder();
            TestSeedInitialization();
        });
}
