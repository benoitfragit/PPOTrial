// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/tests/airspace_meta_tests.cpp
 * @brief The entities and the agents that a scenario creates by their type, and the platforms of the entities.
 */
#include "airspacemeta.hpp"
#include "check.hpp"
#include "components.hpp"
#include "end_to_end.hpp"
#include "environment.hpp"
#include "flightmodelsystem.hpp"
#include "mobile.hpp"
#include "restrictedzone.hpp"
#include "sharedworldcomponents.hpp"
#include "snasystem.hpp"

#include <filesystem>
#include <string>

namespace {

namespace fs = std::filesystem;
using namespace ppo::model;
using ppo::examples::airspace::CreateAgent;
using ppo::examples::airspace::CreateEntity;
using ppo::shared::testing::Check;

/** @brief Each type gives its class, with its components; an unknown type gives none. */
void TestEntities()
{
    Environment world;
    auto const objective = CreateEntity("Objective", world, "", eEntitySide::Friend);
    Check(objective != nullptr && objective->has<sEntityState>(), "Objective is not created with its state");

    for (std::string const type : { "Aircraft", "Mobile" })
    {
        auto const entity = CreateEntity(type, world, "aircraft", eEntitySide::Friend);
        Check(dynamic_cast<Mobile const*>(entity.get()) != nullptr, type + " is not a mobile");
        Check(entity->has<sEntityState, sFlightModelState, sSNAState>(), type + " misses a component");
        auto const [state] = entity->get<sEntityState>();
        Check(state.m_type == eEntityType::Mobile, type + " has another category");
    }
    for (std::string const type : { "SAM", "RestrictedZone" })
    {
        auto const entity = CreateEntity(type, world, "sam", eEntitySide::Hostile);
        Check(dynamic_cast<RestrictedZone const*>(entity.get()) != nullptr, type + " is not a restricted zone");
        Check(entity->has<sEntityState, sSNAState>(), type + " misses a component");
        auto const [state] = entity->get<sEntityState>();
        Check(state.m_type == eEntityType::RestrictedZone, type + " has another category");
    }
    Check(CreateEntity("NoSuchEntity", world, "", eEntitySide::Friend) == nullptr, "an unknown entity is created");
}

/** @brief Each agent is created on an aircraft of its own; an unknown type gives none. */
void TestAgents()
{
    Environment world;
    for (std::string const type : { "SNATrainingAgent", "TargetSelectorTrainingAgent", "TargetSelectorProdAgent" })
    {
        auto const aircraft = CreateEntity("Aircraft", world, "aircraft", eEntitySide::Friend);
        Check(aircraft != nullptr && CreateAgent(type, world, *aircraft) != nullptr, type + " is not created");
    }
    auto const aircraft = CreateEntity("Aircraft", world, "aircraft", eEntitySide::Friend);
    Check(CreateAgent("NoSuchAgent", world, *aircraft) == nullptr, "an unknown agent is created");
}

/** @brief A mistake in a platform file is refused with the file, the key and the value. */
void TestPlatformMistakes()
{
    ppo::shared::testing::ScratchFolder const folder("ppo_airspace_platform");
    fs::path const file = folder.Path() / "aircraft.json";
    auto const refuses = [&file](auto const& mistake, std::string const& message)
    {
        fs::copy_file(fs::path(PPO_SHARED_SETTINGS) / "Platforms" / "Mobile" / "aircraft.json",
            file, fs::copy_options::overwrite_existing);
        ppo::shared::testing::EditJson(file, mistake);
        auto const create = [&file]
        {
            entt::registry world;
            BaseEntity entity{ &world };
            auto const platform = ppo::serialization::SettingsObject::Open(file).Object("parameters");
            FlightModelSystem::Create(entity, platform);
            SNASystem::Create(entity, platform);
        };
        ppo::shared::testing::RejectsNaming(create, file.string() + ": " + message, "a wrong platform is accepted");
    };
    using ppo::shared::testing::Json;
    refuses([](Json& document) { document.erase("parameters"); }, "parameters: missing key");
    refuses([](Json& document) { document["parameters"]["FlightModel"].erase("MaxFuel"); },
        "parameters.FlightModel.MaxFuel: missing key");
    refuses([](Json& document) { document["parameters"]["SNA"]["MaxShootAngle"] = "wide"; },
        "parameters.SNA.MaxShootAngle: \"wide\" is not a finite number");
    refuses([](Json& document) { document["parameters"]["SNA"]["MaxMissile"] = 1.5; },
        "parameters.SNA.MaxMissile: 1.5 is not an integer");

    Environment world;
    ppo::shared::testing::RejectsNaming([&world] { CreateEntity("Mobile", world, "aircaft", eEntitySide::Friend); },
        "aircaft.json: cannot open the file", "a platform without a file is accepted");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("airspace entities and agents", []
        {
            TestEntities();
            TestAgents();
            TestPlatformMistakes();
        });
}
