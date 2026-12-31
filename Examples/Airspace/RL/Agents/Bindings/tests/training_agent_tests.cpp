// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Agents/Bindings/tests/training_agent_tests.cpp
 * @brief TrainingAgent driven from outside (as rlmission_environment drives it) and ProdAgent.
 * @details A one-dimensional model: the agent reads its position and pushes it; an episode
 * terminates beyond |2|. The agent's settings come from rewards.json.
 */
#include "check.hpp"
#include "end_to_end.hpp"
#include "prodagent.hpp"
#include "trainingagent.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

/** @brief The settings of LineAgent. */
constexpr char const* kSettings = R"({"formatVersion": 2,
    "rewards": {"clamp": 1.0, "weights": {"Centre": 0.5, "Exit": 2.0}},
    "training": {"rolloutSteps": 3}})";

/** @brief Writes a file of the test's folder and returns its path. */
fs::path Write(fs::path const& file, std::string const& text)
{
    std::ofstream(file) << text;
    return file;
}

/** @brief Position on a line; the action moves it. */
struct LineModel final
{
    using STATES = std::array<float, 2>;
    using ACTIONS = std::array<float, 1>;
    static constexpr std::array<std::string_view, 2> REWARDS{"Centre", "Exit"};

    float position = 0.5F;
    float lastAction = 0.F;

    void SetNewState(STATES& state) const noexcept { state = {position, 1.F}; }
    void SetNextAction(ACTIONS const& action) noexcept
    {
        lastAction = action[0];
        position += 0.3F * std::clamp(action[0], -1.F, 1.F);
    }
};

/** @brief Rewards the distance to the centre; exits beyond |2| (penalized, and the last step would be). */
class LineAgent final : public ppo::model::TrainingAgent<LineModel>
{
public:
    explicit LineAgent(LineModel& model) : TrainingAgent(&model), model_(model) {}

    bool RewardFunction() noexcept override
    {
        AddReward(0, -std::abs(model_.position));
        bool const exited = std::abs(model_.position) > 2.F;
        if (exited || IsLastStep())
        {
            AddReward(1, -1.F);
        }
        SetDone(exited);
        return exited;
    }

private:
    LineModel& model_;
};

/** @brief One step as the environment DLL takes it: the caller's action, then the world's step. */
bool Step(LineAgent& agent, float action)
{
    agent.External().action[0] = action;
    agent.ChooseAction();
    return agent.SetNewState();
}

/** @brief A constant policy, for the production agent. */
class ConstantPolicy final : public ppo::core::IPolicy
{
public:
    explicit ConstantPolicy(std::size_t actions = 1) : action_(actions, 0.75F) {}

    ppo::core::Action ChooseAction(ppo::core::Observation const& observation) override
    {
        Check(observation.size() == 2, "the production agent hands its observation to its policy");
        return action_;
    }

private:
    ppo::core::Action action_;
};

/** @brief The step limit and the weights come from the file; a wrong file is refused by its name. */
void TestSettings(fs::path const& folder)
{
    LineModel model;
    LineAgent agent(model);
    agent.LoadSettings(Write(folder / "rewards.json", kSettings));
    Check(agent.RolloutSteps() == 3, "the step limit is the rollout size of the settings");
    double weights[2]{};
    agent.RewardWeights(weights);
    Check(weights[0] == 0.5 && weights[1] == 2.0, "the channel weights are those of the settings");

    Write(folder / "damaged.json", "{ damaged }");
    Write(folder / "old.json", R"({"formatVersion": 1})");
    Write(folder / "misspelt.json", R"({"formatVersion": 2,
        "rewards": {"clamp": 1.0, "weights": {"Center": 0.5, "Exit": 2.0}},
        "training": {"rolloutSteps": 3}})");
    for (std::string const name : { "missing.json", "damaged.json", "old.json", "misspelt.json" })
        ppo::shared::testing::RejectsNaming([&] { agent.LoadSettings(folder / name); }, name, name + " is accepted");
}

/** @brief The caller's action moves the model, and the agent publishes the reward and the next observation. */
void TestTrainingSteps(fs::path const& folder)
{
    LineModel model;
    LineAgent agent(model);
    agent.LoadSettings(Write(folder / "rewards.json", kSettings));
    agent.Init();
    ppo::model::ExternalStep const& exchange = agent.External();
    Check(exchange.observation == std::vector<float>{ 0.5F, 1.F }, "Init publishes the first observation");

    // Step 1: the caller's action moves the model; weighted channel, reward under the clamp.
    Check(!Step(agent, 1.F), "the first step goes on");
    Check(model.lastAction == 1.F && Near(model.position, 0.8F, 1e-6F), "the caller's action is applied");
    Check(Near(exchange.channels[0], -0.5 * 0.8, 1e-6) && exchange.channels[1] == 0.0, "the channels are weighted");
    Check(Near(exchange.reward, -0.4, 1e-6) && !exchange.terminated && !exchange.ended,
        "the reward is the channels' sum");
    Check(Near(exchange.observation[0], 0.8F, 1e-6F), "the next observation is published");

    // Step 3 of 3 is the step limit's last: IsLastStep stays false, no penalty is paid.
    Step(agent, 0.F);
    Check(!Step(agent, 0.F), "the step limit does not end the episode in the agent (the caller truncates)");
    Check(exchange.channels[1] == 0.0 && Near(exchange.reward, -0.4, 1e-6),
        "the step limit's last step is not penalized");

    // A new episode: an exit terminates, its reward clamped.
    model.position = 1.9F;
    agent.Init();
    Check(Step(agent, 1.F), "an exit ends the episode");
    Check(exchange.terminated && exchange.ended && exchange.channels[1] == -2.0, "an exit is terminal");
    Check(exchange.reward == -1.0, "the reward is clamped to the settings' clamp");

    double const live[2]{ 1.0, 0.0 };
    agent.SetRewardWeights(live);
    model.position = 0.5F;
    agent.Init();
    Step(agent, 0.F);
    Check(Near(exchange.channels[0], -0.5, 1e-6), "new weights apply from the next step");
}

/** @brief The production agent plays its policy; an action of another size is refused before it moves the model. */
void TestProductionAgent()
{
    LineModel model;
    ppo::model::ProdAgent<LineModel> agent(&model, std::make_unique<ConstantPolicy>());
    agent.Init();
    agent.ChooseAction();
    Check(model.lastAction == 0.75F, "a production agent plays its policy");

    model.lastAction = 0.F;
    ppo::model::ProdAgent<LineModel> misfit(&model, std::make_unique<ConstantPolicy>(2));
    misfit.Init();
    ppo::shared::testing::RejectsNaming([&] { misfit.ChooseAction(); }, "size", "another action size is accepted");
    Check(model.lastAction == 0.F, "an action of another size moves the model");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("training agent", []
        {
            ppo::shared::testing::ScratchFolder const folder("ppo_training_agent");
            TestSettings(folder.Path());
            TestTrainingSteps(folder.Path());
            TestProductionAgent();
        });
}
