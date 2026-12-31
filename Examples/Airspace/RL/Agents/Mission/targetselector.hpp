// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Airspace/RL/Agents/Mission/targetselector.hpp
* @brief RLMission: an aircraft that chooses its targets among ranked tracks and avoids the restricted zones.
*/
#pragma once
#include "baseentity.hpp"
#include "missionlayout.hpp"
#include "prodagent.hpp"
#include "trainingagent.hpp"

#include <array>
#include <filesystem>
#include <memory>
#include <string_view>
#include <utility>

namespace rl {

/**
* @brief State and action adapter used by the mission agents.
*/
struct StatesAndActionsForMission
{
    /**
    * @brief Builds the adapter for one ECS entity.
    * @param entity Controlled entity wrapper.
    */
    explicit StatesAndActionsForMission(ppo::model::BaseEntity& entity)
    {
        m_entity = entity;
    }

    /**
    * @brief Reward channels used by the mission agent.
    */
    enum RewardType
    {
        MainTargetDestruction,
        SecondaryTargetDestruction,
        OwnshipDestruction,
        WingmanDestruction,
        CivilianDestruction,
        MissionFailure,
        Intercept,
        Danger,
        OutOfArea,
        Range,
        Fuel,
        NearDanger,

        _First = MainTargetDestruction,
        _Last = NearDanger,
        _Size = _Last - _First + 1
    };

    /**
    * @brief Human-readable reward channel names.
    */
    constexpr std::array<std::string_view, static_cast<unsigned char>(RewardType::_Size)> const static REWARDS
    {
        "Main target destruction",
        "Secondary target destruction",
        "Ownship destruction",
        "Wingmen destruction",
        "Civilian destruction",
        "MissionFailure",
        "Intercept",
        "Danger",
        "Out Of Area",
        "Range",
        "Fuel",
        "NearDanger"
    };

    /**
    * @brief Maximum number of tracks exposed to the network.
    */
    static constexpr std::size_t MAX_TRACKS{ MissionObservationLayout::kMaxTracks };

    /**
    * @brief Per-track features packed into the mission state vector.
    */
    enum class eFeatures : unsigned int
    {
        NorthDirection,
        EastDirection,
        Range,
        CosBearing,
        SinBearing,
        ClosingSpeed,
        Threat,
        PrimaryTarget,
        Available,

        _First = NorthDirection,
        _Last = Available,
        _Size = _Last - _First + 1
    };

    /**
    * @brief Keeps the semantic track feature list aligned with the shared layout.
    */
    static_assert(
        static_cast<std::size_t>(eFeatures::_Size) == MissionObservationLayout::kTrackFeatureCount,
        "Mission track feature count must stay aligned with MissionObservationLayout");

    /**
    * @brief Flattened mission state vector type.
    * @details The trained policies of RLMission read these values in this order: another layout needs a new training.
    */
    using STATES = std::array<float, MissionObservationLayout::kStateDimension>;
    /**
    * @brief Mission action vector type, in the order the trained policies write it.
    */
    using ACTIONS = std::array<float, MissionObservationLayout::kActionCount>;

    /**
    * @brief Applies the chosen action to the controlled entity.
    * @param action Action chosen by the policy.
    */
    void SetNextAction(ACTIONS const& action) noexcept;
    /**
    * @brief Builds the latest observation vector from the world state.
    * @param state Output state buffer.
    */
    void SetNewState(STATES& state) noexcept;
    /**
    * @brief Resets adapter-side state before a new episode.
    */
    void Init(void);

    /**
    * @brief Controlled entity wrapper.
    */
    ppo::model::BaseEntity m_entity{ nullptr };
};

/** @brief Where the best model of the RLMission project is; a training from zero starts without one. */
std::filesystem::path BestMissionModel();

/**
 * @brief The policy of the best model of the RLMission project.
 * @return Null when the project has no best model.
 * @throws std::runtime_error naming this model when the network of the project cannot read it.
 */
std::unique_ptr<ppo::core::IPolicy> MakeMissionPolicy();

/**
* @brief Training agent used for the mission task.
*/
class TargetSelectorTrainingAgent :
    public ppo::model::TrainingAgent<StatesAndActionsForMission>
{
public:
    /**
    * @brief Base training-agent alias.
    */
    using Base = ppo::model::TrainingAgent<StatesAndActionsForMission>;

    /**
    * @brief Creates the mission training agent for one entity.
    * @param entity Controlled entity wrapper.
    */
    explicit TargetSelectorTrainingAgent(ppo::model::BaseEntity& entity) :
        Base(&(entity.add<StatesAndActionsForMission>(entity)))
    {
        m_entity = entity;
    }

private:
    /**
    * @brief Resets mission-specific training-side state.
    */
    void Init(void) final;
    /**
    * @brief Computes the mission reward decomposition for one step.
    * @return True when the episode should stop.
    */
    bool RewardFunction(void) noexcept final;

    /**
    * @brief Controlled entity wrapper.
    */
    ppo::model::BaseEntity m_entity{ nullptr };
    /**
    * @brief True once previous-step memories have been initialized.
    */
    bool m_stepMemoryInitialized{ false };
    /**
    * @brief True once the intercept reward has already been granted.
    */
    bool m_interceptReward{ false };
    /**
    * @brief True once the threat-margin memory has been initialized.
    */
    bool m_threatMarginInitialized{ false };
    /**
    * @brief Previous distance to the primary target.
    */
    float m_prevTargetRange{ 0.F };
    /**
    * @brief Time spent outside the allowed area.
    */
    float m_timeOutOfArea{ 0.F };
    /**
    * @brief Previous normalized margin to the nearest SAM danger area.
    */
    float m_prevThreatMargin{ 0.F };
};

/**
* @brief Production agent used for mission inference and evaluation.
*/
class TargetSelectorProdAgent :
    public ppo::model::ProdAgent<StatesAndActionsForMission>
{
public:
    /**
    * @brief Base production-agent alias.
    */
    using Base = ppo::model::ProdAgent<StatesAndActionsForMission>;

    /**
    * @brief Creates the agent of an opponent, which plays the best model of RLMission.
    * @details It stays idle without one, or, with a message, when this model is of another network: the
    *          training of a new network starts so.
    * @param entity Controlled entity wrapper.
    */
    explicit TargetSelectorProdAgent(ppo::model::BaseEntity& entity);

    /**
    * @brief The same agent playing a given policy (ppokit-run's evaluation through the environment DLL).
    * @param entity Controlled entity wrapper.
    * @param policy Policy to play.
    */
    TargetSelectorProdAgent(ppo::model::BaseEntity& entity, std::unique_ptr<ppo::core::IPolicy> policy) :
        Base(&(entity.add<StatesAndActionsForMission>(entity)), std::move(policy))
    {
        m_entity = entity;
    }

private:
    /**
    * @brief Resets mission-specific production-side state.
    */
    void Init(void) final;

    /**
    * @brief Controlled entity wrapper.
    */
    ppo::model::BaseEntity m_entity{ nullptr };
};

} /* rl */
