# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Domain-to-policy templates stay at the integration edge: training agents are driven by
# the environment DLL (ppokit-run learns), production agents run a policy given by their domain.
# A production policy is a client of the network library of its PPOKit project.
add_library(NetworkPolicy STATIC data/network_policy.hpp data/network_policy.cpp)
target_include_directories(NetworkPolicy PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(NetworkPolicy PUBLIC GenericRLCore PRIVATE PPOKit::Network PPOKit::Schema ${CMAKE_DL_LIBS})
target_compile_features(NetworkPolicy PUBLIC cxx_std_17)
target_compile_definitions(NetworkPolicy PRIVATE
    PPO_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
add_dependencies(NetworkPolicy ppokit_graph_network)

add_library(GenericRLBindings INTERFACE)
target_sources(GenericRLBindings INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/data/prodagent.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/data/trainingagent.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/data/trainingagent_def.hpp")
target_include_directories(GenericRLBindings INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(GenericRLBindings INTERFACE
    GenericSerializer LegacyAgentAPI GenericRLCore NetworkPolicy)
target_compile_features(GenericRLBindings INTERFACE cxx_std_17)

if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    add_executable(TrainingAgentTests "${CMAKE_CURRENT_SOURCE_DIR}/tests/training_agent_tests.cpp")
    target_link_libraries(TrainingAgentTests PRIVATE GenericRLBindings)
    add_test(NAME TrainingAgentTests COMMAND TrainingAgentTests)
endif()
