# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The versioned checkpoints through the network and environment ABIs, with the DLLs of every project
# (ppo_test_published_models, in Examples/*/projects).
add_executable(PPOKitPublishedModelsTests published_models_tests.cpp)
target_link_libraries(PPOKitPublishedModelsTests PRIVATE
    PPOKit::Network PPOKit::Evaluation PPOKit::Schema PPOKit::Artifacts)
target_compile_definitions(PPOKitPublishedModelsTests PRIVATE PPOKIT_PROGRAM_REGISTRY="${PPO_PROGRAM_REGISTRY}")
if (TARGET project_dlls)
    add_dependencies(PPOKitPublishedModelsTests project_dlls)
endif()

# The installation that the other tests use (cmake/Tests.cmake).
ppo_add_command_test(PPOTrial_install_projects WITHOUT_PROJECTS
    COMMAND ${CMAKE_COMMAND} -DBUILD=${CMAKE_BINARY_DIR} -DCONFIG=$<CONFIG> -DTREE=${PPO_TEST_TREE}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/install_test_tree.cmake)
set_tests_properties(PPOTrial_install_projects PROPERTIES FIXTURES_SETUP ppo_projects_installed)
# What was trained or changed in a copy stays (cmake/InstallFiles.cmake).
ppo_add_command_test(PPOTrial_install_files WITHOUT_PROJECTS
    COMMAND ${CMAKE_COMMAND} -DWORK=${PPO_TEST_TREE}/work/install_files
        -P ${CMAKE_CURRENT_SOURCE_DIR}/install_files_tests.cmake)
