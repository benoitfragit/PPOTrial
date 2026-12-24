// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/test_project.hpp
 * @brief A temporary copy of the Cloudbreak project's configuration, for tests that edit it.
 *
 * Why it matters: tests can edit settings without touching the repository's project.
 */
#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>

namespace ppo::examples::cloudbreak::tests {

/** @brief The repository's Cloudbreak project (CLOUDBREAK_PROJECT of the build). */
inline std::filesystem::path RepositoryProject()
{
    return std::filesystem::path(CLOUDBREAK_PROJECT);
}

/**
 * @brief In a copy of the project, names the neural pilot of config/mission_control.json by its
 *        path in the repository: the project's relative path ("../CloudbreakPilot") does not
 *        lead to it from the copy.
 */
inline void PointPilotAtRepository(std::filesystem::path const& copy)
{
    std::filesystem::path const file = copy / "config" / "mission_control.json";
    nlohmann::ordered_json document;
    {
        std::ifstream input(file);
        document = nlohmann::ordered_json::parse(input);
    }
    nlohmann::ordered_json& pilot = document.at("pilot");
    if (pilot.value("kind", std::string()) != "neural")
    {
        return;
    }
    std::filesystem::path const project = std::filesystem::absolute(RepositoryProject() / pilot.at("project").get<std::string>());
    pilot["project"] = project.lexically_normal().generic_string();
    std::ofstream output(file);
    output << document.dump(2) << '\n';
}

/** @brief A private copy of the project's configuration folders, removed with the object. */
class TemporaryProject final
{
public:
    TemporaryProject()
    {
        auto const stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() / ("cloudbreak-test-" + std::to_string(stamp));
        std::filesystem::create_directories(path_);
        for (char const* folder : {"config", "aircraft", "weapons", "red_types"})
        {
            if (std::filesystem::is_directory(RepositoryProject() / folder))
            {
                std::filesystem::copy(RepositoryProject() / folder, path_ / folder,
                    std::filesystem::copy_options::recursive);
            }
        }
        PointPilotAtRepository(path_);
    }

    ~TemporaryProject()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    TemporaryProject(TemporaryProject const&) = delete;
    TemporaryProject& operator=(TemporaryProject const&) = delete;

    std::filesystem::path const& Path() const noexcept { return path_; }

    /** @brief Rewrites the JSON file `relative` after `edit` changed its document. */
    void Edit(std::string const& relative, std::function<void(nlohmann::json&)> const& edit) const
    {
        std::filesystem::path const file = path_ / relative;
        nlohmann::json document;
        {
            std::ifstream input(file);
            document = nlohmann::json::parse(input);
        }
        edit(document);
        std::ofstream output(file);
        output << document.dump(2) << '\n';
    }

    /** @brief Replaces the file `relative` by `text`. */
    void Write(std::string const& relative, std::string const& text) const
    {
        std::ofstream output(path_ / relative);
        output << text;
    }

private:
    std::filesystem::path path_;
};

/**
 * @brief Gives every aircraft of a project copy the gun of the engine's tests: no project
 *        carries one (the missile is the only weapon), but the engine still flies bullets.
 * @details Copies tests/data/weapons/m3.json into the copy, names it as the Blues' weapon
 *          and every red type's, with the gunnery of tests/data/red_type_guns.json.
 */
inline void ArmProject(TemporaryProject const& project)
{
    std::filesystem::path const data(CLOUDBREAK_TEST_DATA);
    std::filesystem::copy_file(data / "weapons" / "m3.json", project.Path() / "weapons" / "m3.json",
        std::filesystem::copy_options::overwrite_existing);
    nlohmann::json guns;
    {
        std::ifstream input(data / "red_type_guns.json");
        guns = nlohmann::json::parse(input);
    }
    project.Edit("config/arena.json", [](nlohmann::json& arena) { arena["blue_weapon"] = "m3"; });
    for (auto const& entry : std::filesystem::directory_iterator(project.Path() / "red_types"))
    {
        std::string const name = entry.path().stem().string();
        project.Edit("red_types/" + entry.path().filename().string(), [&](nlohmann::json& type) {
            type["weapon"] = "m3";
            type["behaviour"].update(guns.at(name));
        });
    }
}

} // namespace ppo::examples::cloudbreak::tests
