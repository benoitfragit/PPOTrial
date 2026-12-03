/**
 * @file Examples/Cloudbreak/tests/test_project.hpp
 * @brief A temporary copy of the Cloudbreak project's configuration, for tests that edit it.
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

} // namespace ppo::examples::cloudbreak::tests
