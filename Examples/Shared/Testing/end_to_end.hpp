// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Testing/end_to_end.hpp
 * @brief Helpers of the tests that run ppokit-run on a scratch copy of a project.
 * @details Header-only. ppo_add_test (cmake/PPOStudio.cmake) gives every test the path of
 * ppokit-run as PPOKIT_RUN; the test must depend on what the project loads.
 */
#pragma once

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

namespace ppo::shared::testing {

/** @brief Ordered: the order of the blocks of a network.json is part of the networks' identity. */
using Json = nlohmann::ordered_json;

/** @brief A new temporary folder, removed with the object: Debug and Release tests may run together. */
class ScratchFolder final
{
public:
    explicit ScratchFolder(std::string const& name)
        : path_(std::filesystem::temp_directory_path()
              / (name + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
    {
        std::filesystem::create_directories(path_);
    }
    ~ScratchFolder()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    ScratchFolder(ScratchFolder const&) = delete;
    ScratchFolder& operator=(ScratchFolder const&) = delete;

    std::filesystem::path const& Path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

/** @brief The document of a JSON file. @throws std::runtime_error naming the file. */
inline Json ReadJson(std::filesystem::path const& file)
{
    std::ifstream input(file);
    if (!input)
    {
        throw std::runtime_error(file.string() + ": cannot open the file");
    }
    return Json::parse(input);
}

/** @brief Writes a JSON file. */
inline void WriteJson(std::filesystem::path const& file, Json const& document)
{
    std::ofstream(file) << document.dump(2) << '\n';
}

/** @brief Rewrites a JSON file after `change` edited its document. */
template<typename Change>
void EditJson(std::filesystem::path const& file, Change&& change)
{
    Json document = ReadJson(file);
    change(document);
    WriteJson(file, document);
}

/** @brief Runs ppokit-run with `arguments`; returns its exit code (-1 when it was killed). */
inline int RunPpokit(std::string const& arguments)
{
    std::string const command = "\"" PPOKIT_RUN "\" " + arguments;
#if defined(_WIN32)
    // cmd.exe removes one pair of quotes around the whole command.
    return std::system(("\"" + command + "\"").c_str());
#else
    int const status = std::system(command.c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

/**
 * @brief Runs ppokit-run while the session receives, so that the socket's buffer never fills.
 * @param session A ppokit::view::ViewerSession listening to the port of the project's observer.
 * @return The exit code of ppokit-run.
 */
template<typename Session>
int RunWhileReceiving(std::string const& arguments, Session& session)
{
    // A flag of its own: a crashed program has a negative exit code on Windows.
    std::atomic<bool> done{false};
    int code = -1;
    std::thread run([&] {
        code = RunPpokit(arguments);
        done = true;
    });
    while (!done)
    {
        session.Poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    run.join();
    session.Poll();
    return code;
}

} // namespace ppo::shared::testing
