// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Files/tests/files_tests.cpp
 * @brief A file is looked for beside the program, then above it, and the nearest one is taken.
 */
#include "files.hpp"

#include "check.hpp"

#include <filesystem>
#include <fstream>
#include <utility>

namespace {

namespace fs = std::filesystem;
using ppo::shared::files::FindAbove;
using ppo::shared::testing::Check;
using ppo::shared::testing::RejectsNaming;

/** @brief A folder with one file, removed with the object. */
class Sample final
{
public:
    explicit Sample(fs::path folder) : folder_(std::move(folder))
    {
        fs::create_directories(folder_);
        std::ofstream(folder_ / "file.txt") << "sample";
    }
    ~Sample() { fs::remove_all(folder_); }
    Sample(Sample const&) = delete;
    Sample& operator=(Sample const&) = delete;

    fs::path const& Folder() const noexcept { return folder_; }

private:
    fs::path folder_;
};

void TestNearest(fs::path const& program)
{
    fs::path const here = FindAbove(program.filename()).parent_path();
    Check(here.is_absolute() && fs::equivalent(here, fs::absolute(program).parent_path()),
        "the search does not start beside the program");

    fs::path const name = "shared_files_tests_sample";
    fs::path const file = name / "file.txt";
    Sample const above(here.parent_path() / name);
    {
        Sample const beside(here / name);
        Check(FindAbove(file) == beside.Folder() / "file.txt", "the nearest file is not taken");
        Check(FindAbove(name) == beside.Folder(), "a folder is not found");
    }
    Check(FindAbove(file) == above.Folder() / "file.txt", "a file above the program is not found");
    RejectsNaming([] { (void)FindAbove("no/such/file.json"); }, "\"no/such/file.json\" is neither in " + here.string(),
        "a missing file is refused with its name and the folder searched");
}

} // namespace

int main(int, char** arguments)
{
    return ppo::shared::testing::Run("shared files", [arguments] { TestNearest(arguments[0]); });
}
