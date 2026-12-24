// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Testing/check.hpp
 * @brief Minimal assertion helpers of the shared 3D bricks' tests (no test framework).
 * @details A test is a program: it throws on the first failed check, and CTest reports
 * the message. Header-only, no dependency.
 */
#pragma once

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace ppo::shared::testing {

/** @brief Throws `message` when `condition` is false. */
inline void Check(bool condition, std::string const& message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

/** @brief Whether two numbers differ by at most `tolerance`. */
inline bool Near(double first, double second, double tolerance = 1e-9) noexcept
{
    return std::abs(first - second) <= tolerance;
}

/** @brief Checks that `operation` throws a std::exception. */
template<typename Operation>
void Rejects(Operation&& operation, std::string const& message)
{
    bool rejected = false;
    try
    {
        operation();
    }
    catch (std::exception const&)
    {
        rejected = true;
    }
    Check(rejected, message);
}

/** @brief Checks that `operation` throws an exception whose text contains `fragment`. */
template<typename Operation>
void RejectsNaming(Operation&& operation, std::string const& fragment, std::string const& message)
{
    try
    {
        operation();
    }
    catch (std::exception const& failure)
    {
        Check(std::string(failure.what()).find(fragment) != std::string::npos,
            message + " (the error was: " + failure.what() + ")");
        return;
    }
    throw std::runtime_error(message + " (nothing was thrown)");
}

/** @brief Runs the tests of a program; prints the failure and returns the process exit code. */
template<typename Tests>
int Run(char const* name, Tests&& tests)
{
    try
    {
        tests();
    }
    catch (std::exception const& failure)
    {
        std::cerr << name << ": " << failure.what() << '\n';
        return 1;
    }
    std::cout << name << ": passed\n";
    return 0;
}

} // namespace ppo::shared::testing
