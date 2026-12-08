/**
 * @file PPOKit/include/ppokit/editor/console_lines.hpp
 * @brief What a line of the console is about: an evaluation, a warning, good news.
 * @details The studio shows what the launched program writes. The program is not known in
 * advance, so the lines are sorted by the words they use: rules of thumb that say where to
 * look, tested on what ppokit-run writes. No GUI: the studio filters and colors, the tests
 * check the sorting.
 */
#pragma once

#include <string_view>

namespace ppokit::editor {

/** @brief What one line of the console is about. A line may be several things at once. */
struct ConsoleLine final
{
    /** @brief Written by the studio itself: the command it started ("> ...") or its end ("< exit code 0"). */
    bool command = false;
    /** @brief About an evaluation campaign or the BEST policy. */
    bool evaluation = false;
    /** @brief A warning, an error or a refusal; also a program that ended with a failure code. */
    bool warning = false;
    /** @brief Good news to see at a glance: a campaign that passed, a policy promoted to BEST. */
    bool good = false;
};

/**
 * @brief Sorts one line of the console.
 * @param line The line, without its end of line.
 * @return What the line is about.
 */
ConsoleLine ClassifyConsoleLine(std::string_view line) noexcept;

/**
 * @brief Whether a line contains a text searched, whatever the case.
 * @param line The line.
 * @param search The text typed in the search field; empty matches every line.
 * @return True when `line` contains `search`.
 */
bool ConsoleLineContains(std::string_view line, std::string_view search) noexcept;

} // namespace ppokit::editor
