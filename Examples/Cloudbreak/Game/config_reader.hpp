// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Game/config_reader.hpp
 * @brief Reads the game's JSON configuration files with errors that name the faulty field.
 * @details A ConfigNode is one JSON object and the path that leads to it. Every getter
 * checks the type and the range of the field it reads and throws a ConfigError such as
 *
 *     arena.json: racetrack.turn_radius_m: 0 is outside [200, 5000]
 *
 * A field nobody read is an error too (Finish): a misspelt key never passes silently.
 */
#pragma once

#include "obsnorm.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppo::examples::cloudbreak {

/** @brief A configuration file is invalid; the text names the file and the field. */
class ConfigError final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief One JSON object of a configuration file, with the path of its fields. */
class ConfigNode final
{
public:
    /**
     * @param value The JSON object.
     * @param file Name of the file, for the errors.
     * @param path Dotted path of this object in the file (empty for the root).
     * @throws ConfigError when `value` is not an object.
     */
    ConfigNode(nlohmann::json const& value, std::string file, std::string path);

    /** @brief A finite number in [minimum, maximum]. */
    double Number(char const* key, double minimum, double maximum);
    /** @brief An integer in [minimum, maximum]. */
    int Integer(char const* key, int minimum, int maximum);
    /** @brief A true/false field. */
    bool Flag(char const* key);
    /** @brief A non-empty text. */
    std::string Text(char const* key);
    /** @brief Two numbers [low, high], both in [minimum, maximum], low <= high. */
    shared::obsnorm::Domain Range(char const* key, double minimum, double maximum);
    /** @brief Two numbers [low, high] with low strictly below high: a normalization domain. */
    shared::obsnorm::Domain Domain(char const* key, double minimum, double maximum);
    /** @brief A nested object. */
    ConfigNode Object(char const* key);
    /** @brief The objects of an array of `minimumCount` to `maximumCount` elements. */
    std::vector<ConfigNode> Objects(char const* key, std::size_t minimumCount, std::size_t maximumCount);
    /** @brief Whether the object has the field (it then must be read). */
    bool Has(char const* key) const;
    /** @brief Names of the fields of this object, in name order: for an object used as a map. */
    std::vector<std::string> Keys() const;

    /** @brief Throws a ConfigError at this object's field `key` (or at the object when empty). */
    [[noreturn]] void Fail(std::string const& key, std::string const& reason) const;
    /** @brief Checks that every field of the object was read. @throws ConfigError naming an unknown one. */
    void Finish() const;

private:
    nlohmann::json const& Field(char const* key);
    std::string PathOf(std::string const& key) const;

    nlohmann::json const* value_;
    std::string file_;
    std::string path_;
    std::set<std::string> read_;
};

/**
 * @brief Parses a JSON file.
 * @throws ConfigError when the file is missing or is not JSON, naming the file.
 */
nlohmann::json ReadJsonFile(std::filesystem::path const& file);

/**
 * @brief Checks that the learner of a project discounts as its rewards were built for.
 * @param project The PPOKit project: its training.json holds the learner's "ppo.gamma".
 * @param expected The discount the project's potentials telescope with.
 * @param origin Where `expected` comes from, for the message (files and fields).
 * @throws ConfigError when training.json is missing or its gamma differs from `expected`:
 *         the shaping would no longer be policy-invariant.
 */
void RequireLearnerDiscount(std::filesystem::path const& project, double expected, std::string const& origin);

} // namespace ppo::examples::cloudbreak
