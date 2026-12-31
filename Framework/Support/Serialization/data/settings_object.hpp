// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Framework/Support/Serialization/data/settings_object.hpp
 * @brief Strict reading of the JSON settings files of the 2D examples.
 * @details Header-only, on nlohmann_json alone: the headers of BlueDefense are tested without the ECS world.
 */
#pragma once

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppo::serialization {

/** @brief The document of a JSON file. @throws std::runtime_error naming the file: missing, or not valid JSON. */
inline nlohmann::json ReadJsonFile(std::filesystem::path const& file)
{
    std::ifstream stream(file);
    if (!stream)
        throw std::runtime_error(file.string() + ": cannot open the file");
    try
    {
        return nlohmann::json::parse(stream);
    }
    catch (nlohmann::json::exception const& error)
    {
        throw std::runtime_error(file.string() + ": not valid JSON: " + error.what());
    }
}

/**
 * @brief Runs `operation`, whose errors come from the content of `file` and do not name it.
 * @return The result of `operation`.
 * @throws std::runtime_error when `operation` throws: "<file>: <text of the error>".
 */
template<typename Operation>
auto NamingFile(std::filesystem::path const& file, Operation&& operation)
{
    try
    {
        return operation();
    }
    catch (std::exception const& error)
    {
        throw std::runtime_error(file.string() + ": " + error.what());
    }
}

/**
 * @brief Reads the keys of one JSON object by their names.
 * @details Every error is a std::runtime_error with the file, the path of the key, then its value and the reason:
 *
 *     scenario.json: blueDefense.redTeam.activeCount: 11 is not from 0 to 10
 *
 * Finish refuses the keys that nobody read: there, a misspelt key never passes silently.
 */
class SettingsObject final
{
public:
    /**
     * @brief Opens a settings file.
     * @throws std::runtime_error naming the file: missing, not valid JSON, or not of "formatVersion" 2, the only one.
     */
    static SettingsObject Open(std::filesystem::path const& file)
    {
        SettingsObject document(ReadJsonFile(file), "", file.string());
        if (document.Integer("formatVersion") != 2)
            document.Fail("formatVersion", "is not supported, only 2 is");
        return document;
    }

    /**
     * @param value The JSON object.
     * @param path Dotted path of the object in its file, empty for the whole document.
     * @param file The file, empty when the errors do not name it (NamingFile).
     * @throws std::runtime_error when `value` is not an object.
     */
    SettingsObject(nlohmann::json value, std::string path, std::string file = {})
        : m_value(std::move(value)), m_path(std::move(path)), m_file(std::move(file))
    {
        if (!m_value.is_object())
            Throw(m_path.empty() ? "the document" : m_path, Shown(m_value) + " is not an object");
    }

    /** @brief Whether the object has the key. */
    bool Has(std::string const& key) const { return m_value.contains(key); }

    /** @brief The keys of the object, in alphabetical order. */
    std::vector<std::string> Keys() const
    {
        std::vector<std::string> keys;
        for (auto const& item : m_value.items())
            keys.push_back(item.key());
        return keys;
    }

    /** @brief The value of a key, which must be there, as every reader below requires unless it says otherwise. */
    nlohmann::json const& Value(std::string const& key) const
    {
        auto const found = m_value.find(key);
        if (found == m_value.end())
            Throw(PathOf(key), "missing key");
        m_read.insert(key);
        return *found;
    }

    /** @brief A nested object. */
    SettingsObject Object(std::string const& key) const { return {Value(key), PathOf(key), m_file}; }

    /** @brief The objects of an array, whose paths end with their index: `items[0]`. */
    std::vector<SettingsObject> Objects(std::string const& key) const
    {
        nlohmann::json const& values = Value(key);
        if (!values.is_array())
            Fail(key, "is not an array");
        std::vector<SettingsObject> result;
        for (nlohmann::json const& value : values)
            result.emplace_back(value, PathOf(key) + "[" + std::to_string(result.size()) + "]", m_file);
        return result;
    }

    /** @brief A text that is not empty. */
    std::string Text(std::string const& key) const
    {
        nlohmann::json const& value = Value(key);
        if (!value.is_string())
            Fail(key, "is not a text");
        if (value == "")
            Fail(key, "is an empty text");
        return value.get<std::string>();
    }

    /** @brief A text that may be left out or empty: it is empty then. */
    std::string OptionalText(std::string const& key) const
    {
        return Has(key) && Value(key) != "" ? Text(key) : std::string{};
    }

    /** @brief true or false. */
    bool Flag(std::string const& key) const
    {
        nlohmann::json const& value = Value(key);
        if (!value.is_boolean())
            Fail(key, "is neither true nor false");
        return value.get<bool>();
    }

    /** @brief A finite number. */
    float Number(std::string const& key) const
    {
        nlohmann::json const& value = Value(key);
        float const number = value.is_number() ? value.get<float>() : std::numeric_limits<float>::quiet_NaN();
        if (!std::isfinite(number))
            Fail(key, "is not a finite number");
        return number;
    }

    /** @brief A number from `minimum` to `maximum`. */
    float Number(std::string const& key, float const minimum, float const maximum) const
    {
        float const number = Number(key);
        if (number < minimum || number > maximum)
            FailRange(key, minimum, maximum);
        return number;
    }

    /** @brief A finite number, 0 or more. */
    float NotNegative(std::string const& key) const
    {
        float const number = Number(key);
        if (number < 0.F)
            Fail(key, "is below 0");
        return number;
    }

    /** @brief A finite number strictly above `limit`. */
    float Above(std::string const& key, float const limit) const
    {
        float const number = Number(key);
        if (number <= limit)
        {
            std::ostringstream reason;
            reason << "is not above " << limit;
            Fail(key, reason.str());
        }
        return number;
    }

    /** @brief An object that holds only two ordered numbers, under the names `minimum` and `maximum`. */
    std::pair<float, float> Range(std::string const& key, char const* const minimum, char const* const maximum) const
    {
        SettingsObject const range = Object(key);
        std::pair<float, float> const result{range.Number(minimum), range.Number(maximum)};
        range.Finish();
        if (result.first > result.second)
            Fail(key, std::string{"has its "} + minimum + " above its " + maximum);
        return result;
    }

    /** @brief An integer, which may be negative. */
    std::int64_t Integer(std::string const& key) const
    {
        nlohmann::json const& value = Value(key);
        if (!value.is_number_integer())
            Fail(key, "is not an integer");
        return value.get<std::int64_t>();
    }

    /** @brief An integer from `minimum` to `maximum`. */
    std::size_t Integer(std::string const& key, std::size_t const minimum, std::size_t const maximum) const
    {
        std::int64_t const value = Integer(key);
        auto const number = static_cast<std::size_t>(value);
        if (value < 0 || number < minimum || number > maximum)
            FailRange(key, minimum, maximum);
        return number;
    }

    /** @brief Accepts the keys of older files that no program reads any more: their values are ignored. */
    void Retired(std::initializer_list<char const*> const keys) const { m_read.insert(keys.begin(), keys.end()); }

    /** @brief Checks that every key of the object was read. @throws std::runtime_error naming an unknown one. */
    void Finish() const
    {
        for (std::string const& key : Keys())
            if (m_read.count(key) == 0U)
                Throw(PathOf(key), "unknown key");
    }

    /**
     * @brief Refuses the value of a key.
     * @param key Key of this object, or dotted path below it, such as `racetrack.widthMeters`.
     * @param reason Text that follows the value, such as "is out of range".
     */
    [[noreturn]] void Fail(std::string const& key, std::string const& reason) const
    {
        nlohmann::json::json_pointer place;
        std::istringstream names(key);
        for (std::string name; std::getline(names, name, '.');)
            place /= name;
        Throw(PathOf(key), (m_value.contains(place) ? Shown(m_value.at(place)) : "its value") + " " + reason);
    }

private:
    std::string PathOf(std::string const& key) const { return m_path.empty() ? key : m_path + "." + key; }

    /** @brief The text of a value in an error. A long list or object is cut: the reason follows it. */
    static std::string Shown(nlohmann::json const& value)
    {
        constexpr std::size_t longest = 120U;
        std::string const text = value.dump();
        // Cut in ASCII, never inside a character.
        return text.size() <= longest ? text : value.dump(-1, ' ', true).substr(0U, longest) + "...";
    }

    template<typename Bound>
    [[noreturn]] void FailRange(std::string const& key, Bound const minimum, Bound const maximum) const
    {
        std::ostringstream reason;
        reason << "is not from " << minimum << " to " << maximum;
        Fail(key, reason.str());
    }

    [[noreturn]] void Throw(std::string const& path, std::string const& problem) const
    {
        throw std::runtime_error((m_file.empty() ? "" : m_file + ": ") + path + ": " + problem);
    }

    nlohmann::json m_value;
    std::string m_path;
    std::string m_file;
    /** @brief The keys already read, for Finish: a caller only sees a constant object. */
    mutable std::set<std::string> m_read{};
};

} // namespace ppo::serialization
