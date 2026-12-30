// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/config_reader.cpp
 * @brief Typed, range-checked access to a JSON configuration object.
 */
#include "config_reader.hpp"

#include <cmath>
#include <fstream>
#include <sstream>

namespace ppo::examples::cloudbreak {
namespace {

/** @brief A number without trailing zeros, for the error texts. */
std::string NumberText(double value)
{
    std::ostringstream stream;
    stream << value;
    return stream.str();
}

/** @brief "[minimum, maximum]", for the error texts. */
std::string RangeText(double minimum, double maximum)
{
    return "[" + NumberText(minimum) + ", " + NumberText(maximum) + "]";
}

} // namespace

ConfigNode::ConfigNode(nlohmann::json const& value, std::string file, std::string path)
    : value_(&value), file_(std::move(file)), path_(std::move(path))
{
    if (!value.is_object())
    {
        Fail("", "expected an object");
    }
}

std::string ConfigNode::PathOf(std::string const& key) const
{
    if (key.empty())
    {
        return path_.empty() ? std::string("(root)") : path_;
    }
    return path_.empty() ? key : path_ + "." + key;
}

void ConfigNode::Fail(std::string const& key, std::string const& reason) const
{
    throw ConfigError(file_ + ": " + PathOf(key) + ": " + reason);
}

nlohmann::json const& ConfigNode::Field(char const* key)
{
    auto const found = value_->find(key);
    if (found == value_->end())
    {
        Fail(key, "missing field");
    }
    read_.insert(key);
    return *found;
}

bool ConfigNode::Has(char const* key) const
{
    return value_->contains(key);
}

std::vector<std::string> ConfigNode::Keys() const
{
    std::vector<std::string> keys;
    for (auto const& item : value_->items())
    {
        keys.push_back(item.key());
    }
    return keys;
}

double ConfigNode::Number(char const* key, double minimum, double maximum)
{
    nlohmann::json const& field = Field(key);
    if (!field.is_number())
    {
        Fail(key, "expected a number");
    }
    double const number = field.get<double>();
    if (!std::isfinite(number) || number < minimum || number > maximum)
    {
        Fail(key, NumberText(number) + " is outside " + RangeText(minimum, maximum));
    }
    return number;
}

int ConfigNode::Integer(char const* key, int minimum, int maximum)
{
    nlohmann::json const& field = Field(key);
    if (!field.is_number_integer())
    {
        Fail(key, "expected an integer");
    }
    auto const number = field.get<long long>();
    if (number < minimum || number > maximum)
    {
        Fail(key, std::to_string(number) + " is outside [" + std::to_string(minimum) + ", " + std::to_string(maximum)
            + "]");
    }
    return static_cast<int>(number);
}

bool ConfigNode::Flag(char const* key)
{
    nlohmann::json const& field = Field(key);
    if (!field.is_boolean())
    {
        Fail(key, "expected true or false");
    }
    return field.get<bool>();
}

std::string ConfigNode::Text(char const* key)
{
    nlohmann::json const& field = Field(key);
    if (!field.is_string() || field.get<std::string>().empty())
    {
        Fail(key, "expected a non-empty text");
    }
    return field.get<std::string>();
}

shared::obsnorm::Domain ConfigNode::Range(char const* key, double minimum, double maximum)
{
    nlohmann::json const& field = Field(key);
    if (!field.is_array() || field.size() != 2 || !field[0].is_number() || !field[1].is_number())
    {
        Fail(key, "expected two numbers [low, high]");
    }
    shared::obsnorm::Domain const range{field[0].get<double>(), field[1].get<double>()};
    bool const finite = std::isfinite(range.minimum) && std::isfinite(range.maximum);
    if (!finite || range.minimum < minimum || range.maximum > maximum)
    {
        Fail(key, RangeText(range.minimum, range.maximum) + " is outside " + RangeText(minimum, maximum));
    }
    if (range.minimum > range.maximum)
    {
        Fail(key, "the low bound " + NumberText(range.minimum) + " is above the high bound "
            + NumberText(range.maximum));
    }
    return range;
}

shared::obsnorm::Domain ConfigNode::Domain(char const* key, double minimum, double maximum)
{
    shared::obsnorm::Domain const domain = Range(key, minimum, maximum);
    if (!shared::obsnorm::IsValid(domain))
    {
        Fail(key, "a normalization domain needs its low bound strictly below its high bound");
    }
    return domain;
}

ConfigNode ConfigNode::Object(char const* key)
{
    return ConfigNode(Field(key), file_, PathOf(key));
}

std::vector<ConfigNode> ConfigNode::Objects(char const* key, std::size_t minimumCount, std::size_t maximumCount)
{
    nlohmann::json const& field = Field(key);
    if (!field.is_array())
    {
        Fail(key, "expected an array");
    }
    if (field.size() < minimumCount || field.size() > maximumCount)
    {
        Fail(key, std::to_string(field.size()) + " elements, expected " + std::to_string(minimumCount) + " to "
            + std::to_string(maximumCount));
    }
    std::vector<ConfigNode> nodes;
    nodes.reserve(field.size());
    for (std::size_t index = 0; index < field.size(); ++index)
    {
        nodes.emplace_back(field[index], file_, PathOf(key) + "[" + std::to_string(index) + "]");
    }
    return nodes;
}

void ConfigNode::Finish() const
{
    for (auto const& item : value_->items())
    {
        if (read_.count(item.key()) == 0)
        {
            Fail(item.key(), "unknown field");
        }
    }
}

nlohmann::json ReadJsonFile(std::filesystem::path const& file)
{
    std::ifstream input(file);
    if (!input)
    {
        throw ConfigError(file.string() + ": cannot open the file");
    }
    try
    {
        return nlohmann::json::parse(input);
    }
    catch (nlohmann::json::exception const& failure)
    {
        throw ConfigError(file.string() + ": not valid JSON: " + failure.what());
    }
}

void RequireLearnerDiscount(std::filesystem::path const& project, double expected, std::string const& origin)
{
    // Discounts are written with a few digits: an honest copy agrees far below this.
    constexpr double Tolerance = 1e-9;
    std::filesystem::path const file = project / "training.json";
    nlohmann::json const document = ReadJsonFile(file);
    if (!document.contains("ppo") || !document.at("ppo").contains("gamma") || !document.at("ppo").at("gamma").is_number())
    {
        throw ConfigError(file.string() + ": ppo.gamma is missing");
    }
    double const learner = document.at("ppo").at("gamma").get<double>();
    if (std::abs(learner - expected) > Tolerance)
    {
        std::ostringstream message;
        message.precision(12);
        message << file.string() << ": ppo.gamma is " << learner << ", the rewards are built for " << expected << " ("
                << origin << "); with another discount the potentials no longer telescope";
        throw ConfigError(message.str());
    }
}

} // namespace ppo::examples::cloudbreak
