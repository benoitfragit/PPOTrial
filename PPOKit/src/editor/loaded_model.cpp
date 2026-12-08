/**
 * @file PPOKit/src/editor/loaded_model.cpp
 * @brief Reads the model identity ppokit-run prints (documented in the header).
 */
#include "ppokit/editor/loaded_model.hpp"

#include <cstddef>
#include <string_view>

namespace ppokit::editor {
namespace {

constexpr std::string_view ModelPrefix = "Model ";
constexpr std::string_view DigestPrefix = "SHA-256 ";
constexpr std::string_view UpdateLabel = "  update ";
/** @brief ppokit-run separates fields with two spaces, so that a path may hold single ones. */
constexpr std::string_view FieldSeparator = "  ";
/** @brief Characters of the digest shown in a status line. */
constexpr std::size_t ShortDigestLength = 12;

bool StartsWith(std::string_view text, std::string_view prefix) noexcept
{
    return text.substr(0, prefix.size()) == prefix;
}

/** @brief "Model <role>  <file>": the role and the file, or nothing for another line. */
std::optional<LoadedModel> ReadModelLine(std::string_view line)
{
    if (!StartsWith(line, ModelPrefix))
    {
        return std::nullopt;
    }
    std::string_view const fields = line.substr(ModelPrefix.size());
    std::size_t const separator = fields.find(FieldSeparator);
    if (separator == std::string_view::npos || separator == 0 || separator + FieldSeparator.size() >= fields.size())
    {
        return std::nullopt;
    }
    LoadedModel model;
    model.role = std::string(fields.substr(0, separator));
    model.file = std::string(fields.substr(separator + FieldSeparator.size()));
    return model;
}

/** @brief Fills the digest and the update from "SHA-256 <digest>  update <n>  ..."; false for another line. */
bool ReadDigestLine(std::string_view line, LoadedModel& model)
{
    if (!StartsWith(line, DigestPrefix))
    {
        return false;
    }
    std::string_view const fields = line.substr(DigestPrefix.size());
    std::size_t const digestEnd = fields.find(FieldSeparator);
    model.sha256 = std::string(fields.substr(0, digestEnd));
    model.update = "unknown";
    std::size_t const update = fields.find(UpdateLabel);
    if (update != std::string_view::npos)
    {
        std::string_view const value = fields.substr(update + UpdateLabel.size());
        model.update = std::string(value.substr(0, value.find(FieldSeparator)));
    }
    return !model.sha256.empty();
}

} // namespace

void LoadedModelTracker::StartRun() noexcept
{
    pending_.reset();
    model_.reset();
}

void LoadedModelTracker::Read(std::string const& line)
{
    if (std::optional<LoadedModel> model = ReadModelLine(line))
    {
        pending_ = std::move(model);
        return;
    }
    // The digest line follows its model line at once: any other line in between cancels it.
    if (pending_ && ReadDigestLine(line, *pending_))
    {
        model_ = std::move(pending_);
    }
    pending_.reset();
}

std::string DescribeLoadedModel(LoadedModel const& model)
{
    // The path is the program's text: its file name follows the last separator of either kind.
    std::size_t const separator = model.file.find_last_of("/\\");
    std::string const name = separator == std::string::npos ? model.file : model.file.substr(separator + 1);
    std::string digest = model.sha256.substr(0, ShortDigestLength);
    if (model.sha256.size() > ShortDigestLength)
    {
        digest += "...";
    }
    return model.role + ", update " + model.update + ", SHA-256 " + digest + "  " + name;
}

} // namespace ppokit::editor
