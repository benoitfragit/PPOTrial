/**
 * @file PPOKit/src/eval/best_store.cpp
 * @brief Reading and promoting the BEST policy of an evaluation suite.
 */
#include "ppokit/eval/best_store.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"

#include "../schema/json_validation.hpp"

#include <algorithm>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace ppokit::eval {
namespace {

using schema::detail::Json;

/** @brief Manifests that name their files by SHA-256: the fixed names, or a former generation named by content. */
constexpr char const* BestSchemaVersion = "ppokit.best/2";
/** @brief Former manifests: the policy file was named by suite and update only, without a digest. */
constexpr char const* FormerBestSchemaVersion = "ppokit.best/1";
/** @brief Hexadecimal digits of the digest kept in the file name of a former generation. */
constexpr std::size_t GenerationDigestDigits = 16;
/** @brief Fixed stems of the BEST files; each keeps the extension of the file it was copied from. */
constexpr char const* PolicyStem = "policy";
constexpr char const* TrainingStem = "training";
/** @brief A complete, checked copy waiting beside the file it replaces until the manifest names it. */
constexpr char const* PendingSuffix = ".new";
/** @brief Folder of best/ that keeps the BEST of each curriculum stage the project has left. */
constexpr char const* StagesFolder = "stages";

std::filesystem::path BestDirectory(std::filesystem::path const& checkpoints)
{
    return checkpoints / "best";
}

/** @brief The fixed name of a BEST file: `stem` with the extension of the file offered. */
std::string FixedName(char const* stem, std::filesystem::path const& offered)
{
    return stem + offered.extension().string();
}

/** @brief Check the generation names written by former manifests, including suites containing underscores. */
bool IsSuiteGeneration(std::string_view stem, std::string const& suite) noexcept
{
    if (stem.size() <= suite.size() || stem.compare(0, suite.size(), suite) != 0 || stem[suite.size()] != '_')
        return false;
    stem.remove_prefix(suite.size() + 1);
    auto const separator = stem.find('_');
    auto const update = stem.substr(0, separator);
    if (update.empty() || update.find_first_not_of("0123456789") != std::string_view::npos)
        return false;
    if (separator == std::string_view::npos) return true;  // best/1: <suite>_<update>
    auto const digest = stem.substr(separator + 1);
    return digest.size() == GenerationDigestDigits && digest.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

/** @brief The suite of a manifest and the files it names, without checking them. */
struct ManifestFiles final
{
    std::string suite;
    std::string policy;
    /** @brief Empty when the BEST has no training checkpoint. */
    std::string training;
};

/**
 * @brief Reads which files a manifest keeps, including for suites removed from eval/.
 * @return Nothing when `file` is not the BEST manifest its name announces.
 * @throws std::runtime_error when the file cannot be opened.
 */
std::optional<ManifestFiles> ReadManifestFiles(std::filesystem::path const& file)
{
    std::ifstream input(file, std::ios::binary);
    if (!input) throw std::runtime_error("cannot inspect BEST manifest " + file.string());
    auto const record = Json::parse(input, nullptr, false);
    if (!record.is_object() || !record.contains("schema") || !record.contains("suite")
        || (record.at("schema") != BestSchemaVersion && record.at("schema") != FormerBestSchemaVersion)
        || record.at("suite") != file.stem().string() || !record.contains("policy") || !record.at("policy").is_string())
        return std::nullopt;
    ManifestFiles files;
    files.suite = record.at("suite").get<std::string>();
    files.policy = record.at("policy").get<std::string>();
    if (record.contains("training") && record.at("training").is_string())
        files.training = record.at("training").get<std::string>();
    return files;
}

/** @brief Best-effort deletion on a failure path, where a second error must not hide the first. */
void RemoveQuietly(std::filesystem::path const& path) noexcept
{
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

/** @brief The pending copy of a BEST file. */
std::filesystem::path PendingPath(std::filesystem::path const& file)
{
    return artifacts::SuffixedPath(file, PendingSuffix);
}

/**
 * @brief Writes the pending copy of `file`: the bytes of `offered`, whose digest is `digest`.
 * @details The copy is made under a temporary name and checked before it becomes the pending
 * file (the offered file changed during the copy, or the copy is damaged): a pending file is
 * complete or absent. A pending file left by a promotion that never wrote its manifest is
 * replaced. The current `file` is not touched.
 * @throws std::runtime_error when the copy cannot be made or does not match `digest`.
 */
void StagePending(std::filesystem::path const& offered, std::string const& digest, std::filesystem::path const& file,
    char const* description)
{
    std::filesystem::path const pending = PendingPath(file);
    RemoveQuietly(pending);
    std::filesystem::path const temporary = artifacts::detail::UniqueTemporaryPath(pending, ".partial");
    try
    {
        std::filesystem::copy_file(offered, temporary);
        if (artifacts::Sha256OfFile(temporary) != digest)
        {
            throw std::runtime_error("the copy of " + offered.string() + " differs from the " + description);
        }
        artifacts::CommitTemporaryFile(temporary, pending, artifacts::AtomicWriteOptions::Binary(), "BEST file");
    }
    catch (...)
    {
        RemoveQuietly(temporary);
        throw;
    }
}

/**
 * @brief Gives `file` the bytes its manifest names, when a promotion stopped before doing so.
 * @details The caller holds the BEST lock. A pending copy whose digest is the manifest's
 * takes the fixed name; one that the manifest does not name belongs to a promotion that was
 * never committed and is left for the next promotion to replace. A former manifest without
 * a digest has no pending copy.
 */
void Settle(std::filesystem::path const& file, std::string const& digest)
{
    std::filesystem::path const pending = PendingPath(file);
    if (digest.empty() || !std::filesystem::exists(pending)) return;
    if (std::filesystem::exists(file) && artifacts::Sha256OfFile(file) == digest)
    {
        RemoveQuietly(pending);
        return;
    }
    if (artifacts::Sha256OfFile(pending) == digest)
    {
        artifacts::CommitTemporaryFile(pending, file, artifacts::AtomicWriteOptions::Binary(), "BEST file");
    }
}

/**
 * @brief Reads the manifest of `suite` without checking the files it names.
 * @throws std::runtime_error naming the manifest when it is damaged or belongs to another suite.
 */
BestRecord ParseManifestIn(std::filesystem::path const& directory, std::string const& suite)
{
    std::filesystem::path const manifest = directory / (suite + ".json");
    std::string const source = manifest.filename().string();
    BestRecord best;
    try
    {
        Json const root = Json::parse(schema::detail::ReadTextFile(manifest));
        bool const current = root.at("schema") == BestSchemaVersion;
        if ((!current && root.at("schema") != FormerBestSchemaVersion) || root.at("suite") != suite)
        {
            throw std::runtime_error("not the BEST manifest of suite '" + suite + "'");
        }
        best.update = root.at("update").get<std::uint64_t>();
        best.policy = directory / root.at("policy").get<std::string>();
        best.report = ReportFromJson(root.at("report").dump(), source);
        if (best.report.suite != suite) throw std::runtime_error("report belongs to another evaluation suite");
        if (root.contains("environment_state"))
        {
            best.environmentState = root.at("environment_state").get<std::string>();
        }
        if (root.contains("reward_weights")) best.rewardWeights = root.at("reward_weights").get<std::vector<double>>();
        if (current)
        {
            best.sha256 = root.at("sha256").get<std::string>();
            if (best.sha256.size() != 64)
                throw std::runtime_error("invalid SHA-256 in BEST manifest");
            if (!best.report.policySha256.empty() && best.report.policySha256 != best.sha256)
                throw std::runtime_error("BEST report and manifest identify different policies");
        }
        if (root.contains("training"))
        {
            best.training = directory / root.at("training").get<std::string>();
            best.trainingSha256 = root.at("training_sha256").get<std::string>();
            if (best.trainingSha256.size() != 64)
                throw std::runtime_error("invalid training SHA-256 in BEST manifest");
        }
    }
    catch (std::exception const& error)
    {
        throw std::runtime_error(manifest.string() + ": " + error.what());
    }
    return best;
}

/** @brief The manifest of the project's BEST: checkpoints/best/<suite>.json (ParseManifestIn). */
BestRecord ParseManifest(std::filesystem::path const& checkpoints, std::string const& suite)
{
    return ParseManifestIn(BestDirectory(checkpoints), suite);
}

/** @brief Whether a promotion left a pending copy of one of the files of `best`. */
bool HasPendingFile(BestRecord const& best)
{
    return std::filesystem::exists(PendingPath(best.policy))
        || (!best.training.empty() && std::filesystem::exists(PendingPath(best.training)));
}

/** @brief Finishes, under the BEST lock, a promotion whose manifest was written. */
void SettleFiles(BestRecord const& best)
{
    Settle(best.policy, best.sha256);
    if (!best.training.empty()) Settle(best.training, best.trainingSha256);
}

/**
 * @brief Checks one file of a BEST against its manifest.
 * @param digest Empty for a former manifest, whose policy is read as it is.
 * @throws std::runtime_error naming the manifest when the file is missing or holds other bytes.
 */
void RequireFile(std::filesystem::path const& manifest, std::filesystem::path const& file, std::string const& digest,
    char const* role, char const* expected)
{
    if (!std::filesystem::exists(file))
    {
        throw std::runtime_error(manifest.string() + ": its " + role + " " + file.string() + " is missing");
    }
    if (!digest.empty() && artifacts::Sha256OfFile(file) != digest)
    {
        throw std::runtime_error(manifest.string() + ": its " + role + " " + file.string() + " does not hold "
            + expected + " (SHA-256 differs)");
    }
}

/** @brief Checks the files of `best` against its manifest (RequireFile). */
void RequireFiles(std::filesystem::path const& manifest, BestRecord const& best)
{
    RequireFile(manifest, best.policy, best.sha256, "policy", "the weights that were evaluated");
    if (!best.training.empty())
    {
        RequireFile(manifest, best.training, best.trainingSha256, "training checkpoint",
            "the training state of the weights that were evaluated");
    }
}

/** @brief Whether `file` exists and holds the bytes of `digest` (any bytes for a former manifest without digest). */
bool HoldsDigest(std::filesystem::path const& file, std::string const& digest)
{
    return std::filesystem::exists(file) && (digest.empty() || artifacts::Sha256OfFile(file) == digest);
}

/** @brief Whether every file of `best` is in place with the bytes its manifest names. */
bool FilesInPlace(BestRecord const& best)
{
    return HoldsDigest(best.policy, best.sha256)
        && (best.training.empty() || HoldsDigest(best.training, best.trainingSha256));
}

/** @brief The BEST of `suite` once its files are in place and checked; the caller holds the BEST lock. */
std::optional<BestRecord> ReadSettledBest(std::filesystem::path const& checkpoints, std::string const& suite)
{
    std::filesystem::path const manifest = BestManifest(checkpoints, suite);
    if (!std::filesystem::exists(manifest)) return std::nullopt;
    BestRecord best = ParseManifest(checkpoints, suite);
    SettleFiles(best);
    RequireFiles(manifest, best);
    return best;
}

/**
 * @brief Refuses a promotion whose fixed file names another suite's BEST already uses.
 * @details A project keeps one BEST: two suites that both rank it would overwrite each
 * other's files while each manifest still named its own digests.
 * @throws std::runtime_error naming the suite that owns the files.
 */
void RequireFilesFree(std::filesystem::path const& directory, std::string const& suite, std::string const& policyName,
    std::string const& trainingName)
{
    for (auto const& entry : std::filesystem::directory_iterator(directory))
    {
        if (!entry.is_regular_file() || entry.path().extension() != ".json") continue;
        auto const files = ReadManifestFiles(entry.path());
        if (!files || files->suite == suite) continue;
        if (files->policy == policyName || files->training == trainingName)
        {
            throw std::runtime_error("the BEST files of " + directory.string() + " belong to suite '" + files->suite
                + "': a project keeps one BEST, so only one suite may declare \"best\"");
        }
    }
}

/** @brief Whether a curriculum stage name can be a folder name as it is. */
bool IsFolderName(std::string const& name) noexcept
{
    constexpr std::size_t longest = 64;
    return !name.empty() && name.size() <= longest
        && std::all_of(name.begin(), name.end(), [](char const character) {
               return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z')
                   || (character >= '0' && character <= '9') || character == '_' || character == '-';
           });
}

/**
 * @brief Copies one file of a BEST into a stage folder, checked against the manifest's digest.
 * @param digest Empty for a former manifest, whose policy is copied as it is.
 * @throws std::runtime_error when the copy cannot be made or does not hold the manifest's bytes.
 */
void CopyChecked(std::filesystem::path const& source, std::string const& digest, std::filesystem::path const& target)
{
    std::filesystem::path const temporary = artifacts::detail::UniqueTemporaryPath(target, ".partial");
    try
    {
        std::filesystem::copy_file(source, temporary);
        if (!digest.empty() && artifacts::Sha256OfFile(temporary) != digest)
        {
            throw std::runtime_error("the copy of " + source.string() + " differs from its BEST manifest");
        }
        artifacts::CommitTemporaryFile(temporary, target, artifacts::AtomicWriteOptions::Binary(), "stage BEST file");
    }
    catch (...)
    {
        RemoveQuietly(temporary);
        throw;
    }
}

/**
 * @brief Keeps `best`, the BEST of the curriculum stage the project leaves, in its stage folder.
 * @details The caller holds the BEST lock and has not yet touched the BEST. The stage folder
 * is a BEST of its own: the same manifest beside copies of the files it names. A manifest
 * already there is removed first and written last, so the folder never names files it does
 * not hold; a failure leaves the project's BEST as it was.
 * @throws std::runtime_error when a copy cannot be made or checked.
 */
void KeepStageBest(std::filesystem::path const& checkpoints, std::string const& suite, BestRecord const& best)
{
    std::filesystem::path const directory = StageBestDirectory(checkpoints, *best.report.curriculum);
    std::filesystem::path const manifest = directory / (suite + ".json");
    std::filesystem::create_directories(directory);
    std::filesystem::remove(manifest);
    CopyChecked(best.policy, best.sha256, directory / best.policy.filename());
    if (!best.training.empty())
    {
        CopyChecked(best.training, best.trainingSha256, directory / best.training.filename());
    }
    std::string const text = schema::detail::ReadTextFile(BestManifest(checkpoints, suite));
    artifacts::WriteFileAtomically(
        manifest, [&](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{}, "stage BEST manifest");
}

} // namespace

std::filesystem::path BestManifest(std::filesystem::path const& checkpoints, std::string const& suite)
{
    return BestDirectory(checkpoints) / (suite + ".json");
}

std::filesystem::path StageBestDirectory(std::filesystem::path const& checkpoints, CurriculumStage const& stage)
{
    return BestDirectory(checkpoints) / StagesFolder
        / (IsFolderName(stage.name) ? stage.name : "stage-" + std::to_string(stage.index + 1));
}

std::optional<BestRecord> ReadStageBest(std::filesystem::path const& checkpoints, std::string const& suite,
    CurriculumStage const& stage)
{
    std::filesystem::path const directory = StageBestDirectory(checkpoints, stage);
    std::filesystem::path const manifest = directory / (suite + ".json");
    if (!std::filesystem::exists(manifest)) return std::nullopt;
    BestRecord best = ParseManifestIn(directory, suite);
    RequireFiles(manifest, best);
    return best;
}

std::vector<std::filesystem::path> BestRunFiles(std::filesystem::path const& checkpoints,
    std::vector<EvaluationSuite> const& configured, std::filesystem::path const& policyFile)
{
    auto const directory = BestDirectory(checkpoints);
    if (!std::filesystem::is_directory(directory)) return {};
    auto const currentExtension = policyFile.extension();
    // Former generations are recognized by suite and extension; current files by the name a manifest gives them.
    std::set<std::pair<std::string, std::filesystem::path>> owners;
    std::set<std::string> named;
    for (auto const& suite : configured) owners.emplace(suite.name, currentExtension);
    std::vector<std::filesystem::path> files, candidates;
    for (auto const& entry : std::filesystem::directory_iterator(directory))
    {
        if (!entry.is_regular_file()) continue;  // Folders: the stage BESTs below, or native gate champions.
        auto const& file = entry.path();
        auto const stem = file.stem().string();
        if (file.extension() == ".json")
        {
            auto const kept = ReadManifestFiles(file);
            if (kept)
            {
                owners.emplace(stem, std::filesystem::path(kept->policy).extension());
                named.insert(kept->policy);
                if (!kept->training.empty()) named.insert(kept->training);
            }
            if (kept || owners.count({stem, currentExtension}) != 0)
            {
                files.push_back(file);
                continue;
            }
        }
        candidates.push_back(file);
    }
    for (auto const& file : candidates)
    {
        auto const name = file.filename().string();
        auto const stem = file.stem().string();
        auto const extension = file.extension();
        // A pending copy belongs to the file it would replace.
        bool const pendingOfNamed = extension == PendingSuffix && named.count(stem) != 0;
        auto const matches = [&](auto const& owner) {
            return extension == owner.second && IsSuiteGeneration(stem, owner.first);
        };
        if (named.count(name) != 0 || pendingOfNamed || std::any_of(owners.begin(), owners.end(), matches))
            files.push_back(file);
    }
    // The BEST of the stages the run has left belong to the run: the folder is archived whole.
    if (std::filesystem::is_directory(directory / StagesFolder)) files.push_back(directory / StagesFolder);
    return files;
}

std::optional<BestRecord> ReadBest(std::filesystem::path const& checkpoints, std::string const& suite)
{
    if (!std::filesystem::exists(BestManifest(checkpoints, suite)))
    {
        return std::nullopt;
    }
    // Readers do not take the lock while the manifest and its files agree. Otherwise a
    // promotion is in progress (the lock waits for it), was interrupted after its manifest
    // (it is finished here), or the BEST is damaged (the checked read says how).
    BestRecord best = ParseManifest(checkpoints, suite);
    if (!HasPendingFile(best) && FilesInPlace(best))
    {
        return best;
    }
    artifacts::detail::ScopedPathLock const lock(checkpoints, "BEST publication");
    return ReadSettledBest(checkpoints, suite);
}

bool OfferBest(std::filesystem::path const& checkpoints, EvaluationSuite const& suite, std::uint64_t update,
    BestCandidate const& candidate, EvaluationReport const& report,
    std::optional<std::string> const& environmentState, std::vector<double> const& rewardWeights)
{
    // Serialize the rank decision as well as the commit: readers stay lock-free because the
    // fixed files only change after the manifest names their new digests.
    artifacts::detail::ScopedPathLock const lock(checkpoints, "BEST publication");
    if (report.suite != suite.name)
        throw std::invalid_argument("cannot promote a report from another evaluation suite");
    if (!report.Passed())
    {
        return false;
    }
    std::optional<BestRecord> const incumbent = ReadSettledBest(checkpoints, suite.name);
    if (incumbent && !RanksAbove(report, incumbent->report, suite.best))
    {
        return false;
    }
    // The writable aliases may have changed since the actor was loaded for the campaign.
    auto const& digest = report.policySha256;
    if (digest.empty() || artifacts::Sha256OfFile(candidate.policy) != digest)
        throw std::runtime_error("BEST candidate differs from the policy evaluated: " + candidate.policy.string());
    if (candidate.trainingSha256.empty() || artifacts::Sha256OfFile(candidate.training) != candidate.trainingSha256)
        throw std::runtime_error("BEST candidate's training checkpoint differs from the one published with the "
            "policy evaluated: " + candidate.training.string());
    std::filesystem::path const directory = BestDirectory(checkpoints);
    std::filesystem::create_directories(directory);
    std::string const policyName = FixedName(PolicyStem, candidate.policy);
    std::string const trainingName = FixedName(TrainingStem, candidate.training);
    RequireFilesFree(directory, suite.name, policyName, trainingName);
    // The curriculum moves the BEST to another stage: the BEST of the stage it leaves is kept.
    if (incumbent && incumbent->report.curriculum && report.curriculum
        && incumbent->report.curriculum->index != report.curriculum->index)
    {
        KeepStageBest(checkpoints, suite.name, *incumbent);
    }
    // Both copies are complete and checked before the manifest names them, so a failure up
    // to the manifest leaves the previous BEST as it was.
    StagePending(candidate.policy, digest, directory / policyName, "policy evaluated");
    StagePending(candidate.training, candidate.trainingSha256, directory / trainingName,
        "training checkpoint published with the policy evaluated");
    Json manifest = Json::object();
    manifest["schema"] = BestSchemaVersion;
    manifest["suite"] = suite.name;
    manifest["update"] = update;
    manifest["policy"] = policyName;
    manifest["sha256"] = digest;
    manifest["training"] = trainingName;
    manifest["training_sha256"] = candidate.trainingSha256;
    if (environmentState) manifest["environment_state"] = *environmentState;
    if (!rewardWeights.empty()) manifest["reward_weights"] = rewardWeights;
    manifest["report"] = Json::parse(report.ToJson());
    std::string const text = manifest.dump(2) + "\n";
    artifacts::WriteFileAtomically(
        BestManifest(checkpoints, suite.name), [&](std::ostream& out) { out << text; },
        artifacts::AtomicWriteOptions{}, "BEST manifest");
    // The promotion is committed: the pending copies take the fixed names.
    Settle(directory / policyName, digest);
    Settle(directory / trainingName, candidate.trainingSha256);
    // Files the previous manifest kept under other names (a policy named by content, another
    // extension) are no longer the BEST.
    if (incumbent)
    {
        for (std::filesystem::path const& former : {incumbent->policy, incumbent->training})
        {
            if (!former.empty() && former != directory / policyName && former != directory / trainingName)
                RemoveQuietly(former);
        }
    }
    return true;
}

} // namespace ppokit::eval
