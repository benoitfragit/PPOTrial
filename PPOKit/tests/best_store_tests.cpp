/**
 * @file PPOKit/tests/best_store_tests.cpp
 * @brief The BEST store keeps the policy that was evaluated and its training checkpoint under
 *        fixed names, checked by their SHA-256: the manifest commits a promotion, the previous
 *        BEST is kept on any failure, and an interrupted promotion is finished by the next reader.
 * @details Also the SHA-256 itself, on the FIPS 180-4 test vectors.
 */
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>

namespace {

namespace fs = std::filesystem;
using ppokit::artifacts::Sha256Hex;
using ppokit::eval::BestCandidate;
using ppokit::eval::EvaluationReport;
using ppokit::eval::EvaluationSuite;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void Write(fs::path const& path, std::string const& text)
{
    std::ofstream(path, std::ios::binary) << text;
}

std::string Read(fs::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

/** @brief True when `call` throws a std::exception whose message contains `expected`. */
template<typename Call>
bool Throws(Call&& call, std::string const& expected)
{
    try
    {
        call();
    }
    catch (std::exception const& error)
    {
        bool const matches = std::string(error.what()).find(expected) != std::string::npos;
        if (!matches)
        {
            std::cerr << "  message was: " << error.what() << '\n';
        }
        return matches;
    }
    return false;
}

/** @brief FIPS 180-4 examples, a message across the padding boundary, a file read in chunks. */
void Sha256Vectors(fs::path const& root)
{
    using ppokit::artifacts::Sha256Hex;
    Check(Sha256Hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "SHA-256 of nothing");
    Check(Sha256Hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 of abc");
    Check(Sha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
            == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "SHA-256 of the two-block example (56 bytes: the length goes to a second block)");
    std::string const million(1000000, 'a');
    Check(Sha256Hex(million) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        "SHA-256 of a million 'a'");
    Write(root / "million.txt", million);
    Check(ppokit::artifacts::Sha256OfFile(root / "million.txt") == Sha256Hex(million),
        "a file is hashed like its bytes, across read chunks");
    Check(Throws([&] { ppokit::artifacts::Sha256OfFile(root / "absent.txt"); }, "cannot open"),
        "hashing a missing file is an error");
}

EvaluationSuite Suite()
{
    std::string const task = R"({ "schema": "ppokit.task/1", "name": "landing",
      "observation": { "state": { "fields": ["x"] } },
      "actions": { "move": { "head": "gaussian", "names": ["dx"] } },
      "rewards": { "R": {} },
      "metrics": { "stopped": { "kind": "flag" } } })";
    auto const metrics = ppokit::schema::ParseTaskSchema(task, "task.json").metrics;
    return ppokit::eval::ParseEvaluationSuite(R"({ "schema": "ppokit.eval/1", "suite": "validation",
      "seeds": { "first": 1, "count": 4 }, "episodes": 1,
      "gates": { "stopped.rate": ">= 0.25" },
      "best": [ { "metric": "stopped.rate", "prefer": "higher" } ] })",
        "validation.json", metrics);
}

/** @brief A passed campaign that stopped `stops` of its 4 episodes. */
EvaluationReport Campaign(EvaluationSuite const& suite, std::size_t stops, fs::path const& policy)
{
    EvaluationReport report;
    report.suite = suite.name;
    report.policySha256 = ppokit::artifacts::Sha256OfFile(policy);
    for (std::size_t index = 0; index < suite.Episodes(); ++index)
    {
        ppokit::eval::EpisodeResult episode;
        episode.seed = suite.seeds[index];
        episode.length = 10;
        episode.terminated = true;
        episode.metrics = {index < stops ? 1.0 : 0.0};
        report.episodes.push_back(episode);
    }
    ppokit::eval::Summarize(suite, report);
    return report;
}

/** @brief The policy weights of the BEST of the suite, or "<none>". */
std::string BestWeights(fs::path const& checkpoints)
{
    auto const best = ppokit::eval::ReadBest(checkpoints, "validation");
    return best ? Read(best->policy) : std::string("<none>");
}

/** @brief The training state of the BEST of the suite, or "<none>". */
std::string BestTraining(fs::path const& checkpoints)
{
    auto const best = ppokit::eval::ReadBest(checkpoints, "validation");
    return best && !best->training.empty() ? Read(best->training) : std::string("<none>");
}

/**
 * @brief Writes the published files of a run (policy.ppokit and latest.ppokit of `checkpoints`)
 *        and returns them as a candidate, the training digest being the published one.
 */
BestCandidate Publish(fs::path const& checkpoints, std::string const& policy, std::string const& training)
{
    BestCandidate candidate;
    candidate.policy = checkpoints / "policy.ppokit";
    candidate.training = checkpoints / "latest.ppokit";
    Write(candidate.policy, policy);
    Write(candidate.training, training);
    candidate.trainingSha256 = Sha256Hex(training);
    return candidate;
}

/** @brief Offers `candidate` with a campaign of `stops` stops evaluated on its policy. */
bool Offer(fs::path const& checkpoints, EvaluationSuite const& suite, std::uint64_t update, BestCandidate const& candidate,
    std::size_t stops)
{
    return ppokit::eval::OfferBest(checkpoints, suite, update, candidate, Campaign(suite, stops, candidate.policy));
}

/** @brief Whether best/ holds a pending or temporary file. */
bool HasLeftover(fs::path const& checkpoints)
{
    for (auto const& entry : fs::directory_iterator(checkpoints / "best"))
    {
        std::string const name = entry.path().filename().string();
        if (name.find(".new") != std::string::npos || name.find(".partial") != std::string::npos) return true;
    }
    return false;
}

/** @brief A promotion keeps the policy and its training checkpoint under fixed names, and replaces both. */
void PromotionReplacesTheBest(fs::path const& root, EvaluationSuite const& suite)
{
    fs::path const checkpoints = root / "replaces";
    fs::create_directories(checkpoints);
    BestCandidate const first = Publish(checkpoints, "weights of training A", "optimizer of training A");
    Check(Offer(checkpoints, suite, 10, first, 2), "a first BEST is promoted");
    auto const best = ppokit::eval::ReadBest(checkpoints, "validation");
    Check(best && best->update == 10 && Read(best->policy) == "weights of training A"
            && best->sha256 == Sha256Hex("weights of training A")
            && best->policy == checkpoints / "best" / "policy.ppokit",
        "the BEST policy has a fixed name and the manifest keeps its digest");
    Check(best && Read(best->training) == "optimizer of training A"
            && best->trainingSha256 == Sha256Hex("optimizer of training A")
            && best->training == checkpoints / "best" / "training.ppokit",
        "the BEST keeps the training checkpoint of the same update, with its digest");

    // A fresh training reaches update 10 again with other weights and a better campaign.
    BestCandidate const second = Publish(checkpoints, "weights of training B", "optimizer of training B");
    Check(Offer(checkpoints, suite, 10, second, 3), "the better campaign of another training is promoted");
    Check(BestWeights(checkpoints) == "weights of training B" && BestTraining(checkpoints) == "optimizer of training B",
        "the BEST now holds the policy and the training state that were evaluated");
    Check(ppokit::eval::ReadBest(checkpoints, "validation")->policy == best->policy && !HasLeftover(checkpoints),
        "under the same file names, with nothing pending");
    Check(Offer(checkpoints, suite, 10, second, 4), "the same weights with a better campaign are promoted again");
    Check(!Offer(checkpoints, suite, 20, second, 1), "a campaign that does not rank above the BEST is not promoted");
    Check(ppokit::eval::ReadBest(checkpoints, "validation")->update == 10, "and the BEST keeps its update");
}

/** @brief A damaged or missing BEST is reported, and nothing replaces it silently. */
void DamagedBest(fs::path const& root, EvaluationSuite const& suite)
{
    fs::path const checkpoints = root / "damaged";
    fs::create_directories(checkpoints);
    BestCandidate const evaluated = Publish(checkpoints, "evaluated weights", "evaluated optimizer");
    Offer(checkpoints, suite, 10, evaluated, 2);
    auto const best = ppokit::eval::ReadBest(checkpoints, "validation");
    std::string const manifest = Read(ppokit::eval::BestManifest(checkpoints, "validation"));

    Write(best->policy, "evaluated weightz");
    Check(Throws([&] { ppokit::eval::ReadBest(checkpoints, "validation"); }, "SHA-256 differs"),
        "a corrupted BEST policy is refused");
    BestCandidate const next = Publish(checkpoints, "next weights", "next optimizer");
    Check(Throws([&] { Offer(checkpoints, suite, 20, next, 4); }, "SHA-256 differs"),
        "a promotion over a corrupted BEST fails");
    Check(Read(ppokit::eval::BestManifest(checkpoints, "validation")) == manifest,
        "and leaves the manifest as it was");

    Write(best->policy, "evaluated weights");
    Write(best->training, "another optimizer");
    Check(Throws([&] { ppokit::eval::ReadBest(checkpoints, "validation"); }, "training checkpoint"),
        "a corrupted BEST training checkpoint is refused");
    fs::remove(best->training);
    Check(Throws([&] { ppokit::eval::ReadBest(checkpoints, "validation"); }, "is missing"),
        "a missing BEST training checkpoint is refused");
    Write(best->training, "evaluated optimizer");
    fs::remove(best->policy);
    Check(Throws([&] { ppokit::eval::ReadBest(checkpoints, "validation"); }, "is missing"),
        "a missing BEST policy is refused");
}

/** @brief A failed promotion keeps the previous BEST; what it left behind is never read as a BEST. */
void FailedPromotion(fs::path const& root, EvaluationSuite const& suite)
{
    fs::path const checkpoints = root / "failed";
    fs::create_directories(checkpoints);
    BestCandidate candidate = Publish(checkpoints, "first weights", "first optimizer");
    Offer(checkpoints, suite, 10, candidate, 2);
    std::string const manifest = Read(ppokit::eval::BestManifest(checkpoints, "validation"));
    auto const unchanged = [&] {
        return Read(ppokit::eval::BestManifest(checkpoints, "validation")) == manifest
            && BestWeights(checkpoints) == "first weights" && BestTraining(checkpoints) == "first optimizer";
    };

    BestCandidate absent = candidate;
    absent.policy = checkpoints / "absent.ppokit";
    Check(Throws([&] { ppokit::eval::OfferBest(checkpoints, suite, 20, absent, Campaign(suite, 4, candidate.policy)); },
              "cannot open"),
        "offering a missing policy fails");
    Check(unchanged(), "and keeps the previous BEST");

    // A delayed evaluation finishes after another actor replaced the writable alias at the same update.
    auto report = Campaign(suite, 4, candidate.policy);
    Write(candidate.policy, "another actor at the same update");
    Check(Throws([&] { ppokit::eval::OfferBest(checkpoints, suite, 10, candidate, report); }, "policy evaluated"),
        "a successful evaluation cannot promote an actor it never used");
    report = Campaign(suite, 4, candidate.policy);
    report.suite = "another_suite";
    Check(Throws([&] { ppokit::eval::OfferBest(checkpoints, suite, 10, candidate, report); }, "another evaluation suite"),
        "the score must belong to the target suite");
    Check(unchanged(), "stale reports leave the incumbent intact");

    // The training checkpoint was replaced after it was published with the evaluated policy.
    candidate = Publish(checkpoints, "second weights", "second optimizer");
    Write(candidate.training, "an optimizer saved later");
    Check(Throws([&] { Offer(checkpoints, suite, 20, candidate, 4); }, "training checkpoint differs"),
        "a training checkpoint that is not the one published with the policy is refused");
    Check(unchanged(), "and the previous BEST stays whole");
    BestCandidate unpublished = candidate;
    unpublished.trainingSha256.clear();
    Check(Throws([&] { Offer(checkpoints, suite, 20, unpublished, 4); }, "training checkpoint differs"),
        "a promotion without the digest of its training checkpoint is refused");

    // A promotion interrupted before its manifest left a pending copy and a temporary file.
    fs::path const best = checkpoints / "best";
    Write(best / "policy.ppokit.new", "weights never committed");
    Write(best / "training.ppokit.new.partial", "half an optim");
    Check(unchanged(), "copies that no manifest names are not the BEST");
    candidate = Publish(checkpoints, "second weights", "second optimizer");
    Check(Offer(checkpoints, suite, 20, candidate, 4), "the next promotion succeeds after an interrupted one");
    Check(BestWeights(checkpoints) == "second weights" && BestTraining(checkpoints) == "second optimizer"
            && !fs::exists(best / "policy.ppokit.new"),
        "with the evaluated weights and training state, and no pending copy left");
}

/** @brief A promotion interrupted after its manifest is finished by the next reader. */
void InterruptedAfterManifest(fs::path const& root, EvaluationSuite const& suite)
{
    // The committed state of a promotion to "weights B", prepared in another folder.
    fs::path const model = root / "interrupted_model";
    fs::create_directories(model);
    Offer(model, suite, 20, Publish(model, "weights B", "optimizer B"), 4);
    std::string const committed = Read(ppokit::eval::BestManifest(model, "validation"));

    for (bool const policyInstalled : {false, true})
    {
        fs::path const checkpoints = root / (policyInstalled ? "interrupted_between_files" : "interrupted_before_files");
        fs::create_directories(checkpoints);
        Offer(checkpoints, suite, 10, Publish(checkpoints, "weights A", "optimizer A"), 2);
        fs::path const best = checkpoints / "best";
        // The manifest names B; the process stopped before (or between) the renames.
        Write(policyInstalled ? best / "policy.ppokit" : best / "policy.ppokit.new", "weights B");
        Write(best / "training.ppokit.new", "optimizer B");
        Write(ppokit::eval::BestManifest(checkpoints, "validation"), committed);
        auto const read = ppokit::eval::ReadBest(checkpoints, "validation");
        Check(read && read->update == 20 && Read(read->policy) == "weights B" && Read(read->training) == "optimizer B",
            policyInstalled ? "a promotion interrupted between its two files is finished by the reader"
                            : "a promotion interrupted after its manifest is finished by the reader");
        Check(!HasLeftover(checkpoints), "and leaves nothing pending");
    }
}

/**
 * @brief A manifest written before the BEST kept its training checkpoint is still read, then
 *        replaced; a manifest of another schema is refused and its files are left alone.
 */
void FormerManifests(fs::path const& root, EvaluationSuite const& suite)
{
    // Another schema (a manifest without digest): refused, never read as a BEST nor overwritten.
    fs::path checkpoints = root / "former_1";
    fs::create_directories(checkpoints / "best");
    Write(checkpoints / "best" / "validation_10.ppokit", "former weights");
    auto oldReport = Campaign(suite, 2, checkpoints / "best" / "validation_10.ppokit");
    oldReport.policySha256.clear();
    std::ostringstream former;
    former << R"({ "schema": "ppokit.best/0", "suite": "validation", "update": 10,
        "policy": "validation_10.ppokit", "report": )"
           << oldReport.ToJson() << " }";
    Write(ppokit::eval::BestManifest(checkpoints, "validation"), former.str());
    Check(Throws([&] { (void)ppokit::eval::ReadBest(checkpoints, "validation"); }, "ppokit.best/2"),
        "a manifest of another schema is refused, and the error names the schema expected");
    BestCandidate const newer = Publish(checkpoints, "newer weights", "newer optimizer");
    Check(Throws([&] { Offer(checkpoints, suite, 20, newer, 3); }, "ppokit.best/2")
            && Read(checkpoints / "best" / "validation_10.ppokit") == "former weights"
            && Read(ppokit::eval::BestManifest(checkpoints, "validation")) == former.str(),
        "and no campaign replaces what it does not read: the manifest and its file are untouched");

    // ppokit.best/2 before the fixed names: a policy named by its content, no training checkpoint.
    checkpoints = root / "former_2";
    fs::create_directories(checkpoints / "best");
    std::string const digest = Sha256Hex("content weights");
    std::string const generation = "validation_10_" + digest.substr(0, 16) + ".ppokit";
    Write(checkpoints / "best" / generation, "content weights");
    std::ostringstream content;
    content << R"({ "schema": "ppokit.best/2", "suite": "validation", "update": 10, "policy": ")" << generation
            << R"(", "sha256": ")" << digest << R"(", "report": )"
            << Campaign(suite, 2, checkpoints / "best" / generation).ToJson() << " }";
    Write(ppokit::eval::BestManifest(checkpoints, "validation"), content.str());
    auto const best = ppokit::eval::ReadBest(checkpoints, "validation");
    Check(best && best->sha256 == digest && best->training.empty() && Read(best->policy) == "content weights",
        "a manifest that names its policy by content is read, without a training checkpoint");
    Check(!Offer(checkpoints, suite, 20, Publish(checkpoints, "weaker weights", "weaker optimizer"), 1)
            && BestWeights(checkpoints) == "content weights",
        "it stays the BEST against a campaign that does not rank above it");
    Check(Offer(checkpoints, suite, 30, Publish(checkpoints, "newer weights", "newer optimizer"), 3)
            && !fs::exists(checkpoints / "best" / generation)
            && ppokit::eval::ReadBest(checkpoints, "validation")->policy == checkpoints / "best" / "policy.ppokit",
        "and a better campaign replaces it under the fixed names, removing the former file");
}

/** @brief A project keeps one BEST: a second suite cannot take the files of the first. */
void OneBestPerProject(fs::path const& root, EvaluationSuite const& suite)
{
    fs::path const checkpoints = root / "one_best";
    fs::create_directories(checkpoints);
    BestCandidate const candidate = Publish(checkpoints, "weights", "optimizer");
    Offer(checkpoints, suite, 10, candidate, 2);
    EvaluationSuite other = suite;
    other.name = "other";
    Check(Throws([&] { ppokit::eval::OfferBest(checkpoints, other, 10, candidate, Campaign(other, 4, candidate.policy)); },
              "keeps one BEST"),
        "a second suite that ranks a BEST is refused");
    Check(BestWeights(checkpoints) == "weights" && !fs::exists(ppokit::eval::BestManifest(checkpoints, "other")),
        "and the BEST of the first suite is untouched");
}

/** @brief Archiving a run takes the manifest, both BEST files, pending copies and former generations. */
void RunFilesOfTheBest(fs::path const& root, EvaluationSuite const& suite)
{
    fs::path const checkpoints = root / "run_files";
    fs::create_directories(checkpoints);
    BestCandidate const candidate = Publish(checkpoints, "weights", "optimizer");
    Offer(checkpoints, suite, 10, candidate, 2);
    fs::path const best = checkpoints / "best";
    Write(best / "policy.ppokit.new", "pending");
    Write(best / "validation_5_0123456789abcdef.ppokit", "a former generation");
    Write(best / "notes.txt", "not a file of the store");
    fs::create_directories(best / "gate");
    auto files = ppokit::eval::BestRunFiles(checkpoints, {suite}, candidate.policy);
    std::sort(files.begin(), files.end());
    std::vector<fs::path> expected{best / "policy.ppokit", best / "policy.ppokit.new", best / "training.ppokit",
        best / "validation.json", best / "validation_5_0123456789abcdef.ppokit"};
    std::sort(expected.begin(), expected.end());
    Check(files == expected, "the run files of the BEST are its manifest, its two files, pending copies and former generations");
}

/** @brief Offers `candidate` with a campaign of `stops` stops played at stage `index` of a curriculum. */
bool OfferAtStage(fs::path const& checkpoints, EvaluationSuite const& suite, std::uint64_t update,
    BestCandidate const& candidate, std::size_t stops, std::size_t index, std::string const& name)
{
    EvaluationReport report = Campaign(suite, stops, candidate.policy);
    report.curriculum = ppokit::eval::CurriculumStage{index, name};
    return ppokit::eval::OfferBest(checkpoints, suite, update, candidate, report);
}

/**
 * @brief Under a curriculum the BEST follows the stage, and the BEST of each stage it leaves
 *        is kept whole (policy, training checkpoint, manifest) in best/stages/<stage>/.
 */
void BestOfEachStage(fs::path const& root, EvaluationSuite const& suite)
{
    using ppokit::eval::CurriculumStage;
    fs::path const checkpoints = root / "stages";
    fs::create_directories(checkpoints);
    fs::path const stages = checkpoints / "best" / "stages";
    CurriculumStage const easy{0, "1v0"};
    CurriculumStage const hard{1, "2v0"};
    Check(ppokit::eval::StageBestDirectory(checkpoints, easy) == stages / "1v0"
            && ppokit::eval::StageBestDirectory(checkpoints, CurriculumStage{2, "two words/.."}) == stages / "stage-3",
        "a stage folder is named after the stage, or by its position when the name is not a folder name");

    Check(OfferAtStage(checkpoints, suite, 10, Publish(checkpoints, "easy A", "optimizer easy A"), 3, 0, "1v0"),
        "a first BEST is promoted at the first stage");
    Check(OfferAtStage(checkpoints, suite, 20, Publish(checkpoints, "easy B", "optimizer easy B"), 4, 0, "1v0")
            && !fs::exists(stages),
        "within a stage a better campaign replaces the BEST, and nothing is kept aside");

    // The next stage is harder: its first campaign scores less than the BEST of the stage before.
    Check(OfferAtStage(checkpoints, suite, 30, Publish(checkpoints, "hard A", "optimizer hard A"), 1, 1, "2v0"),
        "a campaign of the next stage replaces the BEST of the stage before, whatever its metrics");
    auto const best = ppokit::eval::ReadBest(checkpoints, "validation");
    Check(best && best->update == 30 && Read(best->policy) == "hard A" && Read(best->training) == "optimizer hard A"
            && best->report.curriculum && best->report.curriculum->name == "2v0"
            && best->policy == checkpoints / "best" / "policy.ppokit" && !HasLeftover(checkpoints),
        "the project's BEST is the one of the stage being learned, under its fixed names");
    auto const kept = ppokit::eval::ReadStageBest(checkpoints, "validation", easy);
    Check(kept && kept->update == 20 && Read(kept->policy) == "easy B" && Read(kept->training) == "optimizer easy B"
            && kept->sha256 == Sha256Hex("easy B") && kept->trainingSha256 == Sha256Hex("optimizer easy B")
            && kept->policy == stages / "1v0" / "policy.ppokit" && kept->training == stages / "1v0" / "training.ppokit"
            && kept->report.curriculum && kept->report.curriculum->index == 0,
        "the BEST of the stage left is kept whole in its stage folder: policy, training checkpoint, manifest");
    Check(!ppokit::eval::ReadStageBest(checkpoints, "validation", hard), "the stage being learned has no folder yet");

    Check(!OfferAtStage(checkpoints, suite, 40, Publish(checkpoints, "easy C", "optimizer easy C"), 4, 0, "1v0")
            && BestWeights(checkpoints) == "hard A"
            && Read(ppokit::eval::ReadStageBest(checkpoints, "validation", easy)->policy) == "easy B",
        "a campaign of an earlier stage replaces neither the BEST nor the BEST kept for its stage");

    // A stage BEST whose file no longer holds the manifest's bytes is reported, not read.
    Write(stages / "1v0" / "policy.ppokit", "other weights");
    Check(Throws([&] { ppokit::eval::ReadStageBest(checkpoints, "validation", easy); }, "SHA-256 differs"),
        "a damaged stage BEST is reported");

    // Leaving a stage whose BEST cannot be copied does not move the BEST.
    fs::remove(checkpoints / "best" / "training.ppokit");
    Check(Throws([&] {
              OfferAtStage(checkpoints, suite, 50, Publish(checkpoints, "harder", "optimizer harder"), 1, 2, "1v1");
          }, "is missing")
            && Read(checkpoints / "best" / "policy.ppokit") == "hard A"
            && !fs::exists(stages / "2v0"),
        "a BEST that cannot be kept for its stage is not replaced");

    // The stage folders belong to the run: a fresh start archives them with the BEST.
    auto const files = ppokit::eval::BestRunFiles(checkpoints, {suite}, checkpoints / "policy.ppokit");
    Check(std::find(files.begin(), files.end(), stages) != files.end(),
        "the run files of the BEST include the folder of the stage BESTs");
}

/** @brief Concurrent rank decisions cannot let a slower, worse candidate replace the winner. */
void ConcurrentPromotion(fs::path const& root, EvaluationSuite const& suite)
{
    fs::path const checkpoints = root / "concurrent";
    fs::create_directories(checkpoints / "better");
    fs::create_directories(checkpoints / "worse");
    BestCandidate const betterCandidate = Publish(checkpoints / "better", "better weights", "better optimizer");
    BestCandidate const worseCandidate =
        Publish(checkpoints / "worse", "worse weights\n" + std::string(8 * 1024 * 1024, 'w'), "worse optimizer");
    EvaluationReport const better = Campaign(suite, 4, betterCandidate.policy);
    EvaluationReport const worse = Campaign(suite, 2, worseCandidate.policy);
    std::atomic<bool> start{false};
    std::atomic<int> errors{0};
    auto offer = [&](BestCandidate const& candidate, EvaluationReport const& report) {
        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
        try
        {
            (void)ppokit::eval::OfferBest(checkpoints, suite, 10, candidate, report);
        }
        catch (std::exception const&)
        {
            errors.fetch_add(1, std::memory_order_relaxed);
        }
    };
    std::thread worseThread(offer, std::cref(worseCandidate), std::cref(worse));
    std::thread betterThread(offer, std::cref(betterCandidate), std::cref(better));
    start.store(true, std::memory_order_release);
    worseThread.join();
    betterThread.join();
    Check(errors.load(std::memory_order_relaxed) == 0, "concurrent BEST offers complete without errors");
    Check(BestWeights(checkpoints) == "better weights" && BestTraining(checkpoints) == "better optimizer",
        "concurrent promotion keeps the highest-ranked campaign, policy and training state together");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path()
        / ("ppokit_best_store_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try
    {
        fs::create_directories(root);
        Sha256Vectors(root);
        EvaluationSuite const suite = Suite();
        PromotionReplacesTheBest(root, suite);
        DamagedBest(root, suite);
        FailedPromotion(root, suite);
        InterruptedAfterManifest(root, suite);
        FormerManifests(root, suite);
        OneBestPerProject(root, suite);
        RunFilesOfTheBest(root, suite);
        BestOfEachStage(root, suite);
        ConcurrentPromotion(root, suite);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " BEST store check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit BEST store tests passed\n";
    return EXIT_SUCCESS;
}
