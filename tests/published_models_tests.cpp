// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file tests/published_models_tests.cpp
 * @brief Exercise repository checkpoints through the actual runtime network ABI.
 * @details Every project versions two models: its BEST (checkpoints/best: the policy that
 * was evaluated and, when it has one, the training checkpoint of the same update) and its
 * LATEST (what training resumes). Both must load for inference and for training, and a
 * BEST's training checkpoint must hold the actor of its policy.
 * No checkpoint in the source tree is written; no production training is started.
 */
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;

void Require(bool condition, std::string const& message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

/** @brief A valid observation from the real environment, for the loaded models. */
struct Sample final
{
    std::vector<float> observations;
    std::vector<std::uint8_t> available;
    std::vector<float> actions;
};

Sample Observe(schema::Project const& project, schema::TaskSchema const& task,
    std::vector<fs::path> const& registry)
{
    auto const path = schema::FindLibrary(project, project.environmentLibrary, registry);
    Require(!path.empty(), project.name + ": environment module missing");
    auto const library = environment::EnvironmentLibrary::Open(path.string(), {}, project.environmentRunProfile);
    library->VerifyTaskContract(schema::SemanticHash(task));
    auto const& info = library->Info();
    Require(info.agentCapacity == task.maximumAgents && info.observationSize == task.observation.size
        && info.actionSize == task.actionSize, project.name + ": environment dimensions differ");
    environment::Environment env(library, project.root, 771U);
    env.SetLearning(false);
    Sample sample{std::vector<float>(info.agentCapacity * info.observationSize),
        std::vector<std::uint8_t>(info.agentCapacity), std::vector<float>(info.agentCapacity * info.actionSize)};
    // The ABI writes agentCapacity rows for the world as well as for observations.
    std::vector<float> world(static_cast<std::size_t>(info.agentCapacity) * info.worldSize);
    env.Reset(sample.observations.data(), sample.available.data(), world.empty() ? nullptr : world.data());
    Require(std::any_of(sample.available.begin(), sample.available.end(), [](auto value) { return value != 0; }),
        project.name + ": no present agent after reset");
    return sample;
}

using Library = std::shared_ptr<network::NetworkLibrary const>;

/** @brief Open either a policy-only or complete training artifact for deterministic inference. */
std::vector<float> Infer(Library const& library, schema::Project const& project, fs::path const& file,
    Sample const& sample)
{
    std::vector<float> result(sample.actions.size());
    if (library->Info().agentCapacity == 1)
    {
        network::Policy policy(library, project.root, file);
        policy.Act(sample.observations.data(), result.data(), true);
    }
    else
    {
        network::TeamPolicy policy(library, project.root, file);
        policy.Act(sample.observations.data(), sample.available.data(), result.data());
    }
    Require(std::all_of(result.begin(), result.end(), [](float value) { return std::isfinite(value); }),
        file.string() + ": non-finite inference action");
    return result;
}

/**
 * @brief Serialized training payload, excluding its timestamped JSON header.
 * @details Carriage returns are dropped: a checkpoint committed from Windows has CRLF line
 *          ends, and the same numbers saved here have LF ones.
 */
std::string Payload(fs::path const& file)
{
    std::ifstream input(file, std::ios::binary);
    Require(static_cast<bool>(input), file.string() + ": cannot open saved payload");
    std::string header;
    std::getline(input, header);
    std::string payload{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    payload.erase(std::remove(payload.begin(), payload.end(), '\r'), payload.end());
    return payload;
}

/** @brief Save a fresh or resumed learner at its update boundary using the production ABI. */
template<typename Learner>
void SaveRoundTrip(Library const& library, schema::Project const& project, fs::path const& source,
    fs::path const& training, fs::path const& policy, std::uint64_t expectedUpdates)
{
    Learner learner(library, project.root, 991U);
    if (!source.empty())
    {
        learner.Load(source);
    }
    Require(learner.Updates() == expectedUpdates, project.name + ": wrong resumed update count");
    learner.Save(training, policy);
}

void Save(Library const& library, schema::Project const& project, fs::path const& source,
    fs::path const& training, fs::path const& policy, std::uint64_t expectedUpdates)
{
    if (library->Info().agentCapacity == 1)
        SaveRoundTrip<network::Learner>(library, project, source, training, policy, expectedUpdates);
    else
        SaveRoundTrip<network::TeamLearner>(library, project, source, training, policy, expectedUpdates);
}

/**
 * @brief A committed training checkpoint must survive a resume/save/reload without losing state.
 * @param original The committed checkpoint to resume; empty to start from a fresh learner.
 */
void CheckResume(Library const& library, schema::Project const& project, Sample const& sample,
    fs::path const& work, fs::path const& original)
{
    bool const committed = !original.empty();
    if (committed)
        Require(fs::is_regular_file(original), original.string() + ": committed training checkpoint missing");
    auto const originalHeader = committed ? artifacts::ReadArtifactHeader(original) : artifacts::ArtifactHeader{};
    auto const originalDigest = committed ? artifacts::Sha256OfFile(original) : std::string{};
    if (committed)
        Require(originalHeader.kind == artifacts::ArtifactKind::Training,
            original.string() + ": not a training checkpoint");

    auto const first = work / "first.ppokit";
    auto const firstPolicy = work / "first_policy.ppokit";
    auto const second = work / "second.ppokit";
    auto const secondPolicy = work / "second_policy.ppokit";
    Save(library, project, original, first, firstPolicy, originalHeader.updates);
    Save(library, project, first, second, secondPolicy, originalHeader.updates);
    Require(Payload(first) == Payload(second), project.name + ": checkpoint payload changed on reload");
    auto const savedHeader = artifacts::ReadArtifactHeader(second);
    Require(savedHeader.updates == originalHeader.updates, project.name + ": update lost during save");
    if (committed)
    {
        // Networks and optimizers come back whole: saving what was loaded gives the committed payload.
        Require(Payload(first) == Payload(original), original.string() + ": training state lost on resume");
        Require(savedHeader.seed == originalHeader.seed, project.name + ": training seed changed during resume");
        Require(artifacts::Sha256OfFile(original) == originalDigest, "source training checkpoint changed");
        Require(Infer(library, project, original, sample) == Infer(library, project, secondPolicy, sample),
            project.name + ": resumed actor differs from original training actor");
    }
    Require(Infer(library, project, first, sample) == Infer(library, project, secondPolicy, sample),
        project.name + ": extracted policy and full training artifact produce different actions");
    Require(Infer(library, project, firstPolicy, sample) == Infer(library, project, secondPolicy, sample),
        project.name + ": reloading changes the deterministic actions");
}

/**
 * @brief The BEST of the project: its files are the ones its manifest names, its policy
 *        decides, and its training checkpoint, when it has one, is the training state of that
 *        policy (same update, same actor) and resumes whole.
 */
void CheckBest(Library const& library, schema::Project const& project, Sample const& sample, fs::path const& work)
{
    fs::path const folder = project.Checkpoints() / "best";
    Require(fs::is_directory(folder), project.name + ": no versioned BEST in " + folder.string());
    std::size_t found = 0;
    for (auto const& entry : fs::directory_iterator(folder))
    {
        if (!entry.is_regular_file() || entry.path().extension() != ".json") continue;
        // ReadBest checks both files against the SHA-256 of the manifest.
        auto const best = eval::ReadBest(project.Checkpoints(), entry.path().stem().string());
        Require(best.has_value(), entry.path().string() + ": not a BEST manifest");
        auto const actions = Infer(library, project, best->policy, sample);
        Require(actions == Infer(library, project, best->policy, sample),
            project.name + " BEST: deterministic inference differs after reopening");
        std::cout << project.name << " BEST (update " << best->update << ") inference: PASS\n";
        if (!best->training.empty())
        {
            auto const header = artifacts::ReadArtifactHeader(best->training);
            Require(header.kind == artifacts::ArtifactKind::Training && header.updates == best->update,
                project.name + " BEST: its training checkpoint is not the training state of its update");
            Require(Infer(library, project, best->training, sample) == actions,
                project.name + " BEST: its training checkpoint holds another actor than its policy");
            CheckResume(library, project, sample, work, best->training);
            std::cout << project.name << " BEST training checkpoint resume/save/reload: PASS\n";
        }
        ++found;
    }
    Require(found == 1, project.name + ": a project versions one BEST, found " + std::to_string(found));
}

void CheckModels(fs::path const& folder, fs::path const& work, bool historical)
{
    auto const project = schema::LoadProject(folder);
    auto const task = schema::LoadTaskSchema(project.Task());
    auto const registry = schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY);
    component::SetKnownModules(registry);
    auto const path = schema::FindLibrary(project, project.networkLibrary, registry);
    Require(!path.empty(), project.name + ": network module missing");
    auto const library = network::NetworkLibrary::Open(path.string(), {}, &task);
    library->VerifyTaskContract(schema::SemanticHash(task));
    Require(library->Info().agentCapacity == task.maximumAgents
        && library->Info().observationSize == task.observation.size && library->Info().actionSize == task.actionSize,
        project.name + ": loaded network dimensions differ");

    auto const sample = Observe(project, task, registry);
    CheckBest(library, project, sample, work);
    if (historical)
    {
        // The committed LATEST: its policy decides, and its training checkpoint holds that actor.
        Require(fs::is_regular_file(project.Policy()), project.Policy().string() + ": LATEST policy missing");
        Require(Infer(library, project, project.Policy(), sample)
                == Infer(library, project, project.LatestCheckpoint(), sample),
            project.name + " LATEST: its training checkpoint holds another actor than its policy");
    }
    CheckResume(library, project, sample, work, historical ? project.LatestCheckpoint() : fs::path{});
    std::cout << project.name << (historical ? " committed LATEST" : " fresh training state")
        << " resume/save/reload: PASS\n";
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 4 || (std::string(argv[3]) != "resume" && std::string(argv[3]) != "scratch"))
        return EXIT_FAILURE;
    fs::path const work = argv[2];
    try
    {
        fs::create_directories(work);
        CheckModels(argv[1], work, std::string(argv[3]) == "resume");
        for (char const* name : {"first.ppokit", "first_policy.ppokit", "second.ppokit", "second_policy.ppokit"})
            fs::remove(work / name);
        return EXIT_SUCCESS;
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
