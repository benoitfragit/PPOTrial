/**
 * @file Examples/Cloudbreak/tests/selfplay_tests.cpp
 * @brief Self-play: which policy file a project offers as the opponent and how it is frozen;
 *        then, with a policy ppokit-run really trained at a self-play stage, what the stage
 *        saves and reports, the decisions of the frozen opponent, its change, and the refusal
 *        of a file that is not a policy of the project's contract.
 */
#include "check.hpp"
#include "../Environment/paired_duels.hpp"
#include "frozen_policy_pilot.hpp"
#include "test_state.hpp"

#include "cloudbreak_layout.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

namespace {

namespace fs = std::filesystem;
using namespace ppo::examples::cloudbreak;
using Json = nlohmann::ordered_json;
using Layout = task::TaskLayout;
using ppo::examples::cloudbreak::tests::RepositoryProject;
using ppo::examples::cloudbreak::tests::SwapCamps;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::RejectsNaming;

constexpr char SelfplayStage[] = "sp-3v3";
constexpr char GenerationAggregate[] = "selfplay_generation.mean";

/** @brief A scratch copy of the project without checkpoints, removed with the object. */
class ProjectCopy final
{
public:
    explicit ProjectCopy(std::string const& name) : path_(fs::temp_directory_path() / name)
    {
        fs::remove_all(path_);
        fs::copy(RepositoryProject(), path_, fs::copy_options::recursive);
        fs::remove_all(path_ / "checkpoints");
        ppo::examples::cloudbreak::tests::PointPilotAtRepository(path_);
    }
    ~ProjectCopy()
    {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }
    ProjectCopy(ProjectCopy const&) = delete;
    ProjectCopy& operator=(ProjectCopy const&) = delete;

    fs::path const& Path() const noexcept { return path_; }
    fs::path Checkpoints() const { return path_ / "checkpoints"; }
    fs::path Latest() const { return Checkpoints() / "latest" / "policy.ppokit"; }
    fs::path Best() const { return Checkpoints() / "best" / "policy.ppokit"; }

    /** @brief Rewrites the JSON file `file` of the copy after `change` edited its document. */
    template <typename Change>
    void Edit(char const* file, Change const& change) const
    {
        Json document;
        {
            std::ifstream input(path_ / file);
            document = Json::parse(input);
        }
        change(document);
        std::ofstream(path_ / file) << document.dump(2) << '\n';
    }

private:
    fs::path path_;
};

std::string ReadBytes(fs::path const& file)
{
    std::ifstream input(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

void WriteBytes(fs::path const& file, std::string const& bytes)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary | std::ios::trunc) << bytes;
}

/** @brief Writes a BEST: its policy, and the manifest recording `digest` and the generation it reached. */
void WriteBest(ProjectCopy const& project, std::string const& policy, std::string const& digest, double generation)
{
    WriteBytes(project.Best(), policy);
    Json const manifest{{"schema", "ppokit.best/2"}, {"policy", "policy.ppokit"}, {"sha256", digest},
        {"report", {{"aggregates", {{GenerationAggregate, generation}}}}}};
    std::ofstream(project.Best().parent_path() / "validation.json") << manifest.dump(2) << '\n';
}

/** @brief Names of the frozen copies the project keeps. */
std::vector<std::string> FrozenCopies(ProjectCopy const& project)
{
    std::vector<std::string> names;
    if (fs::is_directory(project.Checkpoints() / "opponent"))
    {
        for (fs::directory_entry const& entry : fs::directory_iterator(project.Checkpoints() / "opponent"))
        {
            names.push_back(entry.path().filename().string());
        }
    }
    return names;
}

/** @brief Which file a project offers as the opponent, and its frozen copy. */
void OpponentFiles()
{
    ProjectCopy const project("cloudbreak-selfplay-files");
    Check(!FindOpponent(project.Path()), "a project without a policy file offers no opponent");

    WriteBytes(project.Latest(), "first policy");
    std::string const firstDigest = ppokit::artifacts::Sha256OfFile(project.Latest());
    OpponentSource const latest = *FindOpponent(project.Path());
    Check(!latest.best && latest.generation == 0 && latest.file == project.Latest(),
        "without a BEST the project offers its LATEST, of generation 0");
    FrozenOpponent const frozen = FreezeOpponent(project.Path(), latest);
    Check(frozen.digest == firstDigest && frozen.file.filename() == firstDigest + ".ppokit" && !frozen.best,
        "the frozen copy is named by its SHA-256");
    WriteBytes(project.Latest(), "second policy");
    Check(ReadBytes(frozen.file) == "first policy", "training rewrites the LATEST, not the frozen copy");

    std::string const secondDigest = ppokit::artifacts::Sha256OfFile(project.Latest());
    fs::path const initial = project.Checkpoints() / "initial_opponent" / "policy.ppokit";
    WriteBytes(initial, "first policy");
    OpponentSource const transferred = *FindOpponent(project.Path());
    Check(!transferred.best && transferred.file == initial && transferred.generation == 0,
        "an initial opponent stays fixed across publications until a BEST replaces it");
    WriteBest(project, "best policy", "", 2.0);
    std::string const bestDigest = ppokit::artifacts::Sha256OfFile(project.Best());
    WriteBest(project, "best policy", bestDigest, 2.0);
    OpponentSource const best = *FindOpponent(project.Path());
    Check(best.best && best.generation == 2 && best.recordedDigest == bestDigest && best.file == project.Best(),
        "a BEST is the opponent, with the generation its promotion recorded");
    Check(FreezeOpponent(project.Path(), best).digest == bestDigest && bestDigest != secondDigest,
        "the BEST freezes under the SHA-256 of its manifest");

    WriteBest(project, "another policy", bestDigest, 2.0);
    RejectsNaming([&] { FreezeOpponent(project.Path(), *FindOpponent(project.Path())); },
        "does not have the SHA-256 of its manifest", "a BEST that no longer matches its manifest is refused");
    std::vector<std::string> const copies = FrozenCopies(project);
    Check(std::none_of(copies.begin(), copies.end(), [](std::string const& name) { return name.find("partial") != std::string::npos; }),
        "a refused BEST leaves no half-written copy");
    fs::remove(project.Best().parent_path() / "validation.json");
    RejectsNaming([&] { FindOpponent(project.Path()); }, "has no manifest", "a BEST without a manifest is refused");
}

/** @brief The action rows of a policy become the commands of its team: goals from each aircraft's flight, triggers, modes. */
void Commands()
{
    auto const settings = std::make_shared<GameSettings const>(LoadGameSettings(CLOUDBREAK_PROJECT));
    MissionControlSettings const mission = LoadMissionControlSettings(CLOUDBREAK_PROJECT);
    Game game(settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(ParseStage("commands", R"({"blue":3,"mission":"patrol","arena_km":70,"max_seconds":60})"));
    std::mt19937 random(5);
    game.Reset(random);
    GameState state = game.State();
    LoseUnit(state.TeamOf(Side::Blue), 2, LossCause::Shot);
    std::vector<float> actions(3 * Layout::Action::Size, 0.0F);
    float* const second = actions.data() + Layout::Action::Size;
    second[Layout::Action::Goal::Offset] = 0.5F;
    second[Layout::Action::Goal::Offset + 2] = 1.0F;
    second[Layout::Action::Missile::Offset] = 1.0F;
    TeamCommands commands{};
    commands[2].launch = true;
    ReadCommands(actions.data(), state, Side::Blue, *settings, mission, commands);
    Unit const& unit = state.TeamOf(Side::Blue).units[1];
    double const turn = ppo::shared::math3d::WrapAngle(commands[1].goal.heading - unit.flight.attitude.heading);
    Check(Near(turn, 0.5 * mission.headingOffset, 1e-9) && Near(commands[1].goal.airspeed, mission.airspeed.maximum, 1e-9)
            && commands[1].launch,
        "a row gives its aircraft's goal, relative to its heading, and its launch");
    Check(!commands[0].launch && commands[0].goal.climbAngle == 0.0, "each row commands its own slot");
    Check(commands[2].launch, "the slot of a lost aircraft is left as it was");
}

/** @brief Runs ppokit-run with `arguments` (its output discarded); returns its exit code. */
int RunPpokit(std::string const& arguments)
{
#if defined(_WIN32)
    std::string const command = "\"\"" CLOUDBREAK_PPOKIT_RUN "\" " + arguments + " > NUL 2>&1\"";
    return std::system(command.c_str());
#else
    std::string const command = "\"" CLOUDBREAK_PPOKIT_RUN "\" " + arguments + " > /dev/null 2>&1";
    int const status = std::system(command.c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

/** @brief The state the environments saved with update `update`: the first one, then the others. */
std::vector<Json> SavedEnvironments(ProjectCopy const& project, int update)
{
    std::ifstream input(project.Checkpoints() / "environment_state" / (std::to_string(update) + ".json"));
    Json const state = Json::parse(Json::parse(input).at("state").get<std::string>());
    std::vector<Json> environments{Json::parse(state.at("environment").get<std::string>())};
    for (Json const& other : state.at("other_environments"))
    {
        environments.push_back(Json::parse(other.get<std::string>()));
    }
    return environments;
}

/** @brief The aggregates of the last evaluation of the suite `validation`. */
Json EvaluationAggregates(ProjectCopy const& project)
{
    std::ifstream input(project.Checkpoints() / "evaluation_validation.json");
    return Json::parse(input).at("aggregates");
}

/** @brief The same policy file, said to be of another task contract. */
std::string OfAnotherContract(std::string policy)
{
    std::string const key = "\"task_hash\":\"";
    std::size_t const hash = policy.find(key);
    Check(hash != std::string::npos, "a policy file names the hash of its task");
    std::size_t const end = policy.find('"', hash + key.size());
    std::fill(policy.begin() + static_cast<std::ptrdiff_t>(hash + key.size()), policy.begin() + static_cast<std::ptrdiff_t>(end), '0');
    return policy;
}

/** @brief Whether two camps' decisions ask the same goals of their aircraft, each measured from its own heading. */
bool SameGoals(GameState const& firstState, Side firstSide, TeamCommands const& first, GameState const& secondState,
    Side secondSide, TeamCommands const& second, std::size_t count, double tolerance)
{
    for (std::size_t slot = 0; slot < count; ++slot)
    {
        double const firstHeading = firstState.TeamOf(firstSide).units[slot].flight.attitude.heading;
        double const secondHeading = secondState.TeamOf(secondSide).units[slot].flight.attitude.heading;
        double const firstTurn = ppo::shared::math3d::WrapAngle(first[slot].goal.heading - firstHeading);
        double const secondTurn = ppo::shared::math3d::WrapAngle(second[slot].goal.heading - secondHeading);
        if (!Near(firstTurn, secondTurn, tolerance) || !Near(first[slot].goal.climbAngle, second[slot].goal.climbAngle, tolerance)
            || !Near(first[slot].goal.airspeed, second[slot].goal.airspeed, 100.0 * tolerance))
        {
            return false;
        }
    }
    return true;
}

/** @brief Split pairs and scripts cannot manufacture a promotion, even with a side bias. */
void PairedEvaluation()
{
    Check(PairedSignProbability(0, 0) == 1.0, "no decisive pairs give no evidence");
    Check(Near(PairedSignProbability(5, 0), 1.0 / 32.0), "five positive pairs beat the one-sided 5% gate");
    Check(Near(PairedSignProbability(7, 2), 46.0 / 512.0), "seven of nine are insufficient");
    Check(Near(PairedSignProbability(8, 1), 10.0 / 512.0), "eight of nine are sufficient");
    Check(Near(PairedSignProbability(1, 2), 0.875), "the lower tail uses the inclusive threshold");
    PairedDuels campaign;
    campaign.Start(0, 1, 123);
    campaign.Finish(1.0);
    Check(campaign.Duel() && campaign.Probability() == 1.0, "a one-game replay cannot qualify");
    for (std::uint32_t index = 0; index < 26; ++index)
    {
        campaign.Start(index, 26, 100 + index);
        bool const returning = index % 3 == 1;
        Check(campaign.Duel() == (index % 3 != 2) && campaign.ReturnLeg() == returning,
            "a pair followed by a script, with a complete final pair");
        Check(campaign.Draw() == (returning ? 99 : 100) + index, "both legs share the first draw");
        Check(campaign.Last() == (index == 25), "one campaign statistic at the end");
        campaign.Finish(returning ? 0.0 : 1.0);
    }
    Check(campaign.Probability() == 1.0, "winning as Blue only is a split pair");
    for (std::uint32_t index = 0; index < 16; ++index)
    {
        campaign.Start(index, 16, index);
        campaign.Finish(campaign.Duel() ? 1.0 : 0.0);
    }
    Check(!campaign.Duel() && Near(campaign.Probability(), 1.0 / 32.0),
        "a trailing singleton and scripted losses are excluded");
    campaign.Start(0, 2, 42);
    campaign.Finish(0.5);
    campaign.Start(1, 2, 43);
    campaign.Finish(0.5);
    Check(campaign.Probability() == 1.0, "a new campaign forgets earlier successes");
    campaign.Start(4, 5, 44);
    Check(!campaign.ReturnLeg() && campaign.Probability() == 1.0, "a broken campaign cannot qualify");
}

/** @brief A policy trained at a self-play stage flies the Reds: saved state, report, decisions, change, refusal. */
void TrainedOpponent()
{
    ProjectCopy const project("cloudbreak-selfplay-run");
    project.Edit("project.json", [](Json& document) {
        document["libraries"] = {{"environment", CLOUDBREAK_ENVIRONMENT_LIBRARY}, {"network", CLOUDBREAK_NETWORK_LIBRARY}};
    });
    project.Edit("training.json", [](Json& training) {
        training["ppo"]["rollout_steps"] = 256;
        training["ppo"]["minibatch"] = 128;
        training["ppo"]["epochs"] = 1;
        training["ppo"]["environments"] = 2;
    });
    // One paired duel and one scripted game.
    project.Edit("eval/validation.json", [](Json& suite) {
        suite["seeds"]["count"] = 3;
        suite.erase("during_training");
    });
    // Both updates below train the self-play stage and their environments must stay at it: its
    // rehearsals, placed by block_updates, would hand them another stage after an update.
    project.Edit("curriculum.json", [](Json& curriculum) {
        for (Json& stage : curriculum.at("stages"))
            if (stage.at("name") == SelfplayStage) stage.erase("rehearsal_weights");
    });
    std::string const at = " --project \"" + project.Path().string() + "\"";

    // A fresh run has no policy file when the stage is applied: its Reds are the scripted ones.
    Check(RunPpokit("train --fresh --curriculum-stage " + std::string(SelfplayStage)
            + " --one-curriculum-stage --updates 1 --save-every 1 --threads 2" + at) == 0,
        "a fresh run trains at the self-play stage");
    std::vector<Json> saved = SavedEnvironments(project, 1);
    Check(saved[0].at("opponent").is_null() && saved[0].at("stage").get<std::string>() == SelfplayStage,
        "without a policy file the stage has no frozen opponent");
    std::string const first = ReadBytes(project.Latest());
    std::string const firstDigest = ppokit::artifacts::Sha256OfFile(project.Latest());

    // The resumed run finds the LATEST: every environment freezes it, the same one.
    Check(RunPpokit("train --resume --updates 1 --threads 2" + at) == 0, "the run resumes");
    saved = SavedEnvironments(project, 2);
    Check(saved.size() == 2, "both environments saved their state");
    for (Json const& environment : saved)
    {
        Json const& opponent = environment.at("opponent");
        Check(opponent.is_object() && opponent.at("sha256").get<std::string>() == firstDigest
                && !opponent.at("best").get<bool>() && opponent.at("generation").get<int>() == 0,
            "an environment publishes the fingerprint of the frozen LATEST it trains against");
        Check(environment.at("stage_start_generations").at(SelfplayStage).get<int>() == 0,
            "an environment remembers the generation the stage started at");
    }
    std::string const second = ReadBytes(project.Latest());
    std::string const secondDigest = ppokit::artifacts::Sha256OfFile(project.Latest());
    Check(secondDigest != firstDigest, "the update rewrote the LATEST");

    // The decisions of the frozen opponent.
    auto const settings = std::make_shared<GameSettings const>(LoadGameSettings(project.Path()));
    Observer const observer(settings);
    MissionControlSettings const mission = LoadMissionControlSettings(project.Path());
    Game game(settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(ParseStage(SelfplayStage,
        R"({"blue":3,"red":3,"mission":"combat","opponent":"frozen","red_types":{"fighter":1},"objective":true,"hostile_zones":2,"arena_km":70,"max_seconds":300})"));
    std::mt19937 random(31);
    game.Reset(random, true);
    GameState const state = game.State();
    FrozenPolicyPilot pilot(project.Path(), CLOUDBREAK_PROGRAM_REGISTRY);
    TeamCommands unloaded{};
    RejectsNaming([&] { pilot.Decide(state, Side::Red, observer, mission, unloaded); }, "no frozen opponent is loaded",
        "a pilot without an opponent refuses to decide");
    Check(pilot.Adopt() && pilot.Loaded() && pilot.Opponent().digest == secondDigest && !pilot.Opponent().best,
        "the pilot takes the project's LATEST");
    Check(FrozenCopies(project) == std::vector<std::string>{secondDigest + ".ppokit"}, "only the current frozen copy stays on disk");
    pilot.StartEpisode();
    TeamCommands red{};
    pilot.Decide(state, Side::Red, observer, mission, red);
    bool finite = true;
    for (std::size_t slot = 0; slot < 3; ++slot)
    {
        finite = finite && std::isfinite(red[slot].goal.heading) && std::isfinite(red[slot].goal.climbAngle)
            && std::isfinite(red[slot].goal.airspeed);
    }
    Check(finite, "the frozen opponent answers finite goals");
    TeamCommands again{};
    pilot.StartEpisode();
    pilot.Decide(state, Side::Red, observer, mission, again);
    Check(SameGoals(state, Side::Red, red, state, Side::Red, again, 3, 0.0) && red[0].fire == again[0].fire,
        "the frozen opponent decides deterministically");
    // The policy flies either camp: a Red decides what a Blue decides in the game with the camps exchanged.
    TeamCommands blue{};
    pilot.StartEpisode();
    GameState const swapped = SwapCamps(*settings, state);
    pilot.Decide(swapped, Side::Blue, observer, mission, blue);
    Check(SameGoals(state, Side::Red, red, swapped, Side::Blue, blue, 3, 1e-3), "the Reds of a game decide like the Blues of the game with the camps exchanged");
    // A lost aircraft is not commanded: its slot keeps what it had.
    GameState lost = state;
    LoseUnit(lost.TeamOf(Side::Red), 1, LossCause::Shot);
    TeamCommands partial{};
    partial[1].goal.airspeed = 0.125;
    pilot.Decide(lost, Side::Red, observer, mission, partial);
    Check(partial[1].goal.airspeed == 0.125 && !partial[1].fire, "the slot of a lost Red is left as it was");
    Check(partial[0].goal.airspeed > 0.0 && partial[2].goal.airspeed > 0.0, "the living Reds are still commanded");

    // With no BEST the frozen opponent is this same LATEST. The two legs must cancel.
    Check(RunPpokit("eval --suite validation --model LATEST --curriculum-stage " + std::string(SelfplayStage)
            + at) == 3, "the promotion suite rejects an identical opponent");
    Json const identity = EvaluationAggregates(project);
    Check(identity.at("duel.mean") == 0.5 && identity.at("duel_p.mean") == 1.0,
        "an identical policy cannot improve on itself");
    Check(Near(identity.at("candidate_red.rate").get<double>(), 1.0 / 3.0),
        "only the second game evaluates the Red camp");

    // A promoted BEST becomes the opponent, with its generation.
    WriteBest(project, first, firstDigest, 2.0);
    Check(pilot.Adopt() && pilot.Opponent().best && pilot.Opponent().digest == firstDigest && pilot.Opponent().generation == 2,
        "the BEST replaces the LATEST as the opponent");
    Check(FrozenCopies(project) == std::vector<std::string>{firstDigest + ".ppokit"}, "the copy of the previous opponent is removed");
    TeamCommands changed{};
    pilot.StartEpisode();
    pilot.Decide(state, Side::Red, observer, mission, changed);
    Check(!SameGoals(state, Side::Red, red, state, Side::Red, changed, 3, 0.0), "another opponent decides otherwise");

    // ppokit-run evaluates the LATEST against that BEST and against the scripted Reds.
    fs::remove(project.Checkpoints() / "evaluation_validation.json");
    (void)RunPpokit("eval --suite validation --model LATEST --curriculum-stage " + std::string(SelfplayStage) + at);
    Json const aggregates = EvaluationAggregates(project);
    double const duel = aggregates.at("duel.mean").get<double>();
    double const scripted = aggregates.at("scripted_success.mean").get<double>();
    Check(duel >= 0.0 && duel <= 1.0 && std::round(4.0 * duel) == 4.0 * duel, "a pair scores in quarter points");
    Check(scripted == 0.0 || scripted == 1.0, "the match against the scripted Reds counts for their gate");
    Check(aggregates.at(GenerationAggregate).get<double>() == 3.0, "the evaluation reports the opponent's generation, plus 1");
    Check(aggregates.at("selfplay_stage_generation.mean").get<double>() == 2.0,
        "the evaluation reports the generations gained since the stage started");

    // A BEST that does not match its manifest, then a file of another contract: refused, the opponent stays.
    WriteBest(project, second, firstDigest, 3.0);
    RejectsNaming([&] { pilot.Adopt(); }, "does not have the SHA-256 of its manifest", "a BEST changed after its promotion is refused");
    fs::remove_all(project.Best().parent_path());
    WriteBytes(project.Latest(), OfAnotherContract(second));
    bool refused = false;
    try
    {
        pilot.Adopt();
    }
    catch (std::exception const&)
    {
        refused = true;
    }
    Check(refused, "a policy of another task contract is refused");
    WriteBytes(project.Latest(), "not a policy");
    RejectsNaming([&] { pilot.Adopt(); }, "not a PPOKit artifact", "a file that is not a policy is refused");
    Check(pilot.Loaded() && pilot.Opponent().digest == firstDigest, "after a refusal the pilot keeps its opponent");
    Check(FrozenCopies(project) == std::vector<std::string>{firstDigest + ".ppokit"}, "a refused file leaves no frozen copy");
    pilot.Decide(state, Side::Red, observer, mission, again);
    Check(SameGoals(state, Side::Red, changed, state, Side::Red, again, 3, 0.0), "and that opponent still decides the same");
    pilot.Unload();
    Check(!pilot.Loaded() && pilot.Opponent().digest.empty(), "an unloaded pilot has no opponent");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakSelfplayTests", [] {
        PairedEvaluation();
        OpponentFiles();
        Commands();
        TrainedOpponent();
    });
}
