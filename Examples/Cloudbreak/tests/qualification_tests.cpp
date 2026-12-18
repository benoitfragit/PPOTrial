/**
 * @file Examples/Cloudbreak/tests/qualification_tests.cpp
 * @brief What must hold before a training is worth launching: every gate of the two
 *        curriculums is reachable by a reference controller (qualification.json), the
 *        learner's discount is the one the rewards were built for, and a checkpoint keeps
 *        the pilot it was trained with.
 */
#include "config_reader.hpp"
#include "goal_pilot.hpp"
#include "mission_control.hpp"
#include "pilot_course.hpp"
#include "rewards.hpp"

#include "check.hpp"
#include "ppokit/runtime/curriculum.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <string>

namespace {

using namespace ppo::examples::cloudbreak;
using ppo::shared::testing::Check;
using ppo::shared::testing::Rejects;
using ppo::shared::testing::RejectsNaming;

std::filesystem::path const Copilot = CLOUDBREAK_PROJECT;
std::filesystem::path const Pilot = CLOUDBREAK_PILOT_PROJECT;

/** @brief Threshold of a gate written ">= value" in an evaluation suite. */
double GateThreshold(nlohmann::json const& gates, char const* metric)
{
    std::string const text = gates.at(metric).get<std::string>();
    Check(text.rfind(">= ", 0) == 0, std::string("the gate of ") + metric + " is a lower bound");
    return std::stod(text.substr(3));
}

/**
 * @brief Every stage of a curriculum has its qualification entry, in the curriculum's order
 *        the qualified stages come first, and `reachable` holds for each qualified stage.
 * @param reachable (stage of curriculum.json, its qualification entry) -> whether the
 *        reference reaches what the stage asks.
 * @return Number of qualified stages.
 */
template<typename Reachable>
int CheckQualification(std::filesystem::path const& project, Reachable&& reachable)
{
    nlohmann::json const curriculum = ReadJsonFile(project / "curriculum.json");
    nlohmann::json const qualification = ReadJsonFile(project / "qualification.json").at("stages");
    Check(qualification.size() == curriculum.at("stages").size(), "qualification.json lists the stages of curriculum.json, no other");
    int qualified = 0;
    bool unqualifiedSeen = false;
    for (nlohmann::json const& stage : curriculum.at("stages"))
    {
        std::string const name = stage.at("name").get<std::string>();
        Check(qualification.contains(name), "stage " + name + " has a qualification entry");
        nlohmann::json const& entry = qualification.at(name);
        if (!entry.at("qualified").get<bool>())
        {
            unqualifiedSeen = true;
            continue;
        }
        Check(!unqualifiedSeen, "stage " + name + " is qualified after a stage that is not: a run could not stop before it");
        Check(entry.at("reference").is_string(), "qualified stage " + name + " names its reference controller");
        Check(reachable(stage, entry), "the reference controller reaches the gate of stage " + name);
        ++qualified;
    }
    return qualified;
}

/** @brief Copilot: the promotion threshold of a qualified stage is at most its reference's success rate. */
void CopilotGatesAreReachable()
{
    int const qualified = CheckQualification(Copilot, [](nlohmann::json const& stage, nlohmann::json const& entry) {
        nlohmann::json const& promotion = stage.at("promotion");
        std::string const metric = promotion.value("metric", std::string());
        bool const measured = metric == "success.rate" || metric == "flight_held";
        return measured && promotion.at("threshold").get<double>() <= entry.at("success").get<double>();
    });
    Check(qualified >= 1, "the copilot's first stages are qualified");
}

/** @brief Both patrols have wingmen for the first time at five Blues. The first
 *         block must expose them to the task regardless of the run rehearsal clock.
 */
void FiveBlueEntry()
{
    auto const plan = ppokit::runtime::LoadOrchestrationPlan(Copilot / "curriculum.json");
    ppokit::runtime::CurriculumEngine engine(plan);
    auto const entry = engine.StageIndex("5v0-entry");
    auto const gate = engine.StageIndex("5v0");
    Check(entry && gate && *entry + 1 == *gate && *entry > 0
            && plan.stages[*entry - 1].name == "4v4-consolidation",
        "the introduction precedes the five-aircraft gate");
    Check(engine.Payload(*entry) == engine.Payload(*gate) && !plan.stages[*gate].rehearsalWeights.empty(),
        "the gate keeps the same task and restores rehearsals");
    // Include a segment restart inside the block and starts that would draw a solo rehearsal.
    for (std::uint64_t start : {0ULL, 1ULL, 1790ULL, 1791ULL})
    {
        engine.Restore(*entry, 0, 0, start, start);
        Check(engine.ActiveStage() == *entry, "the first update collects five-aircraft patrols");
        Check(!engine.RecordEvaluation("validation", {{"patrol_intact.rate", 1.0}}, true).changed,
            "an early validation cannot skip the introduction");
        for (std::uint64_t step = 1; step < plan.blockUpdates; ++step)
        {
            engine.RecordUpdate(start + step);
            engine.RestoreJson(engine.StateJson());
            Check(engine.ActiveStage() == *entry, "a resumed block stays on the patrol");
        }
        engine.RecordUpdate(start + plan.blockUpdates);
        Check(engine.Stage() == *gate, "one block grants access only to the actual gate");
        Check(!engine.RecordEvaluation("validation", {{"success.rate", 1.0}, {"patrol_intact.rate", 19.0 / 26.0}}, true).changed,
            "successful leaders cannot bypass the intact-patrol gate");
        Check(engine.RecordEvaluation("validation", {{"patrol_intact.rate", 20.0 / 26.0}}, true).changed
                && engine.StageName() == "5v4",
            "the original intact-patrol criterion still promotes to 5v4");
    }
}

/**
 * @brief Pilot: every stage is qualified, promotes on the gates of the validation suite and
 *        nothing less, and the reference pilot passes those gates.
 */
void PilotGatesAreReachable()
{
    nlohmann::json const gates = ReadJsonFile(Pilot / "eval" / "validation.json").at("gates");
    double const success = GateThreshold(gates, "success.rate");
    double const flightHeld = GateThreshold(gates, "flight_held.rate");
    int const qualified = CheckQualification(Pilot, [&](nlohmann::json const& stage, nlohmann::json const& entry) {
        nlohmann::json const& promotion = stage.at("promotion");
        // No metric: the stage is promoted when the suite passes all its gates.
        bool const onGates = promotion.at("source") == "evaluation" && promotion.at("suite") == "validation"
            && promotion.value("metric", std::string()).empty() && promotion.at("threshold").get<double>() == 1.0;
        return onGates && success <= entry.at("success").get<double>() && flightHeld <= entry.at("flight_held").get<double>();
    });
    std::size_t const stages = ReadJsonFile(Pilot / "curriculum.json").at("stages").size();
    Check(static_cast<std::size_t>(qualified) == stages, "every stage of the pilot is qualified");
}

/** @brief A scratch project that holds only a training.json with the given discount. */
std::filesystem::path ProjectWithDiscount(char const* name, double gamma)
{
    std::filesystem::path const project = std::filesystem::temp_directory_path() / name;
    std::filesystem::create_directories(project);
    std::ofstream(project / "training.json") << nlohmann::json{{"ppo", {{"gamma", gamma}}}}.dump();
    return project;
}

/** @brief The discounts of the two projects agree, and a project whose learner disagrees is refused. */
void DiscountsAgree()
{
    RewardSettings const rewards = LoadRewardSettings(Copilot);
    MissionControlSettings const mission = LoadMissionControlSettings(Copilot);
    double const copilot = CopilotDiscount(rewards, mission);
    RequireLearnerDiscount(Copilot, copilot, "the repository's copilot");
    double const pilot = LoadPilotSettings(Pilot).gamma;
    RequireLearnerDiscount(Pilot, pilot, "the repository's pilot");
    std::filesystem::path const same = ProjectWithDiscount("cloudbreak_discount_same", copilot);
    RequireLearnerDiscount(same, copilot, "a copy that agrees");
    std::filesystem::path const other = ProjectWithDiscount("cloudbreak_discount_other", rewards.gamma);
    RejectsNaming([&] { RequireLearnerDiscount(other, copilot, "rewards.json and pilot_steps"); }, "rewards.json and pilot_steps",
        "a learner that discounts one game step where a decision flies several is refused");
    Rejects([&] { RequireLearnerDiscount(other / "missing", copilot, "nothing"); }, "a project without training.json is refused");
    std::filesystem::remove_all(same);
    std::filesystem::remove_all(other);
}

/** @brief A checkpoint flies with the pilot it was trained with, or with one that says it replaces it. */
void TrainedPilotIsKept()
{
    std::string const first(64, 'a');
    std::string const second(64, 'b');
    RequireTrainedPilot(ReferencePilotName, ReferencePilotName, "");
    RequireTrainedPilot(first, first, "");
    RejectsNaming([&] { RequireTrainedPilot(first, second, ""); }, first, "another neural pilot is refused, the trained one named");
    RejectsNaming([&] { RequireTrainedPilot(ReferencePilotName, first, ""); }, "replaces", "reference to neural is refused, the way out named");
    Rejects([&] { RequireTrainedPilot(first, ReferencePilotName, ""); }, "neural to reference is refused");
    Rejects([&] { RequireTrainedPilot("", ReferencePilotName, ""); }, "a checkpoint that names no pilot is refused");
    Rejects([&] { RequireTrainedPilot("", first, ReferencePilotName); }, "an unknown pilot is not the one 'replaces' names");
    RequireTrainedPilot(ReferencePilotName, first, ReferencePilotName);
    Rejects([&] { RequireTrainedPilot(second, first, ReferencePilotName); }, "'replaces' accepts the pilot it names, no other");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakQualificationTests", [] {
        CopilotGatesAreReachable();
        FiveBlueEntry();
        PilotGatesAreReachable();
        DiscountsAgree();
        TrainedPilotIsKept();
    });
}
