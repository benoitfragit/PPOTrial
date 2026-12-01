/**
 * @file PPOKit/studio/tests/curriculum_view_tests.cpp
 * @brief The curriculum editor, run headless: the switch (off, on, off again), the stages as
 *        a row, the sample curriculum with every rule kind, a stage showing only what it
 *        changes, the preview, an invalid stage, and the Curriculum page of a settings view.
 */
#include "curriculum_view.hpp"
#include "train_settings_view.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/**
 * @brief Draws one frame of a view.
 * @param text When given, receives the text of the frame, as ImGui logs it.
 */
template<typename View>
void Frame(View& view, std::string* text = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("curriculum", nullptr, ImGuiWindowFlags_NoDecoration);
    if (text != nullptr)
    {
        ImGui::LogToBuffer(6);
    }
    view.Draw();
    if (text != nullptr)
    {
        *text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
    }
    ImGui::End();
    ImGui::Render();
}

/** @brief A left click at `point`: the pointer moves, presses, then releases. */
template<typename View>
void Click(View& view, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(view);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view);
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

/** @brief The Curriculum page of a settings view, as the project window hosts it. */
struct CurriculumPage final
{
    studio::TrainSettingsView& settings;

    void Draw() { settings.DrawCurriculum(); }
};

std::string ReadFile(char const* path)
{
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

int Run()
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 1000.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    auto const task = schema::LoadTaskSchema(PPOKIT_SAMPLE_TASK);

    {
        // No curriculum: the switch and the explanation, nothing else; the box creates a first stage.
        auto document = editor::TrainSettingsDocument::Open(R"({ "schema": "ppokit.train/1" })", "train.json");
        document.AttachTask(task);
        studio::CurriculumView view(document);
        std::string text;
        Frame(view, &text);
        Check(!document.Curriculum() && Has(text, "[ ] Use a curriculum") && Has(text, "Without a curriculum")
                && !Has(text, "Add stage") && !Has(text, "Move to the next stage"),
            "curriculum off: only the switch and the explanation: " + text);
        Click(view, view.LastHotspots().use);
        Frame(view, &text);
        Check(document.Curriculum() && document.Curriculum()->stages.size() == 1
                && document.Curriculum()->stages[0].name == "start" && Has(text, "[x] Use a curriculum")
                && Has(text, "1  start") && Has(text, "+ Add stage"),
            "checking the box creates a curriculum of one stage: " + text);
        Check(Has(text, "Move to the next stage when success reaches") && Has(text, "% over the last")
                && Has(text, "% of episodes from earlier stages so they are not forgotten."),
            "the promotion rule is a sentence to fill in: " + text);
        Click(view, view.LastHotspots().addStage);
        Check(document.Curriculum()->stages.size() == 2, "\"+ Add stage\" adds a last stage");
        Frame(view, &text);
        Check(Has(text, "Stage 2 \xC2\xB7 ") && Has(text, "\xE2\x86\x92"), "the new stage is selected, after an arrow: " + text);
        Click(view, view.LastHotspots().remove);
        Check(document.Curriculum()->stages.size() == 1, "Remove removes the selected stage");
        auto edited = *document.Curriculum();
        edited.window = 77;
        document.SetCurriculum(edited);
        view.SetUsed(false);
        Frame(view, &text);
        Check(!document.Curriculum() && Has(text, "[ ] Use a curriculum") && !Has(text, "Add stage"),
            "unchecking the box takes the stages out of the document");
        view.SetUsed(true);
        Check(document.Curriculum() && document.Curriculum()->window == 77, "checking it again brings the same stages back");
        document.Undo();
        Check(!document.Curriculum(), "the switch is one undo step");
    }

    auto document = editor::TrainSettingsDocument::Open(ReadFile(PPOKIT_SAMPLE_TRAIN), "train.json");
    document.AttachTask(task);
    studio::CurriculumView view(document);
    for (std::size_t stage = 0; stage < document.Curriculum()->stages.size(); ++stage)
    {
        view.SelectStage(stage);
        view.SetPreviewShown(stage % 2 == 0);
        Frame(view);
        Frame(view);
    }
    view.SetPreviewShown(false);
    Check(!document.Dirty(), "looking at every stage changes nothing");

    // A stage shows what it changes; the settings left at their default are counted, and shown on demand.
    view.SelectStage(0);
    std::string text;
    Frame(view, &text);
    Check(Has(text, "1  calm") && Has(text, "2  windy") && Has(text, "3  full") && Has(text, "Stage 1 \xC2\xB7 calm"),
        "the stages are a row of buttons, the selected one titled below: " + text);
    Check(Has(text, "what changes in this stage") && Has(text, "Opponents") && Has(text, "Start")
            && !Has(text, "Wind kt") && !Has(text, "Gusts"),
        "the stage lists only the settings it changes: " + text);
    Check(Has(text, "2 other settings keep their default value.") && Has(text, "Show all"),
        "the settings left at their default are counted in one line");
    Click(view, view.LastHotspots().showAll);
    Frame(view, &text);
    Check(Has(text, "Wind kt") && Has(text, "Gusts") && Has(text, "every scenario setting")
            && Has(text, "Show only what changes") && !Has(text, "other settings keep"),
        "\"Show all\" lists every scenario setting: " + text);
    view.SetAllShown(false);
    Click(view, view.LastHotspots().firstStage);
    view.SelectStage(2);
    Frame(view, &text);
    Check(Has(text, "Stage 3 \xC2\xB7 full") && Has(text, "[x] Own window") && Has(text, "[ ] Own threshold"),
        "a stage with its own window says so: " + text);
    view.SetPreviewShown(true);
    Frame(view, &text);
    Check(Has(text, "Preview") && Has(text, "2 000 scenarios drawn from this stage") && Has(text, "Hide the preview"),
        "the preview is drawn on demand");
    view.SetPreviewShown(false);
    Check(!document.Dirty(), "showing, hiding and selecting change nothing in the file");

    auto broken = *document.Curriculum();
    broken.stages[1].name = "not valid";
    document.SetCurriculum(broken);
    Frame(view, &text);
    Check(document.CurriculumProblem().find("stages[1].name") != std::string::npos
            && Has(text, "Training would refuse this curriculum.") && Has(text, "stages[1].name"),
        "an invalid stage: the status line carries the message of training: " + text);
    document.Undo();
    Frame(view, &text);
    Check(!Has(text, "Training would refuse"), "a valid curriculum has no status line");

    // The settings view with a task draws the Training page and the curriculum of the same file.
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_curriculum_view_train.json";
    std::ofstream(path, std::ios::binary) << ReadFile(PPOKIT_SAMPLE_TRAIN);
    {
        studio::TrainSettingsView settings(path, task);
        Frame(settings);
        CurriculumPage page{settings};
        Frame(page);
        std::string pageText;
        Frame(page, &pageText);
        Check(settings.Document().Curriculum().has_value() && !settings.Dirty(), "the settings view reads the curriculum");
        Check(Has(pageText, "Optional. Train on easy scenarios first and move on once the agent succeeds.")
                && Has(pageText, "[ Revert ]") && Has(pageText, "[ Save ]") && Has(pageText, "[x] Use a curriculum")
                && Has(pageText, "1  calm"),
            "the Curriculum page has its header, its switch and its stages: " + pageText);
        settings.Curriculum().SetUsed(false);
        Frame(page, &pageText);
        Check(settings.Dirty() && Has(pageText, "Unsaved changes") && Has(pageText, "[ ] Use a curriculum")
                && !Has(pageText, "1  calm"),
            "switched off, the page keeps only the explanation and says the file has unsaved changes: " + pageText);
        settings.Revert();
        Check(settings.Document().Curriculum().has_value() && !settings.Dirty(), "Revert reads the stages again");
        settings.Document().Set(core::PpoParameter::Gamma, 0.995);
        settings.Revert();
        Check(settings.Document().Curriculum().has_value(), "revert keeps the task, hence the curriculum");
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);

    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    if (failures != 0)
    {
        std::cerr << failures << " curriculum view check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio curriculum view tests passed\n";
    return 0;
}

} // namespace

int main()
{
    try
    {
        return Run();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
