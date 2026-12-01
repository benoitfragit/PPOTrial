/**
 * @file PPOKit/studio/tests/graph_editor_view_tests.cpp
 * @brief The imnodes editor view, run headless: real ImGui and imnodes frames without a
 *        renderer. Draws the Blue graph (every block kind but Bernoulli), a broken graph,
 *        both networks, keyboard undo/redo and saving, and types in the number fields of
 *        the inspector (convolution counts, layers and width, mask fill, log-std bounds).
 */
#include "graph_editor_view.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

using namespace ppokit;
using editor::Network;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

std::string ReadFile(std::filesystem::path const& path)
{
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

/** @brief ImGui and imnodes contexts for headless frames; the font atlas is built in memory. */
class HeadlessImGui final
{
public:
    HeadlessImGui()
    {
        ImGui::CreateContext();
        ImNodes::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(1600.F, 900.F);
        io.DeltaTime = 1.F / 60.F;
        io.IniFilename = nullptr;
        // Like the studio renderer, so that fonts are rebuilt at every zoom size.
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    }
    ~HeadlessImGui()
    {
        ImNodes::DestroyContext();
        ImGui::DestroyContext();
    }
    HeadlessImGui(HeadlessImGui const&) = delete;
    HeadlessImGui& operator=(HeadlessImGui const&) = delete;

    /** @brief One full frame of the editor in a full-screen window. */
    static void Frame(studio::GraphEditorView& view)
    {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("PPOKit studio", nullptr, ImGuiWindowFlags_NoDecoration);
        view.Draw();
        ImGui::End();
        ImGui::Render();
        AcceptTextures(*ImGui::GetDrawData());
    }

    /** @brief Plays the renderer: every texture ImGui asks for is accepted, none is uploaded. */
    static void AcceptTextures(ImDrawData const& data)
    {
        if (data.Textures == nullptr)
        {
            return;
        }
        for (ImTextureData* texture : *data.Textures)
        {
            if (texture->Status == ImTextureStatus_WantCreate)
            {
                texture->SetTexID(static_cast<ImTextureID>(texture->UniqueID + 1));
                texture->SetStatus(ImTextureStatus_OK);
            }
            else if (texture->Status == ImTextureStatus_WantUpdates)
            {
                texture->SetStatus(ImTextureStatus_OK);
            }
            else if (texture->Status == ImTextureStatus_WantDestroy)
            {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }

    /** @brief One frame, returning the text it draws (the status bar included), as ImGui logs it. */
    static std::string FrameText(studio::GraphEditorView& view)
    {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("PPOKit studio", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::LogToBuffer(4);
        view.Draw();
        std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::End();
        ImGui::Render();
        AcceptTextures(*ImGui::GetDrawData());
        return text;
    }

    /** @brief Presses `key` for one frame, then releases it. */
    static void Press(studio::GraphEditorView& view, ImGuiKey key)
    {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(key, true);
        Frame(view);
        io.AddKeyEvent(key, false);
        Frame(view);
    }

    /** @brief Types `text`, one character per frame. */
    static void Type(studio::GraphEditorView& view, char const* text)
    {
        for (char const* character = text; *character != '\0'; ++character)
        {
            ImGui::GetIO().AddInputCharacter(static_cast<unsigned int>(*character));
            Frame(view);
        }
    }

    /** @brief Presses Ctrl + `key` for one frame, then releases it. */
    static void Chord(studio::GraphEditorView& view, ImGuiKey key)
    {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiMod_Ctrl, true);
        io.AddKeyEvent(key, true);
        Frame(view);
        io.AddKeyEvent(key, false);
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        Frame(view);
    }
};

void DrawsTheBlueGraph(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    auto document = editor::GraphDocument::Open(ReadFile(PPOKIT_BLUE_GRAPH_BLOCKS));
    studio::GraphEditorView view(task, std::move(document), {});
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    view.SelectNetwork(Network::Critic);
    for (int frame = 0; frame < 2; ++frame)
    {
        imgui.Frame(view);
    }
    Check(view.LastValidation().valid, "the Blue graph is drawn valid");
    Check(!view.Dirty(), "drawing does not modify the graph");
}

/** @brief The Blue graph opens fitted (below 100 %), zooms around a point, stays unmodified and fits again. */
void ZoomsAndFits(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    auto document = editor::GraphDocument::Open(ReadFile(PPOKIT_BLUE_GRAPH_BLOCKS));
    studio::GraphEditorView view(task, std::move(document), {});
    for (int frame = 0; frame < 5; ++frame)
    {
        imgui.Frame(view);
    }
    float const fitted = view.Zoom();
    std::string const layout = view.Document().LayoutJson();
    Check(fitted < 1.F && fitted >= 0.3F, "the Blue actor opens fitted to the canvas, below 100 %");
    view.ZoomCanvas(1.5F, ImVec2(100.F, 100.F));
    imgui.Frame(view);
    Check(std::abs(view.Zoom() - fitted * 1.5F) < 1e-4F, "zooming multiplies the zoom");
    view.ZoomCanvas(100.F, ImVec2(0.F, 0.F));
    Check(view.Zoom() == 2.5F, "the zoom stops at 250 %");
    imgui.Frame(view);
    view.FitCanvas();
    for (int frame = 0; frame < 4; ++frame)
    {
        imgui.Frame(view); // The fit waits for the node sizes to settle.
    }
    // Text sizes round differently at 250 %: the measured network differs by a few pixels.
    Check(std::abs(view.Zoom() - fitted) < 0.02F * fitted, "Fit comes back to the fitted zoom");
    Check(!view.Dirty(), "zooming does not modify the graph");
    Check(view.Document().LayoutJson() == layout, "zooming keeps the saved positions (at 100 %)");
}

/** @brief Nodes placed automatically (no layout file) do not overlap in a column. */
void PlacesWithoutOverlap()
{
    auto const document = editor::GraphDocument::Open(ReadFile(PPOKIT_BLUE_GRAPH_BLOCKS));
    std::vector<editor::EditorNode> const& nodes = document.At(Network::Actor).nodes;
    for (std::size_t first = 0; first < nodes.size(); ++first)
    {
        for (std::size_t second = first + 1; second < nodes.size(); ++second)
        {
            bool const sameColumn = nodes[first].position.x == nodes[second].position.x;
            float const distance = std::abs(nodes[first].position.y - nodes[second].position.y);
            Check(!sameColumn || distance >= 140.F,
                nodes[first].name + " and " + nodes[second].name + " are at least one node apart");
        }
    }
}

void DrawsErrors(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    auto document = editor::GraphDocument::Open(R"({
      "schema": "ppokit.graph/2",
      "actor": { "nodes": { "own": { "type": "input", "from": "observation.own" },
                            "joined": { "type": "concat" },
                            "odd": { "type": "transformer" } },
                 "edges": [ ["own", "joined.in1"], ["own", "joined.in3"], ["own", "missing"] ] }
    })");
    studio::GraphEditorView view(task, std::move(document), {});
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(!view.LastValidation().valid && !view.LastValidation().message.empty(),
        "a broken graph is drawn with its error");
}

/**
 * @brief A Conv 1D on the lidar of Blue: drawn with its layout, its settings shown in the
 *        inspector without modifying the graph, and a wrong setting drawn with its error.
 */
void DrawsConvolution(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const lidar = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, lidar, "from", "observation.lidar");
    std::string const scan = document.AddNode(Network::Actor, schema::BlockType::Conv1d, {240, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {480, 0});
    document.Connect(Network::Actor, lidar, scan, "");
    document.Connect(Network::Actor, scan, policy, "");
    std::string const own = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, own, "from", "observation.own");
    document.Connect(Network::Critic, own, document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    std::string const graph = document.GraphJson();

    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(scan);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(view.LastValidation().valid, "a Conv 1D from the palette is drawn valid: " + view.LastValidation().message);
    Check(view.LastValidation().actorLayouts.count(scan) == 1
            && view.LastValidation().actorLayouts.at(scan) == "8 filters x 61 positions",
        "the view knows how to read the output of the Conv 1D");
    Check(view.Document().GraphJson() == graph, "drawing a Conv 1D and its settings does not modify the graph");

    auto broken = editor::GraphDocument::Open(graph);
    broken.SetParameter(Network::Actor, scan, "channels", 2);
    studio::GraphEditorView brokenView(task, std::move(broken), {});
    brokenView.OpenSettings(scan);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(brokenView);
    }
    Check(!brokenView.LastValidation().valid && brokenView.LastValidation().node == scan
            && brokenView.LastValidation().detail.find("is not a multiple of channels 2") != std::string::npos,
        "a Conv 1D whose channels do not divide its input is drawn with its error: "
            + brokenView.LastValidation().message);
}

/**
 * @brief A Conv 2D after a layer of 24 values: drawn with its error until its grid is set,
 *        then with its layout, its settings shown in the inspector without modifying the graph.
 */
void DrawsGridConvolution(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const lifted = document.AddNode(Network::Actor, schema::BlockType::Dense, {240, 0});
    document.SetParameter(Network::Actor, lifted, "width", 24);
    std::string const grid = document.AddNode(Network::Actor, schema::BlockType::Conv2d, {480, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {720, 0});
    document.Connect(Network::Actor, own, lifted, "");
    document.Connect(Network::Actor, lifted, grid, "");
    document.Connect(Network::Actor, grid, policy, "");
    std::string const criticOwn = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, criticOwn, "from", "observation.own");
    document.Connect(Network::Critic, criticOwn,
        document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    std::string const fromPalette = document.GraphJson();

    studio::GraphEditorView fresh(task, editor::GraphDocument::Open(fromPalette), {});
    fresh.OpenSettings(grid);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(fresh);
    }
    Check(!fresh.LastValidation().valid && fresh.LastValidation().node == grid
            && fresh.LastValidation().detail.find("is not channels 1 x height 3 x width 3") != std::string::npos,
        "a Conv 2D from the palette asks for its grid: " + fresh.LastValidation().message);
    Check(fresh.Document().GraphJson() == fromPalette, "drawing the error of a Conv 2D does not modify the graph");

    document.SetParameters(Network::Actor, grid, nlohmann::ordered_json{{"height", 4}, {"width", 6},
        {"padding", "circular_width"}});
    std::string const graph = document.GraphJson();
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(grid);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(view.LastValidation().valid, "a Conv 2D with its grid is drawn valid: " + view.LastValidation().message);
    Check(view.LastValidation().actorLayouts.count(grid) == 1
            && view.LastValidation().actorLayouts.at(grid) == "8 filters x 4 rows x 6 columns",
        "the view knows how to read the output of the Conv 2D");
    Check(view.Document().GraphJson() == graph, "drawing a Conv 2D and its settings does not modify the graph");
}

/**
 * @brief Identifier of the number field `label` of a node of the actor shown in the
 *        inspector (its text box), or 0: the view scopes it by network and node.
 */
ImGuiID NumberFieldId(std::string const& node, char const* label)
{
    for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
    {
        if (std::string(window->Name).find("block-panel") != std::string::npos)
        {
            int const network = static_cast<int>(Network::Actor);
            ImGuiID const networkScope = ImHashData(&network, sizeof(network), window->ID);
            return ImHashStr(label, 0, ImHashStr(node.c_str(), 0, networkScope));
        }
    }
    return 0;
}

/** @brief Puts the keyboard in the number field `label` of `node`, as a click in it would, its text selected. */
bool EnterNumberField(HeadlessImGui& imgui, studio::GraphEditorView& view, std::string const& node, char const* label)
{
    ImGuiID const field = NumberFieldId(node, label);
    ImGui::ActivateItemByID(field);
    ImGui::GetCurrentContext()->NavNextActivateFlags = ImGuiActivateFlags_PreferInput;
    imgui.Frame(view);
    imgui.Frame(view);
    return field != 0 && ImGui::GetActiveID() == field;
}

/** @brief A count of a node of the actor, as graph.json holds it. */
int CountOf(studio::GraphEditorView const& view, std::string const& node, char const* key)
{
    for (editor::EditorNode const& candidate : view.Document().At(Network::Actor).nodes)
    {
        if (candidate.name == node)
        {
            return candidate.parameters.value(key, 0);
        }
    }
    return -1;
}

/** @brief A real setting of a node of the actor, as graph.json holds it; NaN when the node does not have it. */
double RealOf(studio::GraphEditorView const& view, std::string const& node, char const* key)
{
    for (editor::EditorNode const& candidate : view.Document().At(Network::Actor).nodes)
    {
        if (candidate.name == node)
        {
            return candidate.parameters.value(key, std::nan(""));
        }
    }
    return std::nan("");
}

/**
 * @brief Typing in the count fields of a Conv 1D: digits are held while the field is edited,
 *        applied once when it is left (Enter, Tab, another node selected), given up on
 *        Escape; a step button applies when it is released, without Enter; a value out of
 *        range is refused with a message.
 */
void TypesConvolutionCounts(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const lidar = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, lidar, "from", "observation.lidar");
    std::string const scan = document.AddNode(Network::Actor, schema::BlockType::Conv1d, {240, 0});
    std::string const deeper = document.AddNode(Network::Actor, schema::BlockType::Conv1d, {480, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {720, 0});
    document.Connect(Network::Actor, lidar, scan, "");
    document.Connect(Network::Actor, scan, deeper, "");
    document.Connect(Network::Actor, deeper, policy, "");
    std::string const own = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, own, "from", "observation.own");
    document.Connect(Network::Critic, own, document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    std::string const graph = document.GraphJson();

    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(scan);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }

    // Enter applies what was typed, once.
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard");
    imgui.Type(view, "16");
    Check(CountOf(view, scan, "filters") == 8 && !view.Dirty(), "digits being typed are not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, scan, "filters") == 16 && view.Dirty()
            && view.LastValidation().actorLayouts.at(scan) == "16 filters x 61 positions",
        "Enter applies the count typed and the graph is validated again");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the count typed is one undo step, whatever its number of digits");

    // Escape gives up.
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard again");
    imgui.Type(view, "32");
    imgui.Press(view, ImGuiKey_Escape);
    imgui.Frame(view);
    Check(view.Document().GraphJson() == graph, "Escape gives up the count typed");

    // A value out of range is refused, with a message in the status bar.
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard a third time");
    imgui.Type(view, "0");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Filters: at least 1") != std::string::npos,
        "a count of zero is refused with a message");
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard a fourth time");
    imgui.Type(view, "5000");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Filters: at most 4096") != std::string::npos,
        "a count above the largest size is refused with a message");

    // Tab leaves the field: the count is applied.
    Check(EnterNumberField(imgui, view, scan, "Kernel"), "the Kernel field takes the keyboard");
    imgui.Type(view, "5");
    Check(CountOf(view, scan, "kernel") == 3, "the kernel being typed is not applied");
    imgui.Press(view, ImGuiKey_Tab);
    imgui.Frame(view);
    Check(CountOf(view, scan, "kernel") == 5, "leaving the field with Tab applies the count");

    // A step button applies when it is released, without Enter.
    ImGui::ClearActiveID();
    imgui.Frame(view);
    ImGui::ActivateItemByID(ImHashStr("+", 0, NumberFieldId(scan, "Stride")));
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(CountOf(view, scan, "stride") == 2, "the + button applies the next count");

    // Selecting another node leaves the field: the count is applied to the node it was typed for, and the same
    // field of the node now shown does not take over the text.
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard a last time");
    imgui.Type(view, "12");
    view.OpenSettings(deeper);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(CountOf(view, scan, "filters") == 12 && view.LastValidation().valid,
        "selecting another node applies the count being typed to its node");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, deeper, "filters") == 8 && ImGui::GetActiveID() == 0,
        "the node selected meanwhile keeps its own count: its field did not take over the text");
}

/** @brief A Conv 2D from the palette, after a layer of 24 values: typing its grid makes the graph valid. */
void TypesTheGridOfAConvolution(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const lifted = document.AddNode(Network::Actor, schema::BlockType::Dense, {240, 0});
    document.SetParameter(Network::Actor, lifted, "width", 24);
    std::string const grid = document.AddNode(Network::Actor, schema::BlockType::Conv2d, {480, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {720, 0});
    document.Connect(Network::Actor, own, lifted, "");
    document.Connect(Network::Actor, lifted, grid, "");
    document.Connect(Network::Actor, grid, policy, "");
    std::string const criticOwn = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, criticOwn, "from", "observation.own");
    document.Connect(Network::Critic, criticOwn,
        document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");

    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(grid);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(!view.LastValidation().valid, "a Conv 2D from the palette asks for its grid");
    Check(EnterNumberField(imgui, view, grid, "Height"), "the Height field takes the keyboard");
    imgui.Type(view, "4");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, grid, "height") == 4 && !view.LastValidation().valid
            && view.LastValidation().detail.find("is not channels 1 x height 4 x width 3") != std::string::npos,
        "the height typed is applied and the message follows: " + view.LastValidation().message);
    Check(EnterNumberField(imgui, view, grid, "Width"), "the Width field takes the keyboard");
    imgui.Type(view, "6");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, grid, "width") == 6 && view.LastValidation().valid
            && view.LastValidation().actorLayouts.at(grid) == "8 filters x 4 rows x 6 columns",
        "typing the grid of the input makes the Conv 2D valid: " + view.LastValidation().message);
}

/**
 * @brief An actor with every block whose inspector has a number field that is not a
 *        convolution count: two MLPs (Layers, Width), a max pool with a custom mask fill
 *        and a Gaussian head whose log-std follows the state (Log-std min and max).
 */
editor::GraphDocument NumberSettingsDocument()
{
    editor::GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const red = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 200});
    document.SetParameter(Network::Actor, red, "from", "observation.red_tracks");
    std::string const best = document.AddNode(Network::Actor, schema::BlockType::MaskedPool, {240, 200});
    document.SetParameter(Network::Actor, best, "mode", "max");
    document.SetParameter(Network::Actor, best, "mask_fill", -1.0e9);
    std::string const features = document.AddNode(Network::Actor, schema::BlockType::Concat, {480, 0});
    std::string const trunk = document.AddNode(Network::Actor, schema::BlockType::Mlp, {720, 0});
    std::string const deeper = document.AddNode(Network::Actor, schema::BlockType::Mlp, {960, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {1200, 0});
    nlohmann::ordered_json logStd;
    logStd["log_std"] = "state";
    logStd["log_std_min"] = -20.F;
    logStd["log_std_max"] = 2.F;
    document.SetParameters(Network::Actor, policy, logStd);
    document.Connect(Network::Actor, red, best, "");
    document.Connect(Network::Actor, own, features, "in1");
    document.Connect(Network::Actor, best, features, "in2");
    document.Connect(Network::Actor, features, trunk, "");
    document.Connect(Network::Actor, trunk, deeper, "");
    document.Connect(Network::Actor, deeper, policy, "");
    std::string const criticOwn = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, criticOwn, "from", "observation.own");
    document.Connect(Network::Critic, criticOwn,
        document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    return document;
}

/** @brief Name of the node of `type` of rank `rank` (0 for the first) in the actor of `document`, or nothing. */
std::string NodeOfType(editor::GraphDocument const& document, char const* type, std::size_t rank = 0)
{
    for (editor::EditorNode const& node : document.At(Network::Actor).nodes)
    {
        if (node.type != type)
        {
            continue;
        }
        if (rank == 0)
        {
            return node.name;
        }
        --rank;
    }
    return {};
}

/**
 * @brief The inspector of an MLP, of a max pool with a mask fill and of a Gaussian head with a
 *        state log-std is drawn with the assertions of Dear ImGui on (its number fields must
 *        not ask InputInt, InputFloat or InputDouble for "Enter returns true"), without
 *        modifying the graph.
 */
void DrawsNumberSettings(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document = NumberSettingsDocument();
    std::string const graph = document.GraphJson();
    std::string const trunk = NodeOfType(document, "mlp");
    std::string const best = NodeOfType(document, "masked_pool");
    std::string const policy = NodeOfType(document, "gaussian_head");
    studio::GraphEditorView view(task, std::move(document), {});
    for (std::string const& node : {trunk, best, policy})
    {
        view.OpenSettings(node);
        for (int frame = 0; frame < 3; ++frame)
        {
            imgui.Frame(view);
        }
        Check(view.LastValidation().valid, "the number settings of " + node + " are drawn on a valid graph: "
            + view.LastValidation().message);
    }
    Check(view.Document().GraphJson() == graph, "drawing the number settings does not modify the graph");
}

/**
 * @brief Typing Layers and Width of an MLP: held while the field is edited, applied once when
 *        it is left (Enter, Tab, another node selected), given up on Escape; a step button
 *        applies when it is released; a count below one is refused with a message.
 */
void TypesLayerCounts(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document = NumberSettingsDocument();
    std::string const graph = document.GraphJson();
    std::string const trunk = NodeOfType(document, "mlp");
    std::string const deeper = NodeOfType(document, "mlp", 1);
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(trunk);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(!deeper.empty() && deeper != trunk, "the document has a second MLP");

    // Enter applies what was typed, once.
    Check(EnterNumberField(imgui, view, trunk, "Layers"), "the Layers field takes the keyboard");
    imgui.Type(view, "3");
    Check(CountOf(view, trunk, "layers") == 2 && !view.Dirty(), "the layers being typed are not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, trunk, "layers") == 3 && view.Dirty() && view.LastValidation().valid,
        "Enter applies the layers typed");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the layers typed are one undo step");

    // Escape gives up.
    Check(EnterNumberField(imgui, view, trunk, "Width"), "the Width field takes the keyboard");
    imgui.Type(view, "128");
    imgui.Press(view, ImGuiKey_Escape);
    imgui.Frame(view);
    Check(view.Document().GraphJson() == graph, "Escape gives up the width typed");

    // A count below one is refused, with a message in the status bar.
    Check(EnterNumberField(imgui, view, trunk, "Layers"), "the Layers field takes the keyboard again");
    imgui.Type(view, "0");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Layers: at least 1") != std::string::npos,
        "zero layers are refused with a message");
    Check(EnterNumberField(imgui, view, trunk, "Width"), "the Width field takes the keyboard again");
    imgui.Type(view, "-8");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Width: at least 1") != std::string::npos,
        "a negative width is refused with a message");

    // Tab leaves the field: the width is applied, in one undo step whatever its number of digits.
    Check(EnterNumberField(imgui, view, trunk, "Width"), "the Width field takes the keyboard a third time");
    imgui.Type(view, "128");
    Check(CountOf(view, trunk, "width") == 64, "the width being typed is not applied");
    imgui.Press(view, ImGuiKey_Tab);
    imgui.Frame(view);
    Check(CountOf(view, trunk, "width") == 128, "leaving the field with Tab applies the width");
    ImGui::ClearActiveID();
    imgui.Frame(view);
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the width typed is one undo step");

    // A step button applies when it is released, without Enter, with the step of its field.
    ImGui::ActivateItemByID(ImHashStr("+", 0, NumberFieldId(trunk, "Width")));
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(CountOf(view, trunk, "width") == 72, "the + button of Width adds 8");

    // Selecting another node leaves the field: the width goes to the node it was typed for.
    Check(EnterNumberField(imgui, view, trunk, "Width"), "the Width field takes the keyboard a last time");
    imgui.Type(view, "32");
    view.OpenSettings(deeper);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(CountOf(view, trunk, "width") == 32 && view.LastValidation().valid,
        "selecting another node applies the width being typed to its node");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, deeper, "width") == 64 && ImGui::GetActiveID() == 0,
        "the MLP selected meanwhile keeps its own width: its field did not take over the text");
}

/**
 * @brief Typing the mask fill of a max pool and the log-std bounds of a Gaussian head: applied
 *        once when the field is left, given up on Escape (also when the value shown is
 *        rounded), a fill that is not finite refused with its message, and bounds in the
 *        wrong order reported by the validation as before.
 */
void TypesRealSettings(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document = NumberSettingsDocument();
    std::string const best = NodeOfType(document, "masked_pool");
    std::string const policy = NodeOfType(document, "gaussian_head");
    std::string const trunk = NodeOfType(document, "mlp");
    // A bound with more digits than its field shows ("-4.123").
    document.SetParameter(Network::Actor, policy, "log_std_min", -4.12345F);
    std::string const graph = document.GraphJson();
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(best);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }

    // Mask fill: Enter applies once, Escape gives up, a value that is not finite is refused.
    Check(EnterNumberField(imgui, view, best, "Mask fill"), "the Mask fill field takes the keyboard");
    imgui.Type(view, "-5.5");
    Check(RealOf(view, best, "mask_fill") == -1.0e9 && !view.Dirty(), "the fill being typed is not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(RealOf(view, best, "mask_fill") == -5.5 && view.LastValidation().valid, "Enter applies the fill typed");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the fill typed is one undo step");
    Check(EnterNumberField(imgui, view, best, "Mask fill"), "the Mask fill field takes the keyboard again");
    imgui.Type(view, "7");
    imgui.Press(view, ImGuiKey_Escape);
    imgui.Frame(view);
    Check(view.Document().GraphJson() == graph, "Escape gives up the fill typed");
    Check(EnterNumberField(imgui, view, best, "Mask fill"), "the Mask fill field takes the keyboard a third time");
    imgui.Type(view, "1e999");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph
            && imgui.FrameText(view).find("Mask fill must be finite.") != std::string::npos,
        "a fill that is not finite is refused with its message");

    // Selecting another node leaves the field: the fill goes to the pool, not to the node now shown.
    Check(EnterNumberField(imgui, view, best, "Mask fill"), "the Mask fill field takes the keyboard a last time");
    imgui.Type(view, "-3");
    view.OpenSettings(trunk);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(RealOf(view, best, "mask_fill") == -3.0 && std::isnan(RealOf(view, trunk, "mask_fill")),
        "selecting another node applies the fill being typed to its pool");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "that fill is one undo step");

    // Log-std bounds: Escape leaves a bound as it is, even one the field shows rounded.
    view.OpenSettings(policy);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(EnterNumberField(imgui, view, policy, "Log-std min"), "the Log-std min field takes the keyboard");
    imgui.Type(view, "-9");
    imgui.Press(view, ImGuiKey_Escape);
    imgui.Frame(view);
    Check(view.Document().GraphJson() == graph, "Escape gives up the bound typed and keeps every digit of the old one");

    // Enter applies a bound, once; Tab too.
    Check(EnterNumberField(imgui, view, policy, "Log-std min"), "the Log-std min field takes the keyboard again");
    imgui.Type(view, "-6.5");
    Check(RealOf(view, policy, "log_std_min") == static_cast<double>(-4.12345F),
        "the bound being typed is not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(RealOf(view, policy, "log_std_min") == -6.5 && view.LastValidation().valid, "Enter applies the bound typed");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the bound typed is one undo step");
    Check(EnterNumberField(imgui, view, policy, "Log-std max"), "the Log-std max field takes the keyboard");
    imgui.Type(view, "1.5");
    imgui.Press(view, ImGuiKey_Tab);
    imgui.Frame(view);
    Check(RealOf(view, policy, "log_std_max") == 1.5 && view.LastValidation().valid,
        "leaving the field with Tab applies the bound");

    // Bounds in the wrong order are applied and reported by the validation, as before.
    ImGui::ClearActiveID();
    imgui.Frame(view);
    Check(EnterNumberField(imgui, view, policy, "Log-std min"), "the Log-std min field takes the keyboard a last time");
    imgui.Type(view, "3");
    imgui.Press(view, ImGuiKey_Enter);
    Check(RealOf(view, policy, "log_std_min") == 3.0 && !view.LastValidation().valid
            && view.LastValidation().node == policy,
        "a minimum above the maximum is shown with its error on the head: " + view.LastValidation().message);
}

/**
 * @brief A GRU from the palette: drawn valid with the memory it keeps, on the node and in
 *        the inspector, without modifying the graph; its width typed in the inspector is
 *        applied when the field is left, in one undo step, and a width of zero is refused.
 */
void DrawsAndTypesMemory(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const memory = document.AddNode(Network::Actor, schema::BlockType::Gru, {240, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {480, 0});
    document.Connect(Network::Actor, own, memory, "");
    document.Connect(Network::Actor, memory, policy, "");
    std::string const state = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, state, "from", "observation.own");
    document.Connect(Network::Critic, state, document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    std::string const graph = document.GraphJson();

    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(memory);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    std::string const drawn = imgui.FrameText(view);
    Check(view.LastValidation().valid, "a GRU from the palette is drawn valid: " + view.LastValidation().message);
    Check(view.LastValidation().actorLayouts.count(memory) == 1
            && drawn.find("memory of 32 values, cleared at each episode") != std::string::npos
            && drawn.find("State: memory of 32 values") != std::string::npos,
        "the node and the inspector say what the GRU remembers");
    Check(view.Document().GraphJson() == graph, "drawing a GRU and its setting does not modify the graph");

    Check(EnterNumberField(imgui, view, memory, "Width"), "the Width field of the GRU takes the keyboard");
    imgui.Type(view, "16");
    Check(CountOf(view, memory, "width") == 32 && !view.Dirty(), "the width being typed is not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, memory, "width") == 16 && view.LastValidation().valid
            && view.LastValidation().actorLayouts.at(memory) == "memory of 16 values, cleared at each episode",
        "Enter applies the width typed: the memory has that size");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the width typed is one undo step");

    Check(EnterNumberField(imgui, view, memory, "Width"), "the Width field takes the keyboard again");
    imgui.Type(view, "0");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Width: at least 1") != std::string::npos,
        "a memory of zero values is refused with a message");
}

void KeyboardUndoRedo(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    document.AddNode(Network::Actor, schema::BlockType::Dense, {0, 0});
    studio::GraphEditorView view(task, std::move(document), {});
    imgui.Frame(view);
    Check(view.Document().At(Network::Actor).nodes.size() == 1, "the document is shown as given");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().At(Network::Actor).nodes.empty(), "Ctrl+Z undoes");
    Check(view.Dirty(), "a document that differs from the one opened is to save");
    imgui.Chord(view, ImGuiKey_Y);
    Check(view.Document().At(Network::Actor).nodes.size() == 1, "Ctrl+Y redoes");
    Check(!view.Dirty() && view.UnsavedChanges().empty(), "back to the document as opened, nothing is to save");
}

/** @brief A click of a mouse button at a point of the screen: the pointer moves, presses, then releases. */
void Click(HeadlessImGui& imgui, studio::GraphEditorView& view, ImVec2 point, ImGuiMouseButton button = ImGuiMouseButton_Left)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    imgui.Frame(view);
    io.AddMouseButtonEvent(button, true);
    imgui.Frame(view);
    io.AddMouseButtonEvent(button, false);
    imgui.Frame(view);
    imgui.Frame(view);
}

/** @brief Two clicks at the same point, close enough in time to be a double-click. */
void DoubleClick(HeadlessImGui& imgui, studio::GraphEditorView& view, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    imgui.Frame(view);
    for (int click = 0; click < 2; ++click)
    {
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        imgui.Frame(view);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        imgui.Frame(view);
    }
    imgui.Frame(view);
}

/** @brief An input, then two dense layers one after the other: three blocks, two wires. */
editor::GraphDocument Chain()
{
    editor::GraphDocument document;
    std::string const input = document.AddNode(Network::Actor, schema::BlockType::Input, {40, 60});
    std::string const first = document.AddNode(Network::Actor, schema::BlockType::Dense, {330, 60});
    std::string const second = document.AddNode(Network::Actor, schema::BlockType::Dense, {620, 60});
    document.Connect(Network::Actor, input, first, "");
    document.Connect(Network::Actor, first, second, "");
    return document;
}

/** @brief Frames until the canvas has measured its blocks and fitted them. */
void Settle(HeadlessImGui& imgui, studio::GraphEditorView& view)
{
    for (int frame = 0; frame < 6; ++frame)
    {
        imgui.Frame(view);
    }
}

std::size_t NodeCount(studio::GraphEditorView const& view)
{
    return view.Document().At(Network::Actor).nodes.size();
}

std::size_t WireCount(studio::GraphEditorView const& view)
{
    return view.Document().At(Network::Actor).edges.size();
}

/** @brief Whether the actor has a wire from `source` to `target`. */
bool Wired(studio::GraphEditorView const& view, std::string const& source, std::string const& target)
{
    for (editor::EditorEdge const& wire : view.Document().At(Network::Actor).edges)
    {
        if (wire.source == source && wire.target == target)
        {
            return true;
        }
    }
    return false;
}

/** @brief Middle of the entry at `row` (from 0) of the popup menu that is open, in screen pixels. */
ImVec2 MenuEntry(int row)
{
    for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
    {
        if (window->Active && (window->Flags & ImGuiWindowFlags_Popup) != 0 && (window->Flags & ImGuiWindowFlags_Tooltip) == 0)
        {
            ImGuiStyle const& style = ImGui::GetStyle();
            float const line = ImGui::GetTextLineHeight() + style.ItemSpacing.y;
            return ImVec2(window->Pos.x + window->Size.x * 0.5F,
                window->Pos.y + style.WindowPadding.y + line * (static_cast<float>(row) + 0.5F) - style.ItemSpacing.y * 0.5F);
        }
    }
    return ImVec2(-1.F, -1.F);
}

/**
 * @brief Removing: Delete, the Remove button and the right-click menu remove the selected
 *        block with its wires; a selected wire is removed alone; each is one undo step; the
 *        Remove button does nothing while nothing is selected.
 */
void RemovesBlocksAndWires(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    std::string const before = view.Document().GraphJson();

    Click(imgui, view, view.NodeCenter("dense_1"));
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 2 && WireCount(view) == 0, "Delete removes the selected block and its two connections");
    Check(view.UnsavedChangesText() == "removed dense_1" && view.Dirty(), "the removal is noted as an unsaved change");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == before && !view.Dirty(), "one undo brings the block back with its connections");
    imgui.Chord(view, ImGuiKey_Y);
    Check(NodeCount(view) == 2 && WireCount(view) == 0, "redo removes it again");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);

    Click(imgui, view, view.NodeCenter("dense_1"));
    Click(imgui, view, view.LastHotspots().remove);
    Check(NodeCount(view) == 2 && WireCount(view) == 0, "the Remove button removes the selected block and its connections");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);
    Check(view.Document().GraphJson() == before, "one undo puts back what the Remove button removed");

    // Nothing selected: a click on the empty canvas, then on Remove, changes nothing.
    ImVec2 const empty(view.CanvasOrigin().x + 30.F, view.CanvasOrigin().y + 600.F);
    Click(imgui, view, empty);
    Click(imgui, view, view.LastHotspots().remove);
    Check(view.Document().GraphJson() == before, "Remove does nothing while nothing is selected");

    Click(imgui, view, view.NodeCenter("dense_2"), ImGuiMouseButton_Right);
    Click(imgui, view, MenuEntry(1));
    Check(NodeCount(view) == 2 && WireCount(view) == 1 && Wired(view, "input_1", "dense_1"),
        "right-click then Remove removes the block and its connection");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);

    ImVec2 const middle = view.WireMiddle(1);
    Click(imgui, view, ImVec2(view.CanvasOrigin().x + middle.x, view.CanvasOrigin().y + middle.y));
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 3 && WireCount(view) == 1 && !Wired(view, "dense_1", "dense_2"),
        "Delete removes the selected connection and leaves the blocks");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == before, "one undo brings the connection back");

    // The same through the class, without a frame in between: what a test or a caller selects is removed.
    view.SelectWire(0);
    view.RemoveSelection();
    Check(WireCount(view) == 1 && !Wired(view, "input_1", "dense_1"), "a wire selected through the view is removed");
    view.SelectNode("dense_2");
    view.RemoveSelection();
    Check(NodeCount(view) == 2 && WireCount(view) == 0, "a block selected through the view is removed with its wire");
}

/**
 * @brief The Blocks panel: its families and its search; a block dropped on the canvas is
 *        added, dropped on a wire it is inserted between the two blocks; each is one undo step.
 */
void AddsBlocksFromThePanel(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    std::string const before = view.Document().GraphJson();
    Check(view.ShownPanel() == studio::GraphEditorView::Panel::None, "the canvas starts without panel");
    Click(imgui, view, view.LastHotspots().addBlock);
    Check(view.ShownPanel() == studio::GraphEditorView::Panel::Blocks, "+ Add block opens the Blocks panel");

    std::vector<studio::GraphEditorView::OfferedCategory> const families = view.OfferedBlocks();
    std::string titles;
    for (studio::GraphEditorView::OfferedCategory const& family : families)
    {
        titles += family.title + (family.collapsed ? "- " : " ");
    }
    Check(titles == "Inputs Dense Combine Sets Convolution Memory Outputs Custom- ",
        "the blocks are listed by family, Custom folded: " + titles);
    Check(families[1].blocks == std::vector<std::string>{"Dense", "MLP"}, "the Dense family lists the dense blocks");
    view.SetBlockSearch("conv");
    std::vector<studio::GraphEditorView::OfferedCategory> const found = view.OfferedBlocks();
    Check(found.size() == 1 && found[0].title == "Convolution" && found[0].blocks == std::vector<std::string>{"Conv 1D", "Conv 2D"},
        "the search keeps the blocks that match, whatever the case");
    view.SetBlockSearch("memory");
    Check(view.OfferedBlocks().size() == 1 && view.OfferedBlocks()[0].blocks.size() == 1, "the search also matches a family");
    view.SetBlockSearch("");
    view.SetCategoryCollapsed("Sets", true);
    imgui.Frame(view);
    Check(view.OfferedBlocks()[3].collapsed && view.OfferCenter("Masked pool").x == 0.F && view.OfferCenter("MLP").x > 0.F,
        "a folded family draws none of its blocks");
    view.ShowNetwork(Network::Observers);
    Check(view.OfferedBlocks()[0].blocks == std::vector<std::string>{"Input"} && view.OfferedBlocks().size() == 2,
        "the observers are offered inputs and custom blocks only");
    view.ShowNetwork(Network::Actor);
    Settle(imgui, view);

    // Dragged from the panel and dropped on the empty canvas: added there.
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const source = view.OfferCenter("MLP");
    ImVec2 const target(view.CanvasOrigin().x + 200.F, view.CanvasOrigin().y + 420.F);
    io.AddMousePosEvent(source.x, source.y);
    imgui.Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    imgui.Frame(view);
    for (int step = 1; step <= 6; ++step)
    {
        float const share = static_cast<float>(step) / 6.F;
        io.AddMousePosEvent(source.x + (target.x - source.x) * share, source.y + (target.y - source.y) * share);
        imgui.Frame(view);
    }
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    imgui.Frame(view);
    imgui.Frame(view);
    Check(NodeCount(view) == 4 && WireCount(view) == 2, "a block dragged from the panel onto the canvas is added");
    Check(view.UnsavedChangesText() == "added MLP", "the addition is noted: " + view.UnsavedChangesText());
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == before, "one undo removes the block added");
    Settle(imgui, view);

    // Dropped on a wire: inserted between the two blocks the wire joins.
    std::string const inserted = view.DropBlock("MLP", view.WireMiddle(1));
    Check(NodeCount(view) == 4 && WireCount(view) == 3 && Wired(view, "dense_1", inserted) && Wired(view, inserted, "dense_2")
            && !Wired(view, "dense_1", "dense_2"),
        "a block dropped on a wire is inserted between its two blocks");
    Check(view.UnsavedChangesText() == "inserted MLP between dense_1 and dense_2", "the insertion is noted: " + view.UnsavedChangesText());
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == before, "one undo takes the block out and puts the wire back");
    imgui.Chord(view, ImGuiKey_Y);
    Check(NodeCount(view) == 4 && WireCount(view) == 3, "one redo inserts it again");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);

    // A block without output cannot sit on a wire: it is added beside it.
    std::string const head = view.DropBlock("Gaussian head", view.WireMiddle(1));
    Check(!head.empty() && NodeCount(view) == 4 && WireCount(view) == 2 && Wired(view, "dense_1", "dense_2"),
        "a head dropped on a wire is added without cutting the wire");
    Check(view.DropBlock("No such block", ImVec2(10.F, 10.F)).empty(), "a block the panel does not offer is not added");
    view.SetReadOnly("compiled into its program");
    Check(view.DropBlock("MLP", ImVec2(10.F, 10.F)).empty() && NodeCount(view) == 4, "a read-only network takes no block");
}

/**
 * @brief The panel on the right shows one thing at a time: a double-click on a block puts its
 *        settings in place of the Blocks; Back and Escape return page by page, the Blocks as
 *        they were left; a block removed meanwhile is skipped; x closes the panel.
 */
void NavigatesThePanel(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    using Panel = studio::GraphEditorView::Panel;
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().addBlock);
    view.SetBlockSearch("conv");
    view.SetCategoryCollapsed("Convolution", true);
    Settle(imgui, view);
    Check(view.BackLabel().empty(), "the Blocks opened first have nothing to go back to");

    DoubleClick(imgui, view, view.NodeCenter("dense_1"));
    Check(view.ShownPanel() == Panel::Settings && view.SettingsNode() == "dense_1",
        "a double-click on a block shows its settings in place of the Blocks");
    Check(view.BackLabel() == "Blocks", "Back then returns to the Blocks");
    Check(imgui.FrameText(view).find("Remove block") != std::string::npos, "the settings of the block are drawn");
    DoubleClick(imgui, view, view.NodeCenter("dense_2"));
    Check(view.SettingsNode() == "dense_2" && view.BackLabel() == "dense_1", "a second block is one more page: Back names the first");
    DoubleClick(imgui, view, view.NodeCenter("dense_2"));
    Check(view.BackLabel() == "dense_1", "the block already shown is not a new page");

    Click(imgui, view, view.LastHotspots().back);
    Check(view.SettingsNode() == "dense_1" && view.BackLabel() == "Blocks", "Back returns to the settings of the first block");
    imgui.Press(view, ImGuiKey_Escape);
    Check(view.ShownPanel() == Panel::Blocks && view.BackLabel().empty(), "Escape does as Back: the Blocks are shown again");
    std::vector<studio::GraphEditorView::OfferedCategory> const families = view.OfferedBlocks();
    Check(families.size() == 1 && families[0].title == "Convolution", "the Blocks come back with their search");
    view.SetBlockSearch("");
    Check(view.OfferedBlocks()[4].collapsed, "and with their folded families");

    // A block of the history that was removed is skipped.
    view.OpenSettings("dense_1");
    view.OpenSettings("dense_2");
    view.SelectNode("dense_1");
    view.RemoveSelection();
    imgui.Frame(view);
    Check(view.SettingsNode() == "dense_2" && view.BackLabel() == "Blocks", "Back skips a block removed meanwhile");
    // The block shown is removed: the panel goes back by itself.
    view.SelectNode("dense_2");
    view.RemoveSelection();
    imgui.Frame(view);
    Check(view.ShownPanel() == Panel::Blocks, "when the block shown is removed the panel returns to the page before");

    view.OpenSettings("input_1");
    imgui.Frame(view);
    Click(imgui, view, view.LastHotspots().close);
    Check(view.ShownPanel() == Panel::None, "x closes the panel, whatever it shows");
    view.OpenSettings("input_1");
    Check(view.BackLabel().empty(), "settings opened on a closed panel have no Back");
    imgui.Press(view, ImGuiKey_Escape);
    Check(view.ShownPanel() == Panel::None, "Escape then closes the panel");
    view.OpenSettings("no_such_block");
    Check(view.ShownPanel() == Panel::None, "a block that does not exist has no settings to show");
}

/** @brief What is to save: counted and said under the graph, written by Ctrl+S, known again after an undo. */
void TracksUnsavedChanges(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_studio_unsaved_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const graphPath = folder / "network.json";
    studio::GraphEditorView view(task, Chain(), {graphPath, {}});
    Settle(imgui, view);
    Check(!view.Dirty() && view.UnsavedChanges().empty(), "a network just opened has nothing to save");
    Check(imgui.FrameText(view).find("unsaved") == std::string::npos, "and the status line does not speak of saving");

    view.DropBlock("GRU (memory)", ImVec2(200.F, 400.F));
    view.DropBlock("MLP", ImVec2(500.F, 400.F));
    Check(view.Dirty() && view.UnsavedChanges().size() == 2 && view.UnsavedChangesText() == "added GRU (memory), added MLP",
        "each change is listed in plain words: " + view.UnsavedChangesText());
    Check(imgui.FrameText(view).find("2 unsaved changes.") != std::string::npos, "the status line counts the unsaved changes");
    imgui.Chord(view, ImGuiKey_S);
    Check(!view.Dirty() && view.UnsavedChanges().empty() && std::filesystem::exists(graphPath), "Ctrl+S saves and clears the list");
    Check(ReadFile(graphPath).find("gru_1") != std::string::npos, "the file holds the blocks added");

    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Dirty() && view.UnsavedChangesText() == "undid a saved change", "undoing past the save is a change to save");
    imgui.Chord(view, ImGuiKey_Y);
    Check(!view.Dirty() && view.UnsavedChanges().empty(), "redoing it leaves nothing to save");
    std::filesystem::remove_all(folder);
}

void Saves(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_studio_view_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const graphPath = folder / "graph_blocks.json";
    std::string const original = ReadFile(PPOKIT_BLUE_GRAPH_BLOCKS);
    auto document = editor::GraphDocument::Open(original);
    studio::GraphEditorView view(task, std::move(document), {graphPath, {}});
    imgui.Frame(view);
    imgui.Chord(view, ImGuiKey_S);
    Check(std::filesystem::exists(graphPath) && std::filesystem::exists(folder / "graph_blocks.layout.json"),
        "Ctrl+S writes the graph and its layout");
    Check(!view.Dirty(), "saving clears the dirty flag");
    auto const reopened = editor::GraphDocument::Open(ReadFile(graphPath), ReadFile(folder / "graph_blocks.layout.json"));
    Check(reopened.GraphJson() == view.Document().GraphJson(), "the saved graph reopens identical");
    Check(reopened.Validate(task).valid, "the saved graph is valid");
    std::filesystem::remove_all(folder);
}

} // namespace

#ifdef PPOKIT_TEST_COMPONENTS
/** @brief A graph with a component: its node, its settings in the inspector, the library in the palette. */
void DrawsComponents(HeadlessImGui& imgui)
{
    auto const task = schema::LoadTaskSchema(PPOKIT_CORRIDOR_TASK);
    std::string const graph = R"({ "schema": "ppokit.graph/2", "components": ["ppokit_test_components"],
      "actor": { "nodes": { "state": { "type": "input", "from": "observation.state" },
                            "scaled": { "type": "component:scale@1", "config": { "initial": 2 } },
                            "trunk": { "type": "mlp", "layers": 1, "width": 8, "activation": "tanh" },
                            "policy": { "type": "gaussian_head" } },
                 "edges": [ ["state", "scaled"], ["scaled", "trunk"], ["trunk", "policy"] ] },
      "critic": { "nodes": { "state": { "type": "input", "from": "observation.state" },
                             "value": { "type": "value" } },
                  "edges": [ ["state", "value"] ] } })";
    auto document = editor::GraphDocument::Open(graph);
    document.SetDirectory(std::filesystem::path(PPOKIT_TEST_COMPONENTS).parent_path());
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings("scaled");
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(view.LastValidation().valid, "a graph with a component is drawn valid: " + view.LastValidation().message);
    Check(!view.Dirty(), "drawing a component node does not modify the graph");
}
#endif

int main()
{
    try
    {
        HeadlessImGui imgui;
        auto const blue = schema::LoadTaskSchema(PPOKIT_BLUE_TASK);
        DrawsTheBlueGraph(imgui, blue);
        ZoomsAndFits(imgui, blue);
        PlacesWithoutOverlap();
        DrawsErrors(imgui, blue);
        DrawsConvolution(imgui, blue);
        DrawsGridConvolution(imgui, blue);
        TypesConvolutionCounts(imgui, blue);
        TypesTheGridOfAConvolution(imgui, blue);
        DrawsNumberSettings(imgui, blue);
        TypesLayerCounts(imgui, blue);
        TypesRealSettings(imgui, blue);
        DrawsAndTypesMemory(imgui, blue);
        KeyboardUndoRedo(imgui, blue);
        RemovesBlocksAndWires(imgui, blue);
        AddsBlocksFromThePanel(imgui, blue);
        NavigatesThePanel(imgui, blue);
        TracksUnsavedChanges(imgui, blue);
        Saves(imgui, blue);
#ifdef PPOKIT_TEST_COMPONENTS
        DrawsComponents(imgui);
#endif
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " editor view check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio editor view tests passed\n";
    return 0;
}
