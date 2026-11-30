/**
 * @file PPOKit/studio/graph_editor_view.hpp
 * @brief ImGui + imnodes view of a block graph: palette, canvas, inspector, live errors.
 * @details The view draws an editor::GraphDocument and turns user gestures into document
 * operations; it owns no network logic. Validation runs after every change with the same
 * parser as training, so the status bar says exactly whether the graph will train.
 *
 * Gestures: click a palette entry to add a block; drag from an output pin to an input pin
 * to wire (the dashed "+" pin of a concatenation adds a port); Ctrl+click a wire to detach
 * it; Delete removes the selection; Ctrl+Z / Ctrl+Y undo and redo; Ctrl+S saves.
 *
 * It needs a current ImGui context and imnodes context, nothing else: the studio window
 * uses raylib, the tests run it headless.
 */
#pragma once

#include "ppokit/editor/graph_document.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

struct ImNodesEditorContext;

namespace ppokit::studio {

/** @brief Files edited by the view. */
struct GraphFiles final
{
    std::filesystem::path graph;
    /** @brief Layout sidecar; LayoutPathFor(graph) by default. */
    std::filesystem::path layout;
};

/** @brief "graph_blocks.json" -> "graph_blocks.layout.json". */
std::filesystem::path LayoutPathFor(std::filesystem::path const& graph);

/**
 * @brief Opens a network file and its layout; a missing network gives an empty document.
 *        Component libraries are found relative to the network file's folder.
 * @throws std::runtime_error when a file exists but cannot be read.
 */
editor::GraphDocument OpenGraphDocument(std::filesystem::path const& graph, std::filesystem::path const& layout);

class GraphEditorView final
{
public:
    /**
     * @param task Task the graph must fit (inputs and heads).
     * @param document Graph to edit.
     * @param files Where Save writes; an empty graph path disables saving.
     */
    GraphEditorView(schema::TaskSchema task, editor::GraphDocument document, GraphFiles files);
    ~GraphEditorView();
    GraphEditorView(GraphEditorView const&) = delete;
    GraphEditorView& operator=(GraphEditorView const&) = delete;

    /** @brief Draws the whole editor in the current ImGui window and applies the user's edits. */
    void Draw();

    /** @brief Writes graph.json and its layout atomically; returns false and reports on failure. */
    bool Save();

    bool Dirty() const noexcept { return dirty_; }
    /** @brief Shows the actor or the critic. */
    void ShowNetwork(editor::Network network) noexcept { network_ = network; }

    /**
     * @brief The project's components/ folder: its libraries are offered in the palette, and
     *        "Add a DLL..." copies a chosen library there.
     */
    void SetComponentFolder(std::filesystem::path folder);

    /**
     * @brief Shows the network without letting it change (a network compiled into its program).
     * @param reason Shown in place of the palette, e.g. "FlightControl3D compiles this network".
     */
    void SetReadOnly(std::string reason) { readOnlyReason_ = std::move(reason); }
    /** @brief Temporarily allows or blocks graph changes while a run owns the configuration. */
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }
    /** @brief The network cannot be changed here, permanently or during an active run. */
    bool ReadOnly() const noexcept { return !readOnlyReason_.empty() || !editingAllowed_; }

    /** @brief Zoom of the network shown (1 = 100 %). */
    float Zoom() const noexcept;
    /**
     * @brief Scales the canvas by `factor` (clamped to 30 %..250 %) around `pivot`, a point of
     *        the canvas in pixels that stays in place. Positions are saved at 100 %.
     */
    void ZoomCanvas(float factor, ImVec2 pivot);
    /**
     * @brief Zooms and pans so that the whole network fits the canvas (at most 100 %).
     * @details Needs one drawn frame to know the node sizes; before that, the fit is done
     *          at the next frame. Each network is fitted once when it is first shown.
     */
    void FitCanvas();
    editor::GraphDocument const& Document() const noexcept { return document_; }
    editor::Validation const& LastValidation() const noexcept { return validation_; }
    editor::Network CurrentNetwork() const noexcept { return network_; }
    void SelectNetwork(editor::Network network) noexcept { network_ = network; }
    /** @brief Shows a node in the inspector, as a click on it would. */
    void SelectNode(std::string name) { selected_ = std::move(name); }

private:
    /** @brief imnodes identifiers of the nodes and pins drawn this frame. */
    struct PinMap final
    {
        struct Input final
        {
            std::size_t node = 0;
            std::string port;
        };
        std::vector<Input> inputs;
    };

    void DrawToolbar();
    /** @brief Name, output shape, settings and removal of the selected node. */
    void DrawNodeEditing(editor::EditorNode const& node);
    /** @brief Zoom out, zoom percentage (back to 100 %), zoom in, fit. */
    void DrawZoomControls();
    void DrawPalette();
    void DrawCanvas();
    /** @brief Where a block added from the palette appears, at 100 %. */
    editor::Position NewNodePosition() const;
    void DrawNode(std::size_t index);
    void DrawInspector();
    void DrawParameters(editor::EditorNode const& node);
    /** @brief Activation of a layer (dense, mlp, entity encoder, convolution). */
    void DrawActivation(editor::EditorNode const& node);
    /** @brief Step buttons of a whole-number field (click, Ctrl + click) and the largest value it applies. */
    struct CountRange final
    {
        int step;
        int fastStep;
        int maximum;
    };
    /**
     * @brief A whole-number setting, at least 1, with its step buttons. What is typed is held
     *        and applied when the field is left (Enter, Tab, a click elsewhere, another node
     *        selected); a step button applies when it is released. Escape gives up.
     * @param node Node shown in the inspector.
     * @param label Name of the field, also used in messages.
     * @param key Parameter of graph.json the field edits.
     * @param fallback Value shown when the parameter is absent from the node.
     * @param range Steps of the buttons and largest value applied.
     * @param help Text of the help mark after the field.
     */
    void DrawWholeNumber(editor::EditorNode const& node, char const* label, char const* key, int fallback,
        CountRange const& range, char const* help);
    /**
     * @brief A size of a convolution: a whole-number setting from 1 to 4096 (DrawWholeNumber).
     * @param node Node shown in the inspector.
     * @param label Name of the field, also used in messages.
     * @param key Parameter of graph.json the field edits.
     * @param fallback Value shown when the parameter is absent from the node.
     * @param help Text of the help mark after the field.
     */
    void DrawCount(editor::EditorNode const& node, char const* label, char const* key, int fallback, char const* help);
    /**
     * @brief A bound of the state log-std of a Gaussian head, held and applied as the other
     *        number fields (Enter, Tab, a click elsewhere, another node selected; Escape gives up).
     * @param node Gaussian head shown in the inspector.
     * @param label Name of the field.
     * @param key Parameter of graph.json the field edits.
     * @param fallback Bound shown when the parameter is absent from the node.
     */
    void DrawLogStdBound(editor::EditorNode const& node, char const* label, char const* key, float fallback);
    /**
     * @brief The value being typed in the number field `key` of `node`.
     * @return Null when that field is not being edited: it then shows the value of the node.
     */
    nlohmann::ordered_json const* HeldNumber(editor::EditorNode const& node, char const* key) const;
    /**
     * @brief Opens the identifier scope of a number field of `node`: the same field of another
     *        node, selected while this one is typed in, is another widget and does not take
     *        over the text being edited. Closed by EndNumberField.
     */
    void BeginNumberField(editor::EditorNode const& node);
    /**
     * @brief Holds a value just typed, or stepped, in the number field `key` of `node`: it is
     *        applied when the field is left, not before.
     * @param shown Value of the node, as graph.json holds it.
     * @param value Value typed, as graph.json would hold it.
     * @param refusal Why the value cannot be applied (shown in the status bar); empty when it can.
     */
    void HoldNumber(editor::EditorNode const& node, char const* key, nlohmann::ordered_json shown,
        nlohmann::ordered_json value, std::string refusal);
    /** @brief Applies the held number when the field just drawn was left, and closes its identifier scope. */
    void EndNumberField();
    /**
     * @brief Applies the number held by a number field, if any, as one document change; a
     *        value that cannot be applied is reported in the status bar instead.
     */
    void CommitPendingNumber();
    /**
     * @brief Channels, filters, kernel, stride and padding of a convolution.
     * @param grid True for a Conv 2D: also the height and width of its input grid.
     */
    void DrawConvolution(editor::EditorNode const& node, bool grid);
    /** @brief Historical entity-mask semantics used by Airspace encoders, pools and attention. */
    void DrawMaskParameters(editor::EditorNode const& node, schema::BlockType type);
    /** @brief "Separate keys" of a masked attention: adds or removes its keys port. */
    void DrawAttentionKeys(editor::EditorNode const& node);
    /** @brief Log-std of a Gaussian head: a learned parameter, or a clamped dense layer (state). */
    /** @brief Lists, in plain words, the actions of task.json a head node produces. */
    void DrawHeadActions(schema::BlockType head);
    void DrawLogStd(editor::EditorNode const& node);
    /** @brief Actor block whose parameters a critic layer shares (joint optimizer). */
    void DrawShare(editor::EditorNode const& node);
    void DrawStatus();
    void HandleShortcuts();
    void HandleWiring();
    void HandleDeletion();
    void TrackDrags();
    void UpdateSelection(bool canvasClicked);
    /**
     * @brief Records the extent of the nodes just drawn, for FitCanvas.
     * @param settled False while positions just pushed to imnodes settle: the extent is then unknown.
     */
    void MeasureNodes(bool settled);
    /** @brief Applies a fit that waits for node sizes. */
    void ApplyPendingFit();

    /** @brief Applies a document change: revalidates and marks the canvas for repositioning. */
    void Changed();
    /** @brief Wraps a document operation, reporting std::invalid_argument in the status bar. */
    template<typename Operation>
    void Apply(Operation&& operation);

    std::vector<std::string> InputPortsOf(editor::EditorNode const& node) const;
    /** @brief The component of a "component:<name>@<version>" node, or null when no library provides it. */
    component::ComponentRef const* FindComponent(std::string const& type) const;
    /** @brief Reopens the libraries when the document's list changed (not every frame). */
    void RefreshLibraries();
    void DrawComponentPalette();
    /** @brief Libraries of the components folder not used by the graph yet, with a "Use" button. */
    void DrawProjectLibraries();
    /** @brief Reads the components folder again. */
    void ScanComponentFolder();
    /** @brief Copies `library` into the components folder (unless it is there) and uses it. */
    void UseLibrary(std::filesystem::path const& library);
    void DrawComponentParameters(editor::EditorNode const& node);

    schema::TaskSchema task_;
    editor::GraphDocument document_;
    GraphFiles files_;
    editor::Validation validation_;
    /** @brief Actor, critic and observers each have their own canvas. */
    static constexpr std::size_t NetworkCount = 3;
    editor::Network network_ = editor::Network::Actor;
    std::array<ImNodesEditorContext*, NetworkCount> contexts_{};
    /** @brief Positions must be pushed to imnodes (after open, add, undo...). */
    std::array<bool, NetworkCount> positionsStale_{true, true, true};
    /** @brief Canvas zoom of each network (1 = 100 %). */
    std::array<float, NetworkCount> zoom_{1.F, 1.F, 1.F};
    /** @brief Extent of the drawn nodes, in canvas units at 100 %, from the last frame. */
    struct Extent final
    {
        ImVec2 minimum{};
        ImVec2 maximum{};
        bool known = false;
    };
    std::array<Extent, NetworkCount> extents_{};
    /** @brief A fit waits for the node sizes of the next frame. */
    std::array<bool, NetworkCount> fitPending_{true, true, true};
    /** @brief Frames drawn since positions were last pushed to imnodes. */
    std::array<int, NetworkCount> settledFrames_{};
    /** @brief Size of the canvas in pixels, from the last frame. */
    ImVec2 canvasSize_{};
    /** @brief components/ of the project, and the libraries found there. */
    std::filesystem::path componentFolder_;
    std::vector<std::filesystem::path> componentFiles_;
    std::string componentError_;
    PinMap pins_;
    bool dragging_ = false;
    /** @brief Layout when the left button went down on the canvas, to detect real moves. */
    std::string layoutAtDragStart_;
    std::string selected_;
    std::array<char, 64> renameBuffer_{};
    std::array<char, 256> indicesBuffer_{};
    /** @brief A number typed in the inspector and not applied yet: its field is still being edited. */
    struct PendingNumber final
    {
        editor::Network network = editor::Network::Actor;
        std::string node;
        /** @brief Parameter of graph.json the field edits. */
        std::string key;
        /** @brief Value the field showed before the edit, and the value typed, as graph.json holds them. */
        nlohmann::ordered_json shown;
        nlohmann::ordered_json value;
        /** @brief Why the value typed cannot be applied; empty when it can. */
        std::string refusal;
    };
    std::optional<PendingNumber> pendingNumber_;
    std::string message_;
    /** @brief Why the network cannot be changed; empty when it can. */
    std::string readOnlyReason_;
    bool editingAllowed_ = true;
    bool dirty_ = false;
    std::vector<editor::ComponentLibrary> libraries_;
    std::vector<std::string> librariesFor_;
    std::array<char, 256> libraryBuffer_{};
};

} // namespace ppokit::studio
