/**
 * @file PPOKit/studio/view_layout.hpp
 * @brief The parts every view of the studio is made of: one reading column, a header that
 *        says what the view is for, flat sections, settings with their explanation and their
 *        state, a status line in plain words, and sentences with blanks to fill in.
 * @details A view reads from top to bottom in one column: no panel inside a panel. The parts
 * only draw; the view that calls them owns the values. Needs a current ImGui context.
 *
 * @code
 * BeginViewColumn("training");
 * if (auto const action = ViewHeader("Training", "How PPO learns.", {{"Save", "Writes training.json."}}))
 * {
 *     Save();
 * }
 * StatusLine(editor::Health::Good, "These values work together.", "32 learning steps per update.");
 * SectionHeader("Main settings");
 * if (BeginSettings("main"))
 * {
 *     SettingLabel("Learning rate", "Size of each learning step.");
 *     ImGui::InputDouble("##learning-rate", &learningRate);
 *     if (SettingState(SettingMark::Changed, "default 3e-4")) { learningRate = 3e-4; }
 *     EndSettings();
 * }
 * EndViewColumn();
 * @endcode
 */
#pragma once

#include "ppokit/editor/run_health.hpp"

#include <imgui.h>

#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>

namespace ppokit::studio {

/** @brief Widest reading column of a view, in pixels at the studio font size. */
inline constexpr float ViewColumnWidth = 920.F;

/**
 * @brief Opens the reading column of a view: left-aligned, at most ViewColumnWidth wide.
 * @param id ImGui identifier of the column.
 * @return What ImGui::BeginChild returned; EndViewColumn must be called in every case.
 */
bool BeginViewColumn(char const* id);

/** @brief Closes the column opened by BeginViewColumn. */
void EndViewColumn();

/** @brief One action of a view header (Save, Revert, Evaluate now...). */
struct ViewAction final
{
    /** @brief Visible text, also the ImGui identifier. */
    char const* label = "";
    /** @brief Explanation on hover, or nullptr. */
    char const* tooltip = nullptr;
    /** @brief False draws the action dimmed and ignores clicks. */
    bool enabled = true;
    /** @brief True outlines the action in the accent: the one that keeps the work (Save). */
    bool emphasized = false;
};

/**
 * @brief Header of a view: its title, one sentence that says what the view is for, and its
 *        actions on the right of the title (under it when the window is narrow).
 * @param title Name of the view.
 * @param purpose One sentence, or nullptr.
 * @param actions At most three actions, in reading order.
 * @param note Short muted text before the actions ("3 unsaved changes"), or nullptr.
 * @return Position in `actions` of the action clicked in this frame, if any.
 */
std::optional<std::size_t> ViewHeader(char const* title, char const* purpose,
    std::initializer_list<ViewAction> actions = {}, char const* note = nullptr);

/**
 * @brief Starts a flat section: its title, a short muted subtitle on the same line, then a
 *        thin line. The content follows directly: a section is not a box.
 * @param title Name of the section.
 * @param subtitle Short precision, or nullptr.
 */
/**
 * @brief Where the header drawn last put one of its actions: the tests click there.
 * @param index Position of the action in the list given to ViewHeader.
 * @return The middle of its button, in screen coordinates; (0, 0) for an action it did not have.
 */
ImVec2 ViewActionCenter(std::size_t index);

void SectionHeader(char const* title, char const* subtitle = nullptr);

/** @brief A problem in plain words, as a status line shows it. */
struct ViewProblem final
{
    /** @brief What is wrong, as a short sentence ("training.json cannot be read."); empty for no problem. */
    std::string summary;
    /** @brief The reason, where it is, or what to do about it. */
    std::string detail;

    /** @brief True when there is a problem. */
    bool Any() const noexcept { return !summary.empty(); }
    /** @brief The summary and the detail as one text, for a tooltip. */
    std::string Text() const { return detail.empty() ? summary : summary + " " + detail; }
};

/**
 * @brief A state in plain words: a colored dot, a sentence that says how things are and, in
 *        muted text, what to do or the detail.
 * @param health Color of the dot: green when fine, amber when something is to look at.
 * @param sentence What the state is ("Ready to train.").
 * @param detail What to do about it or what it rests on, or nullptr.
 */
void StatusLine(editor::Health health, char const* sentence, char const* detail = nullptr);

/**
 * @brief Opens a list of settings: one row each, with the explanation on the left, the value
 *        in the middle and the state on the right.
 * @param id ImGui identifier of the list.
 * @return False when the list is clipped: draw nothing and do not call EndSettings.
 */
bool BeginSettings(char const* id);

/** @brief Closes the list opened by BeginSettings. */
void EndSettings();

/**
 * @brief Starts the row of a setting and leaves the cursor where its value is drawn: the next
 *        widget takes the width of the value column.
 * @param label Name of the setting, in plain words.
 * @param explanation One sentence under the name: what the setting does, or nullptr.
 */
void SettingLabel(char const* label, char const* explanation);

/**
 * @brief First half of SettingLabel: starts the row and draws the name of the setting. The
 *        name is then the last item: the caller may give it a tooltip before SettingExplanation.
 * @param label Name of the setting, in plain words.
 * @param flagged True draws the name in amber: a remark of the view is about this setting.
 */
void BeginSettingRow(char const* label, bool flagged = false);

/**
 * @brief Second half of SettingLabel: the sentence under the name, then the cursor where the
 *        value is drawn (the next widget takes the width of the value column).
 * @param explanation One sentence: what the setting does, or nullptr.
 */
void SettingExplanation(char const* explanation);

/** @brief Unit of the value just drawn ("steps", "s"), on the same line. */
void SettingUnit(char const* unit);

/** @brief Whether a setting holds its default value. */
enum class SettingMark
{
    /** @brief No default to compare with: only the note is shown. */
    None,
    /** @brief The value is the default one. */
    Default,
    /** @brief The value was changed: the row offers to reset it. */
    Changed,
};

/**
 * @brief Ends the row of a setting with its state: "default", or "changed" followed by a
 *        Reset link, or a useful comparison.
 * @param mark Whether the value is the default one.
 * @param note Text shown in place of "default" or "changed" ("default 0.99", "this PC has
 *        16 threads"), or nullptr.
 * @return True when Reset was clicked: the caller puts the default value back.
 */
bool SettingState(SettingMark mark, char const* note = nullptr);

/**
 * @brief The link that shows or hides the settings rarely needed. Hidden, a monospace
 *        summary of their values follows the link.
 * @param count Number of settings behind the link.
 * @param shown Whether they are shown; toggled by a click.
 * @param summary Their values on one line ("lambda 0.98 · epochs 4"), or nullptr.
 * @return `shown` after the click, if any.
 */
bool AdvancedSettingsLink(std::size_t count, bool& shown, char const* summary = nullptr);

/**
 * @brief A thin horizontal bar filled from the left: a share or a progress.
 * @param fraction Filled share, from 0 to 1 (clamped).
 * @param width Width of the bar, in pixels.
 */
void ThinBar(float fraction, float width);

/**
 * @brief A thin horizontal bar with one part filled: where a range sits within its limits.
 * @param from Start of the filled part, from 0 to 1 (clamped).
 * @param to End of the filled part, from 0 to 1 (clamped); a part too short to see is drawn as a tick.
 * @param width Width of the bar, in pixels.
 */
void RangeBar(float from, float to, float width);

/**
 * @brief A sentence with blanks to fill in: words and small fields on one line, wrapped at
 *        the width of the column. Reads better than a form for a rule.
 * @details
 * @code
 * FillInSentence rule;
 * rule.Text("Move to the next stage when success reaches");
 * rule.Number("##threshold", threshold, "%.0f %%", 5.F);
 * rule.Text("over the last");
 * rule.Whole("##window", window, 4.F);
 * rule.Text("episodes.");
 * @endcode
 */
class FillInSentence final
{
public:
    /** @brief Words of the sentence; they wrap one by one. */
    void Text(char const* text);
    /**
     * @brief A blank holding a number.
     * @param id ImGui identifier ("##threshold").
     * @param value Number edited in place.
     * @param format printf format of the number ("%.2f").
     * @param widthInEms Width of the field, in font sizes.
     * @return True when the number changed in this frame.
     */
    bool Number(char const* id, double& value, char const* format, float widthInEms);
    /**
     * @brief A blank holding a whole number.
     * @param id ImGui identifier.
     * @param value Number edited in place.
     * @param widthInEms Width of the field, in font sizes.
     * @return True when the number changed in this frame.
     */
    bool Whole(char const* id, int& value, float widthInEms);
    /**
     * @brief A blank holding one of several choices.
     * @param id ImGui identifier.
     * @param index Position of the current choice in `labels`, edited in place.
     * @param labels The choices.
     * @param count Number of choices.
     * @param widthInEms Width of the selector, in font sizes.
     * @return True when the choice changed in this frame.
     */
    bool Choice(char const* id, int& index, char const* const* labels, int count, float widthInEms);
    /**
     * @brief A box to check, with its label, in the flow of the sentence.
     * @param label Words after the box (also the ImGui identifier).
     * @param value State edited in place.
     * @return True when the state changed in this frame.
     */
    bool Checkbox(char const* label, bool& value);
    /**
     * @brief A small button in the flow of the sentence ("x" to remove a condition).
     * @param label Visible text and "##identifier".
     * @return True when clicked.
     */
    bool Button(char const* label);
    /**
     * @brief A link in the flow of the sentence ("+ condition").
     * @param label Visible text and "##identifier".
     * @return True when clicked.
     */
    bool Link(char const* label);

private:
    /** @brief Puts the next piece after the previous one, or on a new line when it does not fit. */
    void Place(float width);

    bool started_ = false;
};

} // namespace ppokit::studio
