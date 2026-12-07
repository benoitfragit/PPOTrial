/**
 * @file PPOKit/studio/settings_form.hpp
 * @brief Draws a JSON settings object as a form, the way the Training page shows PPO
 *        parameters: plain values in rows, lists of similar entries in tables, the rest in
 *        titled groups.
 * @details The scenario of an environment, a curriculum and a published state are files whose
 * fields the studio does not know. ppokit::editor::settings_layout decides their layout from
 * the shape of the values; this file draws it and puts an editing widget wherever the owner
 * of the file allows one. Needs a current ImGui context.
 *
 * @code
 * class ScenarioAccess final : public SettingsFormAccess { ... };   // asks the environment
 * ScenarioAccess access(view);
 * DrawSettingsForm(scenario, {}, &access);        // editable where the environment allows
 * DrawSettingsForm(progress, {}, nullptr);        // read-only
 * @endcode
 */
#pragma once

#include "ppokit/editor/settings_layout.hpp"

#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief Who may change a value of a form, and how the change is applied. */
class SettingsFormAccess
{
public:
    virtual ~SettingsFormAccess() = default;
    /**
     * @brief Whether the value at a JSON pointer may be changed now.
     * @param pointer JSON pointer of a number or a switch, from the root of the file.
     */
    virtual bool CanEdit(std::string const& pointer) const = 0;
    /**
     * @brief Applies an edit.
     * @param pointer JSON pointer for which CanEdit returned true.
     * @param value New value, of the JSON type of the old one.
     */
    virtual void Set(std::string const& pointer, editor::SettingsJson value) = 0;
};

/**
 * @brief Draws `value` as a form.
 * @param value An object or an array; a plain value is drawn as one row.
 * @param pointer JSON pointer of `value` from the root of its file: edits and tooltips use it.
 * @param access Editing rights, or nullptr for a read-only form.
 * @param currentRecord Name of a record to mark as the current one in tables (a curriculum
 *        stage), empty for none.
 */
void DrawSettingsForm(editor::SettingsJson const& value, editor::SettingsJson::json_pointer const& pointer,
    SettingsFormAccess* access, std::string const& currentRecord = {});

/** @brief One value of a settings document that may be edited: a number, a switch, or a short list of them. */
struct EditableSetting final
{
    /** @brief JSON pointer of the value in the document ("/mission/maxSeconds"). */
    std::string pointer;
    /** @brief Its name as shown ("Max seconds"). */
    std::string label;
};

/** @brief The editable values of one object of a settings document. */
struct EditableGroup final
{
    /** @brief Name of the object as shown ("Mission"); "General" for the values at the root. */
    std::string title;
    /** @brief Names of the objects that hold it, outermost first ("Training / Curriculum"); empty at the first level. */
    std::string path;
    std::vector<EditableSetting> settings;
};

/** @brief What may be edited in a settings document, laid out for a page of settings. */
struct EditableLayout final
{
    /** @brief The editable values, grouped by the object that holds them, in the order of the file. */
    std::vector<EditableGroup> groups;
    /** @brief Tables of records (stages, gates) that hold editable values: each is drawn as a form of its own. */
    std::vector<EditableSetting> tables;
};

/**
 * @brief Finds what `access` lets a user edit in `document`.
 * @param document A settings document, as read from its file.
 * @param access Says, value by value, what may be edited.
 * @return The editable values grouped by object, and the tables that hold editable values.
 */
EditableLayout LayOutEditable(editor::SettingsJson const& document, SettingsFormAccess const& access);

/**
 * @brief Draws the widget of one editable setting: a field, a switch, or the fields of a short list.
 * @param document The settings document.
 * @param pointer JSON pointer of the setting, as LayOutEditable gave it.
 * @param access Receives the new value.
 */
void DrawEditableSetting(editor::SettingsJson const& document, std::string const& pointer, SettingsFormAccess& access);

} // namespace ppokit::studio
