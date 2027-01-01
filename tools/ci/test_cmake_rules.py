# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""The CMakeLists.txt keep the rules of AGENTS.md ("CMake: one CMakeLists.txt per folder")."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOPS = ("cmake", "Framework", "Examples", "tests", "tools")
SOURCES = (".c", ".cpp")
# The files of one library may be sorted in these subfolders, which then have no CMakeLists.txt.
PARTS = ("src", "data")
# Commands that change every target declared after them. What is for the whole build is in cmake/, nowhere else.
FOR_ALL = {"include_directories", "link_libraries", "link_directories", "add_definitions", "add_compile_definitions",
           "add_compile_options", "add_link_options"}
SETTINGS = re.compile(r"CMAKE_(C|CXX)_(STANDARD\w*|EXTENSIONS|FLAGS\w*)|CMAKE_(RUNTIME|LIBRARY|ARCHIVE)_OUTPUT_DIRECTORY"
                      r"|CMAKE_POSITION_INDEPENDENT_CODE|BUILD_SHARED_LIBS")
DIRECTORY_OPTIONS = {"COMPILE_OPTIONS", "COMPILE_DEFINITIONS", "INCLUDE_DIRECTORIES", "LINK_LIBRARIES", "LINK_OPTIONS"}


def commands(text: str):
    """The commands of a CMake file, without its comments: (name in lower case, arguments)."""
    text = re.sub(r'("(?:\\.|[^"\\])*")|#[^\n]*', lambda found: found.group(1) or "", text)
    start = 0
    while found := re.compile(r"\b([A-Za-z_]\w*)\s*\(").search(text, start):
        depth, end, quoted = 1, found.end(), False
        while depth and end < len(text):
            if text[end] == '"' and text[end - 1] != "\\":
                quoted = not quoted
            elif not quoted:
                depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        words = re.findall(r'"(?:\\.|[^"\\])*"|[^\s"]+', text[found.end():end - 1])
        yield found.group(1).lower(), [word.strip('"') for word in words]
        start = end


def own_source(word: str) -> bool:
    """Whether a source named in a CMakeLists.txt belongs to its folder."""
    folder, _, _ = word.rpartition("/")
    return folder in ("", *PARTS)


def problems(path: str, text: str, sources=(), aliases=None):
    """What `path`, relative to the repository, does against the rules. `sources`: the C and C++ files that it must
    build, relative to its folder. `aliases`: the namespaced name of each library."""
    aliases = aliases or {}
    shared = path.startswith("cmake/")
    named = set()
    for command, words in commands(text):
        if not shared:
            if command in FOR_ALL:
                yield f"{path}: {command} changes every target that follows: use target_*"
            if command == "set" and words and SETTINGS.fullmatch(words[0]):
                yield f"{path}: {words[0]} is for the whole build: cmake/CompilerOptions.cmake, or a property of the target"
            if command in ("string", "list") and any(SETTINGS.fullmatch(word) for word in words[1:]):
                yield f"{path}: {command} changes the flags of the whole build: use target_compile_options"
            if command in ("set_property", "set_directory_properties") and DIRECTORY_OPTIONS & set(words) \
                    and (command != "set_property" or words[0] == "DIRECTORY"):
                yield f"{path}: {command} changes every target of the folder: set the option on the target"
            if command == "add_test":
                yield f"{path}: declare a test with ppo_add_test or ppo_add_command_test"
            if command == "file" and words and words[0].startswith("GLOB"):
                yield f"{path}: file({words[0]}): name each file, or a new one is not built"
            if command in ("ppo_add_test", "ppo_add_command_test") and "tests" not in path.split("/"):
                yield f"{path}: a test is in the tests folder of what it tests"
            if command == "add_library" and len(words) > 1 and words[1] != "ALIAS" and words[0] not in aliases:
                yield f"{path}: {words[0]} has no namespaced name: add_library(<Example>::<Name> ALIAS {words[0]})"
        if command == "target_link_libraries":
            for word in words[1:]:
                if word in aliases:
                    yield f"{path}: link {aliases[word]}, not {word}: a wrong name then stops the configuration"
        if command == "set" and {"CACHE", "FORCE"} <= set(words) and words[0] != "CMAKE_INSTALL_PREFIX":
            yield f"{path}: set({words[0]} ... FORCE) erases the choice of the user"
        if command == "target_include_directories" and any("SOURCE_DIR}/.." in word or word.startswith("..")
                                                           or "{CMAKE_SOURCE_DIR" in word or "{PROJECT_SOURCE_DIR" in word
                                                           for word in words):
            yield f"{path}: the headers of another folder come with its library: link it"
        if command == "fetchcontent_declare" and "GIT_TAG" in words \
                and not re.fullmatch(r"[0-9a-f]{40}", words[words.index("GIT_TAG") + 1]):
            yield f"{path}: {words[0]} is pinned by a tag, which can be moved: give the full commit"
        for word in words:
            if word.endswith(SOURCES) and path.endswith("CMakeLists.txt"):
                if not own_source(word):
                    yield f"{path}: {word} is in another folder: it belongs to the CMakeLists.txt of that folder"
                if command not in ("set_source_files_properties", "set_property"):
                    named.add(word)
    for name in sorted(set(sources) - named):
        yield f"{path}: {name} is in the folder and is not built"


def repository_files() -> dict[str, Path]:
    files = [ROOT / "CMakeLists.txt"] + [file for top in TOPS for file in sorted((ROOT / top).rglob("*"))
                                         if file.suffix in (".txt", ".cmake", *SOURCES) and file.is_file()]
    return {file.relative_to(ROOT).as_posix(): file for file in files}


class CMakeRulesTests(unittest.TestCase):
    def test_the_repository_keeps_the_rules(self) -> None:
        files = repository_files()
        lists = {name for name in files if name.rpartition("/")[2] == "CMakeLists.txt"}
        found, folders = [], {}
        for name in files:
            if name.endswith(SOURCES):
                folder, _, file = name.rpartition("/")
                parent, _, part = folder.rpartition("/")
                if part in PARTS and f"{folder}/CMakeLists.txt" not in lists:
                    folder, file = parent, f"{part}/{file}"
                folders.setdefault(folder, []).append(file)
        found += [f"{folder}: no CMakeLists.txt builds {', '.join(sources)}" for folder, sources in folders.items()
                  if f"{folder}/CMakeLists.txt" not in lists]
        aliases = {words[2]: words[0] for name in lists for command, words in commands(files[name].read_text(encoding="utf-8"))
                   if command == "add_library" and words[1:2] == ["ALIAS"]}
        for name, file in files.items():
            if name in lists or name.startswith("cmake/"):
                sources = folders.get(name.rpartition("/")[0], ()) if name in lists else ()
                found += problems(name, file.read_text(encoding="utf-8"), sources, aliases)
        self.assertEqual(found, [], "\n" + "\n".join(found))
        self.assertGreater(len(lists), 50)

    def test_what_is_against_the_rules_is_found(self) -> None:
        aliases = {"GameRules": "Game::Rules"}
        for text, sources in (
                ("include_directories(a)", ()), ("add_compile_options(-O3)", ()), ("set(CMAKE_CXX_STANDARD 20)", ()),
                ('string(APPEND CMAKE_CXX_FLAGS " -O3")', ()), ('set(X ON CACHE BOOL "" FORCE)', ()),
                ("set_property(DIRECTORY APPEND PROPERTY COMPILE_OPTIONS -O3)", ()), ('file(GLOB files "*.cpp")', ()),
                ("target_include_directories(a PRIVATE ../other)", ()),
                ('target_include_directories(a PRIVATE "${CMAKE_SOURCE_DIR}/Examples/Shared/World2D/data")', ()),
                ("add_test(NAME a COMMAND a)", ()), ("ppo_add_test(a SOURCES a.cpp)", ("a.cpp",)),
                ("target_link_libraries(a PRIVATE GameRules)", ()), ("add_library(Alone STATIC a.cpp)", ("a.cpp",)),
                ("add_library(GameRules STATIC RL/a.cpp)", ("RL/a.cpp",)),
                ("add_library(GameRules STATIC a.cpp)", ("a.cpp", "b.cpp")),
                ("# b.cpp\nadd_library(GameRules STATIC a.cpp)", ("a.cpp", "b.cpp")),
                ("FetchContent_Declare(entt GIT_TAG v3.16.0)", ())):
            with self.subTest(text=text):
                self.assertTrue(list(problems("Examples/Game/CMakeLists.txt", text, sources, aliases)))

    def test_what_is_allowed_is_accepted(self) -> None:
        aliases = {"GameRules": "Game::Rules"}
        for text, sources in (
                ("# include_directories(a)\nadd_library(GameRules STATIC a.cpp src/b.cpp)", ("a.cpp", "src/b.cpp")),
                ('target_include_directories(a PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/data")', ()),
                ("target_link_libraries(GameRules PUBLIC Game::Rules)", ()), ('set(X ON CACHE BOOL "what it does")', ())):
            with self.subTest(text=text):
                self.assertEqual(list(problems("Examples/Game/CMakeLists.txt", text, sources, aliases)), [])


if __name__ == "__main__":
    unittest.main()
