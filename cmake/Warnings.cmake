# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The warnings of the compiler for our own code. Included after the dependencies: an option added to the folder is for
# the targets that are declared after it, so what we fetch keeps its own.
option(PPO_WARNINGS_AS_ERRORS "Stop the build at the first warning of the compiler (the CI on Linux)" OFF)

if (MSVC)
    add_compile_options(/W3)
    if (PPO_WARNINGS_AS_ERRORS)
        add_compile_options(/WX)
    endif()
else()
    # A structure may be given its first members only: C++ sets the others to their own default.
    add_compile_options(-Wall -Wextra -Wno-missing-field-initializers)
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        # Takes a name given to a function that returns a field of a document for the document itself.
        add_compile_options(-Wno-dangling-reference)
    endif()
    if (PPO_WARNINGS_AS_ERRORS)
        add_compile_options(-Werror)
    endif()
endif()
