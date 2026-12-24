#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Packs the Linux Release runtime of Cloudbreak into one archive, for the CI workflow
# (.github/workflows/cloudbreak-training.yml) and, with the same result, for a Linux shell.
#
# The archive keeps the repository's paths, so that, unpacked anywhere, the commands of the
# repository work from its root with their default settings:
#   LD_LIBRARY_PATH=lib tools/cloudbreak/train_segment.sh
#   LD_LIBRARY_PATH=lib build/release/_deps/ppostudio_source-build/ppokit-run eval --project ...
#   (build/release/_deps/ppostudio-src/bin/ppokit-run with the PPOStudio binary package)
#
# It holds ppokit-run and its libraries, the two projects with their environment libraries and
# their versioned checkpoints (the trained pilot included), the audit tools, the scripts of
# tools/cloudbreak, and in lib/ the C++ runtime libraries the programs were linked with (a
# machine with an older compiler runs them through LD_LIBRARY_PATH; the C library is the
# machine's).
#
# Usage: package_runtime.sh ARCHIVE.tar.gz   (from the root of the repository, after the
# Release build and `cmake --install build/release --component projects`)
set -euo pipefail

archive="${1:?usage: package_runtime.sh ARCHIVE.tar.gz}"
# ppokit-run and the network library: built from the PPOStudio sources (the default), else
# taken from the installed PPOStudio package.
if [ -x build/release/_deps/ppostudio_source-build/ppokit-run ]; then
  readonly PROGRAMS=(build/release/_deps/ppostudio_source-build/ppokit-run
    build/release/_deps/ppostudio_source-build/ppokit_graph_network.so)
else
  readonly PROGRAMS=(build/release/_deps/ppostudio-src/bin)
fi
readonly RUN="${PROGRAMS[0]%/ppokit-run}/ppokit-run"
readonly AUDITS=(cloudbreak_reward_audit cloudbreak_pilot_audit cloudbreak_start_audit)
readonly CXX_LIBRARIES=(libstdc++.so.6 libgcc_s.so.1)

[ -x "$RUN" ] || { echo "package_runtime.sh: $RUN is missing (build Release first)" >&2; exit 1; }

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT

# The C++ runtime libraries, as the loader resolves them for ppokit-run.
mkdir -p "$stage/lib"
for library in "${CXX_LIBRARIES[@]}"; do
  resolved="$(ldd "$RUN" | awk -v name="$library" '$1 == name { print $3 }')"
  [ -n "$resolved" ] || { echo "package_runtime.sh: $library is not a dependency of $RUN" >&2; exit 1; }
  cp -L "$resolved" "$stage/lib/$library"
done

paths=(
  "${PROGRAMS[@]}"
  build/release/resources/Cloudbreak
  Examples/Cloudbreak/projects/Cloudbreak
  Examples/Cloudbreak/projects/CloudbreakPilot
  tools/cloudbreak
)
for audit in "${AUDITS[@]}"; do
  paths+=("build/release/Examples/Cloudbreak/$audit")
done
for path in "${paths[@]}"; do
  [ -e "$path" ] || { echo "package_runtime.sh: $path is missing" >&2; exit 1; }
done

tar -czf "$archive" "${paths[@]}" -C "$stage" lib
echo "$archive: $(du -h "$archive" | cut -f1), $(tar -tzf "$archive" | wc -l) entries"
