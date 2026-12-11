#!/usr/bin/env bash
# check-gestalt-package.sh <package dir or .tar.zst> [source tree]
# Release check for the Gestalt engine (2.0.14 on): the engine and its licence are in the package, the package carries no
# Python and no code from the Gestalt authors' repository, and the source tree's Gestalt files are the known set.
# Prints one line per check; exit 1 if any fails.
set -u
pkg=${1:?usage: check-gestalt-package.sh <package dir or .tar.zst> [source tree]}
src=${2:-.}
fail=0
ok()  { echo "ok    $*"; }
bad() { echo "FAIL  $*"; fail=1; }

if [ -f "$pkg" ]; then
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    zstd -dc "$pkg" | tar -xf - -C "$tmp" || { echo "FAIL  cannot unpack $pkg"; exit 1; }
    pkg=$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -1)
fi

case "$(basename "$pkg")" in
    *win*|*macos*) win=1 ;;   # Windows and macOS packages carry no Gestalt engine in the first build
    *)     win=0 ;;
esac

# 1. the engine (not in Windows packages yet: it is POSIX-only)
if [ $win = 1 ]; then
    [ -e "$pkg/alphallama-gestalt.exe" ] || [ -e "$pkg/bin/alphallama-gestalt" ] && bad "package has a Gestalt engine (Linux only for now)" || ok "no Gestalt engine in this package (Linux only for now)"
else
    [ -x "$pkg/bin/alphallama-gestalt" ] && ok "bin/alphallama-gestalt present" || bad "bin/alphallama-gestalt missing"
fi

# 2. licence and notice
[ -f "$pkg/licenses/LICENSE-SEED-Voken" ] && ok "licenses/LICENSE-SEED-Voken present" || bad "licenses/LICENSE-SEED-Voken missing"
grep -q "SEED-Voken" "$pkg/NOTICE" 2>/dev/null && ok "NOTICE names SEED-Voken" || bad "NOTICE does not name SEED-Voken"

# 3. no Python and no authors' code in the package (the internal --ibq-python child is never shipped)
py=$(find "$pkg" -type f \( -name '*.py' -o -name '*.pyc' -o -name '*.ipynb' \) | head -5)
[ -z "$py" ] && ok "no Python files in the package" || bad "Python files in the package: $py"
hits=$(grep -rlaiE "GeWu-Lab/Gestalt|github\.com/GeWu-Lab" "$pkg" 2>/dev/null | head -5)
[ -z "$hits" ] && ok "no reference to the authors' repository in the package" || bad "authors' repository referenced in: $hits"

# 4. the source tree's Gestalt files are the known set (a new file needs a provenance look before it is added here)
known="CMakeLists.txt LICENSE-SEED-Voken convert_ibq_to_gguf.py gestalt-cli.cpp gestalt-ibq.cpp gestalt-ibq.h gestalt-l1.cpp gestalt-sampler.cpp gestalt-sampler.h gestalt-server.cpp ibq-decode.cpp ibq.cpp ibq.h"
if [ -d "$src/latest/tools/gestalt" ]; then
    have=$(ls "$src/latest/tools/gestalt" | sort | tr '\n' ' ' | sed 's/ $//')
    want=$(echo $known | tr ' ' '\n' | sort | tr '\n' ' ' | sed 's/ $//')
    [ "$have" = "$want" ] && ok "latest/tools/gestalt has the known files" || bad "latest/tools/gestalt differs from the known set: $have"
    for f in "$src"/latest/tools/gestalt/*.cpp "$src"/latest/tools/gestalt/*.h; do
        head -3 "$f" | grep -qE "implemented from the published config|SEED-Voken|IBQ decoder" \
            || bad "$(basename "$f") has no provenance header"
    done
    [ $fail = 0 ] && ok "every Gestalt source file has a provenance header"
else
    echo "skip  source tree checks (no $src/latest/tools/gestalt)"
fi

exit $fail
