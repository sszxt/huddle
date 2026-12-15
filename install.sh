#!/bin/sh
# Install Huddle on this machine:
#
#   curl -fsSL https://raw.githubusercontent.com/sszxt/huddle/main/install.sh | sh
#
# Run it on every Linux PC that should share its GPUs; they find each other on
# the local network. Re-run it to upgrade. Options after `sh -s --` are passed
# to `huddle setup`, e.g. `| sh -s -- --cluster lab`.
#
#   HUDDLE_REF=v0.3.0   install a tag or branch instead of main. Every PC in a
#                       cluster must run the same llama.cpp build, which comes
#                       with Huddle: install the same ref on all of them.
#   Without HUDDLE_REF the latest GitHub release is installed, never main;
#   HUDDLE_REF=main installs unreleased code.
#   HUDDLE_SOURCE=path  install from a local checkout (for testing a change)
#
# Python dependencies are installed at the exact versions in the repository's
# constraints.txt (exported from uv.lock), the versions CI tested, rather than
# whatever is newest on the day.
set -eu

say() { printf '\033[1m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# Everything runs from main, called on the last line: if the download is cut
# off part-way, `sh` sees an unfinished function and runs nothing at all.
main() {
    [ "$(uname -s)" = Linux ] || die "Huddle runs on Linux only"
    case "$(uname -m)" in
        x86_64 | amd64 | aarch64 | arm64) ;;
        *) die "no prebuilt llama.cpp for $(uname -m)" ;;
    esac
    [ "$(id -u)" -ne 0 ] || die "run this as your own user, not root: it asks for sudo when it needs to"
    command -v curl >/dev/null 2>&1 || die "curl is required"

    ref="${HUDDLE_REF:-}"
    if [ -z "$ref" ] && [ -z "${HUDDLE_SOURCE:-}" ]; then
        # Nodes must run the same build to join one cluster, so a plain install
        # takes the latest release, not whatever was merged to main today. A
        # failed lookup stops here: falling back to main would quietly install
        # the code this default exists to avoid.
        api="${HUDDLE_RELEASES_URL:-https://api.github.com/repos/sszxt/huddle/releases/latest}"
        ref="$(curl -fsSL "$api" 2>/dev/null | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)" || ref=""
        case "$ref" in
            "" | *[!A-Za-z0-9._-]*)
                die "could not find the latest Huddle release (GitHub unreachable, rate-limited or no release yet); retry, or choose one with HUDDLE_REF=<tag>, or HUDDLE_REF=main for unreleased code"
                ;;
        esac
        say "installing the latest release, $ref"
    fi
    ref="${ref:-main}"
    source="${HUDDLE_SOURCE:-https://github.com/sszxt/huddle/archive/$ref.tar.gz}"

    # uv brings its own Python, so the system's version does not matter.
    if command -v uv >/dev/null 2>&1; then
        uv="$(command -v uv)"
    elif [ -x "$HOME/.local/bin/uv" ]; then
        uv="$HOME/.local/bin/uv"
    else
        say "installing uv (Python package manager) into ~/.local/bin"
        # Pinned to the directory checked below; uv's installer would otherwise
        # honour XDG_BIN_HOME and land somewhere this script does not look.
        curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh >/dev/null
        uv="$HOME/.local/bin/uv"
        [ -x "$uv" ] || die "uv did not install; see https://docs.astral.sh/uv/"
    fi

    constraints="$(mktemp)"
    trap 'rm -f "$constraints"' EXIT
    if [ -n "${HUDDLE_SOURCE:-}" ] && [ -f "$HUDDLE_SOURCE/constraints.txt" ]; then
        cp "$HUDDLE_SOURCE/constraints.txt" "$constraints"
    elif [ -z "${HUDDLE_SOURCE:-}" ]; then
        # Refs from before constraints.txt existed have none: install those as
        # they always were, with the newest versions pyproject.toml allows.
        if ! curl -fsSL "https://raw.githubusercontent.com/sszxt/huddle/$ref/constraints.txt" \
            -o "$constraints" 2>/dev/null; then
            say "no constraints.txt at $ref; installing the newest compatible dependencies"
            : >"$constraints"
        fi
    fi

    say "installing Huddle from $source"
    if [ -s "$constraints" ]; then
        "$uv" tool install --quiet --python 3.12 --force --reinstall \
            --constraints "$constraints" "$source"
    else
        "$uv" tool install --quiet --python 3.12 --force --reinstall "$source"
    fi
    # Removed here, not only by the trap: exec below replaces this shell, and
    # its EXIT trap with it.
    rm -f "$constraints"
    trap - EXIT
    huddle="$("$uv" tool dir --bin)/huddle"
    [ -x "$huddle" ] || die "huddle was not installed where uv said: $huddle"

    say "setting up this machine"
    # stdin is this script when piped from curl; give setup (and sudo) the terminal.
    if [ -r /dev/tty ] && [ -t 1 ]; then
        exec "$huddle" setup "$@" </dev/tty
    fi
    exec "$huddle" setup "$@"
}

main "$@"
