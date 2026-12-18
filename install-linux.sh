#!/usr/bin/env bash
# Install Janus on Linux from a downloaded copy of this repository, on a
# computer that has nothing set up yet: it installs the C build tools (through
# the system package manager) and Rust 1.97.1 (through rustup) if they are
# missing, builds Janus, installs it and checks it. Run it from this folder:
#
#   bash install-linux.sh
#
# See --help for options. The build itself is scripts/build/install.sh.

# `sh install-linux.sh` starts dash, which lacks what this script uses.
if [ -z "${BASH_VERSION:-}" ]; then
    command -v bash >/dev/null 2>&1 || {
        echo "install-linux.sh needs bash, which is not installed; install bash and run: bash install-linux.sh" >&2
        exit 2
    }
    exec bash "$0" "$@"
fi

set -Eeuo pipefail
export LC_ALL=C TZ=UTC

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
JANUS_DIR=$SCRIPT_DIR
for needed in rust-toolchain.toml scripts/backend_tier.sh scripts/build/install.sh \
    scripts/build/installer_common.sh; do
    if [[ ! -f $JANUS_DIR/$needed ]]; then
        printf 'install-linux.sh: %s is missing next to this script.\n' "$needed" >&2
        printf 'Download all of Janus from https://github.com/LenniAConrad/janus (Code, then Download ZIP),\n' >&2
        printf 'unzip it, and run install-linux.sh from inside the unzipped folder.\n' >&2
        exit 2
    fi
done
# shellcheck source=scripts/build/installer_common.sh
source "$JANUS_DIR/scripts/build/installer_common.sh"

usage() {
    printf '%s\n' \
        'Usage: bash install-linux.sh [--prefix PATH] [--backend TIER] [--features LIST] [--no-system-packages]' \
        '       bash install-linux.sh --uninstall [--prefix PATH]' \
        '' \
        'Install Janus on this Linux computer, getting whatever is missing first:' \
        'a C compiler and linker and a download tool (through apt, dnf, yum,' \
        'pacman or zypper, which may require sudo) and Rust 1.97.1' \
        '(through the official rustup, into ~/.cargo). It then builds Janus' \
        'and installs it to ~/.local/bin/janus. Nothing else needs installing first,' \
        'and it is safe to run again.' \
        '' \
        'Options:' \
        '  --prefix PATH    Install under PATH instead of ~/.local' \
        '  --backend TIER   auto (default), avx512, avx512-novnni, avx2 or scalar' \
        '  --features LIST  Enable comma-separated cnn, bt4, gpu features' \
        '  --no-system-packages  Require existing build tools and never run the package manager' \
        '  --uninstall      Remove a Janus this installer put under the prefix' \
        '  -h, --help       Show this help'
}

PREFIX=${JANUS_INSTALL_PREFIX:-${HOME:-}/.local}
BACKEND=auto
FEATURES=
UNINSTALL=0
NO_SYSTEM_PACKAGES=0
PREFIX_GIVEN=0
# What to type to run this installer again, and to undo it, in the messages.
RERUN_COMMAND='bash install-linux.sh'
for argument in "$@"; do
    RERUN_COMMAND+=" $(printf '%q' "$argument")"
done
UNINSTALL_COMMAND='bash install-linux.sh --uninstall'
while (($#)); do
    case $1 in
        --features)
            if (($# < 2)) || [[ ! $2 =~ ^(cnn|bt4|gpu)(,(cnn|bt4|gpu))*$ ]]; then
                printf '%s: --features expects a comma-separated list of cnn, bt4, gpu\n' "$0" >&2
                exit 2
            fi
            FEATURES=$2
            shift 2
            ;;
        --prefix | --backend)
            if (($# < 2)) || [[ -z $2 ]]; then
                printf 'install-linux.sh: %s needs a value (see --help)\n' "$1" >&2
                exit 2
            fi
            if [[ $1 == --prefix ]]; then
                PREFIX=$2
                PREFIX_GIVEN=1
                UNINSTALL_COMMAND+=" --prefix $(printf '%q' "$2")"
            else
                case $2 in
                    auto | scalar | avx2 | avx512-novnni | avx512) BACKEND=$2 ;;
                    *)
                        printf 'install-linux.sh: unknown backend: %s (use auto, avx512, avx512-novnni, avx2 or scalar)\n' "$2" >&2
                        exit 2
                        ;;
                esac
            fi
            shift 2
            ;;
        --no-system-packages)
            NO_SYSTEM_PACKAGES=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            printf 'install-linux.sh: unknown option: %s (see --help)\n' "$1" >&2
            exit 2
            ;;
    esac
done
# A prefix from JANUS_INSTALL_PREFIX is named too, so both commands also work
# in a terminal where the variable is not set.
if ((PREFIX_GIVEN == 0)) && [[ -n ${JANUS_INSTALL_PREFIX:-} ]]; then
    RERUN_COMMAND+=" --prefix $(printf '%q' "$PREFIX")"
    UNINSTALL_COMMAND+=" --prefix $(printf '%q' "$PREFIX")"
fi

# Runs a command as root: directly when this is root, else through sudo.
run_privileged() {
    if [[ $EUID -eq 0 ]]; then
        "$@"
    else
        sudo "$@"
    fi
}

# Succeeds when a program can be compiled and linked with the system C compiler,
# which is how Rust links.
c_toolchain_links() {
    command -v cc >/dev/null 2>&1 || return 1
    printf 'int main(void) { return 0; }\n' > "$INSTALLER_WORK/link.c"
    cc "$INSTALLER_WORK/link.c" -o "$INSTALLER_WORK/link" > /dev/null 2>&1
}

has_downloader() {
    command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1
}

# Succeeds when HTTPS has a bundle of certificate authorities to check against.
has_ca_bundle() {
    local file
    for file in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt \
        /etc/ssl/ca-bundle.pem /etc/ssl/cert.pem "${SSL_CERT_FILE:-}" "${CURL_CA_BUNDLE:-}"; do
        [[ -n $file && -s $file ]] && return 0
    done
    return 1
}

# The package manager this system uses, or nothing.
detect_package_manager() {
    local manager
    for manager in apt-get dnf yum pacman zypper; do
        if command -v "$manager" >/dev/null 2>&1; then
            printf '%s' "$manager"
            return 0
        fi
    done
    return 0
}

# What this computer is called, for the messages.
describe_system() {
    local name=Linux
    if [[ -r /etc/os-release ]]; then
        # shellcheck disable=SC1091  # the distribution's own file, not part of Janus
        name=$( . /etc/os-release && printf '%s' "${PRETTY_NAME:-Linux}")
    fi
    printf '%s' "$name"
}

if ((UNINSTALL)); then
    INSTALLER_TOTAL_STEPS=1
    installer_begin 'Janus uninstaller for Linux' "$RERUN_COMMAND"
    installer_step 'Remove Janus'
    installer_doing "removing what the installer put under $PREFIX"
    bash "$JANUS_DIR/scripts/build/install.sh" --uninstall --prefix "$PREFIX" \
        || installer_die 1 "nothing was removed." \
            "Pass the same --prefix you installed with; with the default prefix it is ~/.local."
    installer_ok "removed"
    installer_uninstall_success "$PREFIX"
    exit 0
fi

installer_begin 'Janus installer for Linux' "$RERUN_COMMAND"
if ((NO_SYSTEM_PACKAGES)); then
    printf 'This will check for existing C build tools, install Rust %s if needed,\n' \
        "$(installer_rust_pin "$JANUS_DIR")"
else
    printf 'This will install missing C build tools and Rust %s,\n' \
        "$(installer_rust_pin "$JANUS_DIR")"
fi
printf 'build Janus, and install it to %s/bin/janus.\n' "$PREFIX"

# ---------------------------------------------------------------- 1. computer
installer_step 'Check this computer'
[[ $(uname -s) == Linux ]] \
    || installer_die 2 "this installer is for Linux; this computer runs $(uname -s)." \
        "On a Mac run: bash install-macos.sh" \
        "On Windows double-click install-windows.cmd"
MACHINE=$(uname -m)
case $MACHINE in
    x86_64) HOST=x86_64-unknown-linux-gnu ;;
    aarch64 | arm64) HOST=aarch64-unknown-linux-gnu ;;
    *) installer_die 2 "unsupported processor: $MACHINE." \
        "Janus builds on x86-64 and ARM64 (aarch64) Linux." ;;
esac
[[ ! -f /etc/alpine-release ]] \
    || installer_die 2 "Alpine Linux (musl) is not supported by this installer." \
        "Use a glibc Linux such as Ubuntu, Debian, Fedora, Arch or openSUSE."
[[ -n ${HOME:-} && -d $HOME && -w $HOME ]] \
    || installer_die 2 "HOME is not set to a writable directory, so there is nowhere to install Rust."
PACKAGE_MANAGER=$(detect_package_manager)
installer_ok "$(describe_system), $MACHINE"
if [[ -n $PACKAGE_MANAGER ]]; then
    installer_ok "package manager: $PACKAGE_MANAGER"
else
    installer_note "no supported package manager (apt, dnf, yum, pacman, zypper) was found"
fi
FREE_MB=$(installer_free_mb "$HOME")
if [[ -n $FREE_MB ]]; then
    if ((FREE_MB < 2048)); then
        installer_die 2 "only $FREE_MB MB are free where Rust is installed ($HOME); about 2048 MB are needed." \
            "Free some disk space, then run the same command again."
    fi
    installer_ok "free disk space: $FREE_MB MB"
fi

# ----------------------------------------------------------------- 2. tools
installer_step 'Install build tools'
NEED_COMPILER=0
NEED_DOWNLOADER=0
NEED_CERTIFICATES=0
c_toolchain_links || NEED_COMPILER=1
has_downloader || NEED_DOWNLOADER=1
has_ca_bundle || NEED_CERTIFICATES=1
if ((NEED_COMPILER + NEED_DOWNLOADER + NEED_CERTIFICATES == 0)); then
    installer_ok "C compiler and linker: $(command -v cc)"
    installer_ok "download tool: $(command -v curl || command -v wget)"
else
    ((NEED_COMPILER == 0)) || installer_note "no working C compiler and linker was found"
    ((NEED_DOWNLOADER == 0)) || installer_note "neither curl nor wget was found"
    ((NEED_CERTIFICATES == 0)) || installer_note "no certificate authority bundle was found, which HTTPS needs"
    PACKAGES=()
    case $PACKAGE_MANAGER in
        apt-get)
            ((NEED_COMPILER == 0)) || PACKAGES+=(build-essential)
            ;;
        dnf | yum | pacman | zypper)
            ((NEED_COMPILER == 0)) || PACKAGES+=(gcc)
            ;;
        *)
            installer_die 2 "the missing build tools cannot be installed automatically on this system." \
                "Install a C compiler and linker (gcc or clang with cc), curl, and the ca-certificates package yourself, then run the same command again."
            ;;
    esac
    ((NEED_DOWNLOADER == 0)) || PACKAGES+=(curl)
    ((NEED_CERTIFICATES == 0)) || PACKAGES+=(ca-certificates)
    if ((NO_SYSTEM_PACKAGES)); then
        installer_die 2 "required build tools are missing and --no-system-packages was given." \
            "Install these packages first: ${PACKAGES[*]}" \
            "Then run the same command again."
    fi
    if [[ $EUID -ne 0 ]] && ! command -v sudo >/dev/null 2>&1; then
        installer_die 2 "installing ${PACKAGES[*]} needs administrator rights, and sudo is not available." \
            "Run this installer as root, or ask an administrator to install: ${PACKAGES[*]}" \
            "Then run the same command again."
    fi
    if [[ $EUID -ne 0 ]]; then
        installer_note "sudo may ask for your password to install: ${PACKAGES[*]}"
    fi
    case $PACKAGE_MANAGER in
        apt-get)
            installer_doing "apt-get update"
            run_privileged apt-get update \
                || installer_die 1 "apt-get update failed; its messages are above." \
                    "Check your internet connection and that you can use sudo, then run the same command again."
            installer_doing "apt-get install ${PACKAGES[*]}"
            run_privileged env DEBIAN_FRONTEND=noninteractive apt-get install -y \
                --no-install-recommends "${PACKAGES[@]}" \
                || installer_die 1 "apt-get could not install ${PACKAGES[*]}; its messages are above."
            ;;
        dnf | yum)
            installer_doing "$PACKAGE_MANAGER install ${PACKAGES[*]}"
            run_privileged "$PACKAGE_MANAGER" install -y "${PACKAGES[@]}" \
                || installer_die 1 "$PACKAGE_MANAGER could not install ${PACKAGES[*]}; its messages are above."
            ;;
        pacman)
            installer_doing "pacman -S ${PACKAGES[*]}"
            run_privileged pacman -S --noconfirm --needed "${PACKAGES[@]}" \
                || installer_die 1 "pacman could not install ${PACKAGES[*]}; its messages are above." \
                    "If the package database is stale, update Arch with a full system upgrade before retrying."
            ;;
        zypper)
            installer_doing "zypper install ${PACKAGES[*]}"
            run_privileged zypper --non-interactive install "${PACKAGES[@]}" \
                || installer_die 1 "zypper could not install ${PACKAGES[*]}; its messages are above."
            ;;
    esac
    c_toolchain_links \
        || installer_die 1 "the C compiler still cannot compile and link a program after installing ${PACKAGES[*]}." \
            "Make sure 'cc' works (try: cc --version), then run the same command again."
    has_downloader \
        || installer_die 1 "neither curl nor wget is available after installing ${PACKAGES[*]}."
    installer_ok "C compiler and linker: $(command -v cc)"
    installer_ok "download tool: $(command -v curl || command -v wget)"
fi

# ------------------------------------------------------------------ 3. rust
installer_step "Install Rust $(installer_rust_pin "$JANUS_DIR")"
installer_setup_rust "$JANUS_DIR" "$HOST"

# ----------------------------------------------------------------- 4. build
installer_step 'Build and install Janus'
installer_build "$JANUS_DIR" "$PREFIX" "$BACKEND" "$FEATURES"
BINARY="${DESTDIR:-}$PREFIX/bin/janus"
[[ $BINARY == /* ]] || BINARY="$PWD/$BINARY"
installer_ok "installed $BINARY"
INSTALLER_INSTALLED=$BINARY

# ---------------------------------------------------------------- 5. verify
installer_step 'Check the installed engine'
installer_verify "$BINARY"

installer_success "$BINARY" "$(dirname -- "$BINARY")" "$UNINSTALL_COMMAND"
