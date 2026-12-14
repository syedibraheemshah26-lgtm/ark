#!/usr/bin/env bash
# ArkForge one-command installer.
# Linux · macOS · Windows (WSL/MSYS2) · Android Termux
set -eu

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NO_DEPS=0
PREFIX_DIR=""
for arg in "$@"; do
  case "$arg" in
    --no-deps) NO_DEPS=1 ;;
    --prefix=*) PREFIX_DIR="${arg#*=}" ;;
    --prefix) echo "use --prefix=/path"; exit 2 ;;
    -h|--help)
      echo "usage: bash install.sh [--no-deps] [--prefix=/path]"
      exit 0 ;;
  esac
done

say()  { printf '\033[1;36m[ark]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[ark]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[ark]\033[0m %s\n' "$*" >&2; exit 1; }

have() { command -v "$1" >/dev/null 2>&1; }

OS="$(uname -s 2>/dev/null || echo unknown)"
ARCH="$(uname -m 2>/dev/null || echo unknown)"
TERMUX=0
if [ -n "${PREFIX:-}" ] && printf '%s' "$PREFIX" | grep -q 'com.termux'; then
  TERMUX=1
fi
if [ -n "${MSYSTEM:-}" ]; then
  OS="MSYS2"
fi

say "detected $OS / $ARCH $([ "$TERMUX" = 1 ] && echo '(Termux)' || true)"

SUDO=""
if [ "$(id -u 2>/dev/null || echo 1)" != "0" ] && have sudo; then
  SUDO="sudo"
fi

install_deps() {
  [ "$NO_DEPS" = 1 ] && { say "skipping dependency install (--no-deps)"; return; }
  if [ "$TERMUX" = 1 ]; then
    say "installing Termux packages"
    pkg update -y >/dev/null 2>&1 || true
    pkg install -y clang make python git || die "pkg install failed"
    return
  fi
  case "$OS" in
    Darwin)
      if ! have cc; then
        warn "Xcode command line tools are missing. Running 'xcode-select --install'."
        xcode-select --install || true
        die "re-run install.sh after the tools finish installing"
      fi
      have python3 || { have brew && brew install python || die "install Python 3"; }
      ;;
    Linux)
      if have apt-get; then
        $SUDO apt-get update -y >/dev/null 2>&1 || true
        $SUDO apt-get install -y build-essential python3 git >/dev/null || die "apt install failed"
      elif have dnf; then
        $SUDO dnf install -y gcc make python3 git >/dev/null || die "dnf install failed"
      elif have pacman; then
        $SUDO pacman -Sy --noconfirm gcc make python git >/dev/null || die "pacman install failed"
      elif have apk; then
        $SUDO apk add --no-cache build-base python3 git >/dev/null || die "apk install failed"
      elif have zypper; then
        $SUDO zypper install -y gcc make python3 git >/dev/null || die "zypper install failed"
      else
        warn "unknown package manager; assuming the toolchain is already installed"
      fi
      ;;
    MSYS2)
      have gcc || pacman -S --noconfirm mingw-w64-ucrt-x86_64-gcc >/dev/null 2>&1 || true
      have python3 || pacman -S --noconfirm mingw-w64-ucrt-x86_64-python >/dev/null 2>&1 || true
      ;;
    *)
      warn "unsupported OS '$OS'; trying the local toolchain"
      ;;
  esac
}

install_deps

have python3 || die "python3 is required"
have cc || have gcc || have clang || die "a C compiler is required"

CC_BIN="${CC:-}"
if [ -z "$CC_BIN" ]; then
  if have cc; then CC_BIN=cc
  elif have clang; then CC_BIN=clang
  else CC_BIN=gcc
  fi
fi

BASE_FLAGS="-O3 -std=c11 -Wall -Wextra -Wpedantic -Wno-unknown-pragmas -fno-math-errno"
EXTRA_LIBS="-lm"
case "$OS" in Linux) EXTRA_LIBS="$EXTRA_LIBS -ldl" ;; esac
ARCH_FLAGS=""
OMP_FLAGS=""

tmpc="$(mktemp 2>/dev/null || echo /tmp/ark_probe_$$)"
case "$tmpc" in *.c) ;; *) tmpc="$tmpc.c" ;; esac
printf 'int main(void){return 0;}\n' > "$tmpc"
probe() {
  "$CC_BIN" "$@" "$tmpc" -o "$tmpc.bin" >/dev/null 2>&1 && { rm -f "$tmpc.bin"; return 0; } || return 1
}
case "$ARCH" in
  x86_64|amd64) probe -march=native && ARCH_FLAGS="-march=native" ;;
  aarch64|arm64|armv8*|armv7*) probe -mcpu=native && ARCH_FLAGS="-mcpu=native" ;;
esac
probe -fopenmp && OMP_FLAGS="-fopenmp"
rm -f "$tmpc" "$tmpc.bin" 2>/dev/null || true

say "compiling portable C11 engine"
mkdir -p bin
BUILD_OK=0
if "$CC_BIN" $BASE_FLAGS $ARCH_FLAGS $OMP_FLAGS \
      -o bin/arkforge-core \
      core/ark_math.c core/ark_stream.c core/ark_train.c core/ark_gpu.c core/main.c $EXTRA_LIBS 2>build.log; then
  BUILD_OK=1
elif "$CC_BIN" $BASE_FLAGS -o bin/arkforge-core \
      core/ark_math.c core/ark_stream.c core/ark_train.c core/ark_gpu.c core/main.c $EXTRA_LIBS 2>build.log; then
  BUILD_OK=1
  warn "fell back to portable flags (no native/OpenMP)"
fi
if [ "$BUILD_OK" != 1 ]; then
  cat build.log >&2 || true
  die "compilation failed"
fi
if [ -s build.log ]; then
  warn "compiler warnings:"
  cat build.log >&2
else
  rm -f build.log
fi
chmod +x bin/arkforge-core
./bin/arkforge-core --version >/dev/null || die "engine does not run"
say "engine built: bin/arkforge-core ($($CC_BIN --version 2>/dev/null | head -1 || echo "$CC_BIN"))"

# ---------------- install the `arkforge` shortcut ----------------
if [ -n "$PREFIX_DIR" ]; then
  BIN_DIR="$PREFIX_DIR/bin"
elif [ "$TERMUX" = 1 ]; then
  BIN_DIR="$PREFIX/bin"
elif [ "$OS" = "MSYS2" ] && [ -n "${MINGW_PREFIX:-}" ]; then
  BIN_DIR="$MINGW_PREFIX/bin"
elif [ -w /usr/local/bin ] 2>/dev/null; then
  BIN_DIR="/usr/local/bin"
elif [ -n "$SUDO" ] && [ -d /usr/local/bin ]; then
  BIN_DIR="/usr/local/bin"
else
  BIN_DIR="$HOME/.local/bin"
fi
mkdir -p "$BIN_DIR" 2>/dev/null || true

LAUNCHER="$(mktemp 2>/dev/null || echo /tmp/arkforge_launcher_$$)"
if [ -f "$ROOT/launcher.sh" ]; then
  sed "s|@REPO_DIR@|$ROOT|g" "$ROOT/launcher.sh" > "$LAUNCHER"
else
  cat > "$LAUNCHER" <<EOF
#!/bin/sh
# ArkForge launcher (generated by install.sh)
exec python3 "$ROOT/server/app.py" "\$@"
EOF
fi
chmod 755 "$LAUNCHER"

if [ -w "$BIN_DIR" ]; then
  install -m 755 "$LAUNCHER" "$BIN_DIR/arkforge" 2>/dev/null || cp "$LAUNCHER" "$BIN_DIR/arkforge"
elif [ -n "$SUDO" ]; then
  $SUDO install -m 755 "$LAUNCHER" "$BIN_DIR/arkforge"
else
  die "cannot write to $BIN_DIR; re-run with --prefix=\$HOME/.local"
fi
rm -f "$LAUNCHER"

# PATH note for ~/.local/bin
if [ "$BIN_DIR" = "$HOME/.local/bin" ]; then
  case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *)
      for rc in "$HOME/.profile" "$HOME/.bashrc"; do
        if [ -f "$rc" ] && ! grep -q 'arkforge PATH' "$rc" 2>/dev/null; then
          printf '\n# arkforge PATH\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$rc"
        fi
      done
      warn "added $BIN_DIR to PATH in your shell rc (open a new terminal)"
      export PATH="$HOME/.local/bin:$PATH"
      ;;
  esac
fi

if have arkforge; then
  say "installed shortcut: $(command -v arkforge)"
else
  warn "installed $BIN_DIR/arkforge; open a new terminal to use it"
fi
"$BIN_DIR/arkforge" --version || true

cat <<'EOF'

  ┌──────────────────────────────────────────────────────────┐
  │  ArkForge is ready. Two steps:                           │
  │                                                          │
  │    1.  arkforge                                          │
  │    2.  click + New Model, pick a size and skills,        │
  │        then press "Create & Start Training"              │
  │                                                          │
  │  Termux / phone:  arkforge --host 0.0.0.0                │
  │  CLI:             arkforge --port 8420 --headless        │
  └──────────────────────────────────────────────────────────┘

EOF
