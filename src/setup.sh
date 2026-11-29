#!/usr/bin/env bash
# Prepare /opt/asm-llm inside WSL2 (runs as root, idempotent):
# packages, llm.asm at a pinned commit, the 25 KB kernel, CPU/KVM checks.
set -euo pipefail

BASE=/opt/asm-llm
LLM_REPO=https://github.com/alesha-pro/llm.asm
LLM_REV=${LLM_REV:-47808f68ed9b05a24227f76ba24b1d344a3e7870}
SRC_DIR=${1:?usage: setup.sh <dir with bridge.py and prepare_model.py>}

say() { printf '\033[36m[setup]\033[0m %s\n' "$*"; }
die() { printf '\033[31m[setup] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "run as root (wsl -u root)"
grep -qi microsoft /proc/version || say "warning: this does not look like WSL"

# --- CPU: the kernel needs AVX2 + FMA + F16C (checked again by boot.asm)
for f in avx2 fma f16c; do
  grep -qw "$f" /proc/cpuinfo || die "CPU has no $f. llm.asm needs AVX2+FMA+F16C (Intel Haswell / AMD Zen or newer)"
done

# --- packages
pkgs=(git ca-certificates curl nasm binutils make qemu-system-x86 python3 python3-numpy)
missing=()
for p in "${pkgs[@]}"; do dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p"); done
if ((${#missing[@]})); then
  say "installing: ${missing[*]}"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends "${missing[@]}" >/dev/null
fi

# --- llm.asm at a pinned commit
mkdir -p "$BASE"/{bin,models}
if [[ ! -d $BASE/llm.asm/.git ]]; then
  say "cloning llm.asm"
  git init -q "$BASE/llm.asm"
  git -C "$BASE/llm.asm" remote add origin "$LLM_REPO"
fi
if [[ $(git -C "$BASE/llm.asm" rev-parse -q --verify HEAD 2>/dev/null) != "$LLM_REV" ]]; then
  say "fetching llm.asm @ ${LLM_REV:0:10}"
  git -C "$BASE/llm.asm" fetch -q --depth 1 origin "$LLM_REV"
  git -C "$BASE/llm.asm" checkout -q -f FETCH_HEAD
  rm -rf "$BASE/llm.asm/build"
fi

# --- kernel
ELF=$BASE/llm.asm/build/asm-llm-os.elf
if [[ ! -f $ELF ]]; then
  say "building the bare-metal kernel"
  make -s -C "$BASE/llm.asm" os FAST_Q8=1 >/dev/null
fi
[[ -f $ELF ]] || die "kernel build failed"
say "kernel: $ELF ($(stat -c %s "$ELF") bytes)"

# --- our scripts (LF endings, fresh copy each run)
for f in bridge.py prepare_model.py; do
  tr -d '\r' <"$SRC_DIR/$f" >"$BASE/bin/$f"
done
chmod +x "$BASE"/bin/*.py

# --- acceleration
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
  say "KVM: available (fast)"
else
  say "KVM: NOT available -> software emulation, roughly 20-50x slower."
  say "     Fix: enable virtualization (VT-x/AMD-V) in BIOS, add [wsl2] nestedVirtualization=true"
  say "     to %USERPROFILE%\\.wslconfig, then 'wsl --shutdown' and run again."
fi
say "RAM available in WSL: $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) MiB"
