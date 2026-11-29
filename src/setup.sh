#!/usr/bin/env bash
# Prepare /opt/asm-llm inside WSL2 (runs as root, idempotent):
# packages, llm.asm at a pinned commit + our big-memory patch, the ~25 KB kernel, CPU/KVM checks.
set -euo pipefail

BASE=/opt/asm-llm
LLM_REPO=https://github.com/alesha-pro/llm.asm
LLM_REV=${LLM_REV:-47808f68ed9b05a24227f76ba24b1d344a3e7870}
SRC_DIR=${1:?usage: setup.sh <dir with bridge.py, prepare_model.py, llm-asm-bigmem.patch>}
PATCH=$SRC_DIR/llm-asm-bigmem.patch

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
# The patch (tr strips CRLF that Windows tools may add) lifts the 4 GiB limit: 128 GiB identity map,
# model as a pc-dimm above RAM, untied lm_head, sharded safetensors export.
WANT="$LLM_REV $(tr -d '\r' <"$PATCH" | sha256sum | cut -c1-16)"
STAMP=$BASE/llm.asm/.asm-llm-magnitude-patch
if [[ ! -f $STAMP || $(cat "$STAMP") != "$WANT" ]]; then
  if [[ $(git -C "$BASE/llm.asm" rev-parse -q --verify HEAD 2>/dev/null) != "$LLM_REV" ]]; then
    say "fetching llm.asm @ ${LLM_REV:0:10}"
    git -C "$BASE/llm.asm" fetch -q --depth 1 origin "$LLM_REV"
  fi
  git -C "$BASE/llm.asm" checkout -q -f "$LLM_REV" 2>/dev/null || git -C "$BASE/llm.asm" checkout -q -f FETCH_HEAD
  git -C "$BASE/llm.asm" clean -qfdx -e models
  say "applying big-memory patch (models up to 64 GiB)"
  tr -d '\r' <"$PATCH" | git -C "$BASE/llm.asm" apply --whitespace=nowarn - || die "patch does not apply"
  echo "$WANT" >"$STAMP"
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
for f in bridge.py prepare_model.py chat.html; do
  tr -d '\r' <"$SRC_DIR/$f" >"$BASE/bin/$f"
done
chmod +x "$BASE"/bin/*.py

# --- acceleration
# open() for real: in WSL2 without nested virtualization /dev/kvm exists but fails with ENODEV
if python3 -c 'import os; os.close(os.open("/dev/kvm", os.O_RDWR))' 2>/dev/null; then
  say "KVM: available (fast)"
else
  say "KVM: NOT available -> software emulation, roughly 20-50x slower."
  say "     Fix: enable virtualization (VT-x/AMD-V) in BIOS, add [wsl2] nestedVirtualization=true"
  say "     to %USERPROFILE%\\.wslconfig, then 'wsl --shutdown' and run again."
fi
say "RAM available in WSL: $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) MiB"
