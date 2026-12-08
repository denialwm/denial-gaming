# denial-gaming

Read README.md first. Recipes in `recipes/<package>/PKGBUILD`, cross-build
settings in `cross.sh`, tools in `tools/`.

- Try a change: `tools/install HOST RECIPE` (builds, then `pacman -U` on HOST).
- FEX upstream forbids AI-generated code in contributions. Patches we need
  stay in this repository; we send nothing upstream.
- No code from Vela or other competing projects: they are reference for what
  is possible, never a source.
- Every package works on any aarch64 Linux, not only on Denial phones.
  Hardware-specific parts (the NPU service) live in Phonewave, and these
  packages use them only when they are installed.
