# Changelog

What changed in each contio version. New entries go under **Unreleased**; `scripts/release.sh` turns
that section into the release's section and the GitHub release notes, and the app shows it in
Settings → Updates.

## [Unreleased]

### Added

- Updates in the app: Settings → Updates checks GitHub for a newer version, shows what it brings and
  installs it with one click. Choose the channel: **Stable** (releases) or **Edge** (every change on
  `main`). Updates are signed; the app only installs builds signed by the contio release key.
- This changelog, shown in the app for the installed version and for an available update.

### Changed

- Qwen4 reads long prompts faster on Vulkan again with the indexer on the GPU's matrix cores, ported to
  the current llama.cpp: +3% at 64k and +6% at 128k. Reinstall the llama.cpp backend to get it
  (`contio backends install llama.cpp --method source`).
- Prompts read about 2% faster on AMD GPUs (Vulkan): short matrix multiplications with quantized
  weights use a better-suited tile size. Also needs the backend reinstall.

## [0.4.3] - 2026-12-17

### Changed

- llama.cpp b13404 for Vulkan source builds. Qwen4 now reads long prompts through upstream's K/V row
  lists, with contio's patch that shares one list per 2 prompt tokens instead of 8: +10% at 8k,
  +17% at 32k, +20% at 64k and +24% at 128k reading, +4% writing, compared with 0.4.2's build.
- The older sparse-prefill and flat indexer patches are retired: upstream covers both now. The
  indexer matrix-core patch doesn't apply to b13404 yet and is skipped.

## [0.4.2] - 2026-12-11

### Changed

- llama.cpp b13045 for Vulkan, with Qwen4 indexer patches (flat key tile, matrix cores).
- Chat models serve one request at a time (`--parallel 1`).

## [0.4.1] - 2026-12-07

### Changed

- Catalog installs turn on the speculative decoding measured best for the model (Qwen4: MTP,
  Qwen3.6 35B: MTP + n-gram).

## [0.4.0] - 2026-12-07

### Added

- Catalog: Qwen4 35B-A3B, plus a decode-tuned variant recommended for the Radeon 890M.

### Changed

- llama.cpp b13005 for Vulkan, contio's patches on source builds, micro-batch 2048.
- MTP drafts 2 tokens instead of llama.cpp's 3.
- Downloads resume by themselves after dropped connections.
- Hugging Face search: trending first, then most downloaded.

Older versions: see the [GitHub releases](https://github.com/f0ld/contio/releases).
