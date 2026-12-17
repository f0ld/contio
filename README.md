# contio

Runs local LLMs on an AMD Ryzen AI laptop (CPU, Radeon iGPU and XDNA2 NPU) behind one
OpenAI- and Anthropic-compatible API, with a desktop app to pick, install, try and
benchmark models. Design and status: [`docs/SPEC.md`](docs/SPEC.md).

## Install (AppImage)

Download `contio_<version>_amd64.AppImage` from the
[releases](https://github.com/f0ld/contio/releases), then:

```bash
chmod +x contio_*_amd64.AppImage
./contio_*_amd64.AppImage             # desktop app; starts the daemon if it isn't running
./contio_*_amd64.AppImage daemon      # only the daemon (API on http://127.0.0.1:8080)
./contio_*_amd64.AppImage cli ps      # the command-line client
```

The app starts the daemon if none is running and stops it when you close the window.
To keep the API up without the window and start it at login, turn on **Settings →
Background service → Run in the background**: it installs `contiod` as a systemd user
service (binaries in `~/.local/share/contio/bin`, refreshed when you start a newer
AppImage). Start/Stop are there too, and in the header when the daemon is offline.

**Updates:** Settings → Updates checks GitHub at start and every 6 hours, shows what a new version
brings (from `CHANGELOG.md`) and installs it with **Update and restart**. Channel **Stable** follows
the releases, **Edge** every change on `main`. The app only installs AppImages signed with contio's
release key, and it gives the background service the new daemon after an update.

Inference backends (llama.cpp, whisper.cpp, FastFlowLM) are set up from the app the first time
a model needs them; NPU support needs the XRT runtime (`docs/spikes/m0-npu.md`).

## Build from source

```bash
cargo build --release                 # contiod (daemon) and contio (CLI) in target/release/
cd apps/gui && npm install && npm run tauri dev   # desktop app against a running contiod
```

Optional config: `~/.config/contio/config.toml` (`docs/config.example.toml`).

## Releases

Add an entry under **Unreleased** in `CHANGELOG.md` with each user-visible change. Then:

```bash
scripts/release.sh 0.4.0              # sets the version everywhere, dates the changelog, commits, tags v0.4.0
git push origin main v0.4.0           # GitHub Actions builds the signed AppImage and publishes the release
```

Every push to `main` also builds the rolling pre-release `edge` (`.github/workflows/edge.yml`) for
the app's Edge channel. Both workflows sign the AppImage for the updater; they need the repository
secrets `TAURI_SIGNING_PRIVATE_KEY` and `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`, and the public key in
`apps/gui/src-tauri/tauri.conf.json` (`plugins.updater.pubkey`). A local `npx tauri build` needs the
key too; `npm run tauri dev` doesn't.

## Performance

`docs/PERFORMANCE.md` is the performance roadmap: each item is measured on this hardware before it ships
as a setting under **Expert → Performance** in the model editor (or `contio set <model> --spec ngram,mtp`).

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option.
Unless you state otherwise, any contribution you submit for inclusion in contio is dual licensed as above, without additional terms.

Benchmark data from GSM8K, HumanEval, MMLU-Pro and LibriSpeech keeps its own license; see [THIRD_PARTY.md](THIRD_PARTY.md).
