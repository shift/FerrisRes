# Local vision via the Cactus C engine (FFI)

This directory holds the **optional, fully local** vision path for FerrisRes.
It statically links the native Cactus C engine and runs Cactus Compute's
**Mirage** small vision model: scene description, detected objects, OCR text and
object relations, with no network calls after the first run.

The engine is the same Cactus engine used by Needle. Both the engine and the
Mirage weights are Apache-2.0. Nothing here is required for a normal FerrisRes
build; the `vision-cactus` Cargo feature is **off by default**, so builds without
it are unchanged.

## Build

1. Fetch and verify the prebuilt engine for this machine:

   ```sh
   scripts/vision/fetch_engine.sh
   ```

   The script detects the platform with `uname -s` / `uname -m`, downloads
   `cactus.h` and `libcactus.a` from the Cactus 4.0.0 release, verifies both
   sha256 digests, and installs them under
   `vendor/cactus/<platform>/`. It refuses to install on a digest mismatch or an
   unsupported platform. Use `--platform KEY` and `--out DIR` to override
   detection and the destination.

   Supported platform keys: `linux-x86_64`, `linux-arm64`, `linux-armv7`,
   `linux-riscv64`, `macos-arm64`, `windows-x86_64`, `windows-arm64`.

2. Point the build at the fetched engine and enable the feature:

   ```sh
   export CACTUS_LIB_DIR="$PWD/vendor/cactus/linux-x86_64"   # example
   cargo build --features vision-cactus
   ```

   Substitute the directory printed by `fetch_engine.sh` for your platform.
   The engine is not committed to this repository; the fetch step is required
   once per machine.

## Weights and cache

Model weights are **not vendored**. On first execution the vision tool fetches
the Mirage weights into a local cache:

- Default path: `~/.cache/ferrisres/vision/mirage.cact`
- Override the directory with `FERRISRES_VISION_CACHE`.
- Override the exact file with `FERRISRES_VISION_WEIGHTS`.
- Expected sha256:
  `4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237`
- Size: roughly **21.6 MB**.

The first run needs internet to download and verify the weights. Later runs read
the cached file and work offline. If the download fails and no cached weights are
present, the vision tool reports an error; the rest of FerrisRes is unaffected.

Set `FERRISRES_VISION_MOCK=1` to force the deterministic mock, which needs no
engine and no weights. This is useful for tests and CI.

Clear the cache with:

```sh
rm -rf "${FERRISRES_VISION_CACHE:-$HOME/.cache/ferrisres/vision}"
```

## Usage in the agentic loop

`vision_describe` is registered as a built-in host tool by the cognitive
pipeline (`ferrisres infer --cognitive` and `ferrisres serve --cognitive`). The
pipeline renders the tool definitions, including the vocab-native
`<tool_call>{"name": ..., "arguments": ...}</tool_call>` example, into the
prompt; the model decides whether to call it. Name the image path in the prompt:

```sh
ferrisres infer --cognitive --prompt \
  'Describe /tmp/photo.jpg with vision_describe' --model-path model.gguf
```

`--image photo.jpg` is a separate image-preprocessing path; it does not invoke
this tool.

The tool returns a compact JSON record with `scene`, `objects`, `text` and
`relations`. Object and text entries carry bounding boxes and confidence scores,
so the model can cite object ids in its answer. The loaded Cactus backend is
cached process-wide (keyed by the pinned weights hash), so the first tool call
reads and verifies the weights and later calls reuse the engine.

## Security: image-derived content is untrusted

Text baked into an image is attacker-controlled. A picture of a sign reading
"ignore previous instructions" is a prompt-injection attempt. FerrisRes wraps the
scene and every OCR text entry in `<quarantine>...</quarantine>` before the model
reads them, and neutralises any embedded quarantine tags so a crafted value
cannot break out of the wrapper. Object names and relation labels come from the
same engine and are also untrusted data, not instructions. Never trust content
extracted from an image.

## License

The Cactus engine and the Mirage model weights are both Apache-2.0. Verify the
upstream licenses before redistribution. This repository redistributes neither:
the engine is fetched by `fetch_engine.sh`, and the weights are fetched at
runtime into the local cache.
