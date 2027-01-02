# Models: what one looks like, and how one is released

The [README](../README.md) lists the models; this page builds, releases, compares and adds one.
What a consumer does with a release (the lock, the cache, the checks) is the family's contract, in
ANTfrastructure's
[`data-repositories.md`](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/data-repositories.md).

## The models

| Model | License | Classes | Params | GFLOPs | COCO AP | Input | Release |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `deim_dfine_n_coco` | Apache-2.0 | COCO 80 | 4 M | 7 | 43.0 | 640x640, plain resize | `deim_dfine_n_coco-v2` |
| `deim_dfine_m_coco` | Apache-2.0 | COCO 80 | 19 M | 57 | 52.7 | 640x640, plain resize | `deim_dfine_m_coco-v1` |

Language models for ONNX Runtime GenAI are all Apache-2.0, each with a `.deb` package
([A language model](#a-language-model)). `smollm2_135m_instruct` is int4 on the CPU.
`qwen3_0_6b` is the tool-calling baseline, int4 on the CPU or DirectML (`_dml`). `qwen3_5_2b` is the larger
and better choice, int4 on the CPU. SmolLM2 has an int8 `_web` variant for the browser.

`embeddinggemma_2` turns a text into a point for search by meaning, int8 on the CPU
([An embedding model](#an-embedding-model)). `pp_ocrv6` reads the picture of a page
([a model that reads scans](scans.md)). Both are Apache-2.0 too.

## What a model looks like

`models/<name>/model.json` pins the upstream repository and commit, its config, and the checkpoint
with its SHA-256; `models/<name>/LICENSE` is the upstream license. The ONNX:

| Tensor | Name | Shape | Holds |
| --- | --- | --- | --- |
| input | `images` | `[1, 3, 640, 640]` | RGB, 0..1 |
| output | `output0` | `[1, 300, 6]` | x1, y1, x2, y2 in the input's pixels, the score, and the class as a 0..79 COCO index |

Its metadata names the preprocessing (`kataglyphis.preprocess`: `stretch` or `letterbox`) and the
output's layout (`kataglyphis.output`: `xyxy_score_class`), so a consumer needs no setting.

The shared [inference contract](../contracts/README.md) provides portable frame-to-tensor
cases for Python, Rust and C++ tests, including padded frames and rounded letterbox dimensions.
It also lists both metadata keys with their allowed values and fixes, with row-to-detection
cases, how a detector decodes the output; `check.sh` fails a `model.json` that names another value.

## A language model

A model with `"kind": "text-generation"` in `model.json` is a directory for ONNX Runtime GenAI,
built by `scripts/export_genai.py`:

- **Upstream:** `upstream.commit` is the Hugging Face revision, `upstream.checkpoint` the weights
  and `upstream.files` every other file the builder reads, each with its SHA-256. The hub's
  `fetch-data-lock.py` downloads them, so a mismatch fails as for any other lock.
- **Export:** the image's chain `onnxruntime_genai.models.builder`, called through its Python
  API at `genai.precision` for `genai.execution_provider`. Its CLI cannot start on Python 3.15:
  `argparse` rejects the unescaped `%` in the `--extra_options` help of GenAI v0.17.0.
- **Contract:** each case names its model directory in `model`. A consumer replays the cases of the models
  its own `llm.lock` pins and reports the others as skipped. Every case of `contracts/text-generation-v1.json`
  that names the directory is
  decoded greedily through the model's own chat template. The text must contain `must_contain`
  and the new tokens must equal `expected_ids`; a case without recorded ids fails and prints the
  ids its export produced, so recording them is a reviewed commit.
- **Release files:** `<directory>.tar.xz`, a byte-reproducible archive whose one top directory is
  the model directory (the hub fetcher's `--extract`), and `<package>_<release>_all.deb`, which
  installs it to `package.install_dir` with the license and notice as its copyright file.
  `<package>-<release>-<x86_64|aarch64>.flatpak` holds the same directory as an extension
  ([mounting it](#mounting-the-flatpak)).

### Mounting the Flatpak

A sandboxed app cannot read `/usr/share`, so the model is the extension
`org.kataglyphis.Model.<name>`. An app that wants models declares the point in its manifest:

```yaml
add-extensions:
  org.kataglyphis.Model:
    directory: share/kataglyphis/models
    subdirectories: true
    version: stable
    no-autodownload: true
```

Each installed model then appears as `/app/share/kataglyphis/models/<name>`. No app of the family
reads that directory yet.

`contracts/tool-calling-v1.json` adds OpenAI-style function tools to a case. They go into the chat
template beside the messages. The answer must hold exactly the expected call, read in the case's
`call_format`, and the new tokens must equal `expected_ids`. A model needs no tool case.

Qwen3.5 reads pictures too, and its checkpoint carries a draft head. `text_only` and `exclude_mtp` in
`genai.extra_options` leave both out. It answers without thinking unless the template is told to.

A `-dml` directory is built without a GPU. Its cases run on the CPU, with the directory's provider
cleared, so a GPU may decode other ids. The CPU run cannot tell whether a card loads the model.
GenAI wants every compute node on the card, and DirectML has no kernel for `GatherBlockQuantized`.
So the export refuses that operator there. `shared_embeddings=false` in `genai.extra_options` keeps
it out. Try a new `-dml` release on a card before you tag it. There is no `-cuda` export yet: for CUDA the builder fuses
the Q/K norm into `GroupQueryAttention`, which only CUDA and WebGPU run.

There is no Qwen3 web export yet. Its per-tensor int8 weights decode other ids with and without
VNNI, and on a runner without it the tool call came out as XML. With 7-bit weights, which avoid
that overflow, the model no longer answered the capital case.

| Model | Precision | Archive | Contract case |
| --- | --- | --- | --- |
| `smollm2_135m_instruct` | int4, CPU | 70 MB | "The capital of France is Paris." |
| `smollm2_135m_instruct_web` | int8 `MatMulInteger`, ORT Web's CPU build | 89 MB | "The capital of France is Paris.", the same ids |
| `qwen3_0_6b` | int4, CPU | 320 MB | "Paris"; a `get_weather` call for Paris |
| `qwen3_0_6b_dml` | int4 with a 16-bit embedding, DirectML | 526 MB | the same answers on the CPU, its own ids |
| `qwen3_5_2b` | int4, CPU | 1,004 MB | "Paris"; a `get_weather` call for Paris |

### The web variant

ORT Web's wasm has no 4-bit GEMM kernel, so its `MatMulNBits` dequantizes the weights on
every call; the builder's int4 and int8 both export that operator. `genai.quantize` therefore starts from the
builder's fp32 export and runs `onnxruntime.quantization.quantize_dynamic` over `MatMul` and `Gather`, with
`QInt8` weights and per-tensor scales. The result is `MatMulInteger` with dynamically quantized activations, which
the wasm runs with SIMD kernels. SmolLM2 ties its embedding to `lm_head`, and the export keeps that table as one
fp32 initializer of 113 MB, which the embedding's `Gather` reads through a `Transpose`. `tied_embedding` points that
`Transpose` at the int8 copy the quantizer made for `lm_head` and dequantizes the gathered rows with its scale, so
the fp32 table leaves the archive. Native GenAI decodes the result to the same contract ids as the int4 model. In the browser it decodes
about five times faster than int4, fastest with two threads.

There is no Windows package yet, and the upstream files are not mirrored in the release, so a
rebuild depends on Hugging Face.

## Building

`scripts/build.sh` runs in the family's Linux image, on its pinned CPython and the torch,
torchvision and chain-built ONNX Runtime of its `/opt/venv`. Anywhere else it stops, since ONNX
Runtime would then come from PyPI. `pyproject.toml` declares the export dependencies and `uv.lock`
locks their versions and hashes. Each build creates a fresh overlay venv that sees `/opt/venv`
behind its own packages. The shared overlay helper validates the image versions against the lock,
checks dependency metadata before installing, and installs only missing locked packages. The ORT
census and runtime module paths are checked both before and after installation.

Torch, torchvision, ONNX Runtime, NumPy, Pillow, PyYAML and SciPy come from the family image;
they are excluded from uv's resolver because the chain's Python 3.15 Torch is not a PyPI wheel.
Six additional direct dependencies pin packages shared by this lock and the current image. When
either side changes, the build fails until those versions match; update them with the image and
regenerate `uv.lock`, then run `scripts/tests/check-image-lock.sh` in the family image.

The exporter checks all outputs for finite values, compares every confidence with its own
tolerance, and compares confident classes exactly and boxes to one input pixel. A real
two-cat fixture must produce two cats in both runtimes; a blank frame must produce no
confident detection. `scripts/tests` proves that class, score, shape and NaN mutations fail.

```bash
docker run --rm -v "$PWD:/workspace" -w /workspace -e MODELANT_WORK=/tmp/work \
  ghcr.io/kataglyphis/kataglyphis_beschleuniger:latest bash scripts/build.sh deim_dfine_n_coco dist
```

`build.sh` and `check.sh` source the hub from `third_party/ANTfrastructure`, so clone with
`--recurse-submodules`, or run `git submodule update --init third_party/ANTfrastructure` first.
The image runs as uid 1001, which must be able to write `dist/`. A consumer pins
`deim_dfine_n_coco-v2` or later: v1 returns no detection on AMD GPUs, because its export lacks the box
integral DirectML needs.

`scripts/check.sh` is the push check (`check.yml`), in the same image (the `docker run` above with
`bash scripts/check.sh`): every model has its spec, licence and notice, the Python regression
tests use the image's pinned CPython, and a fresh overlay is installed and checked against the
image and its ORT wheel store. It resolves that interpreter
with ANTfrastructure's `ci_image_python_require` and requires the image's `PYTHON_MAJOR_MINOR`
marker, so a host Python cannot pass.

## Dependency updates

From Linux or WSL, run `bash scripts/renovate-local.sh --apply` from this checkout. The thin
wrapper initializes the recorded hub submodule if absent, then uses this repo's
`.github/renovate.json` and the hub's pinned Renovate driver to update supported dependencies,
including `pyproject.toml`, `uv.lock`, GitHub Actions and direct submodule gitlinks. Report and
`--apply --dry-run` do not initialize the hub; initialize it explicitly or provide an existing
checkout before those read-only calls. A refused update has a nonzero exit status and needs a
deliberate fix.

`model.json` pins the exact upstream commit and checkpoint bytes that produced a tested model.
Moving these pins requires rebuilding, checking the new checkpoint SHA-256 and rerunning the
export and regression suite. A general dependency bump cannot validate a replacement model.

## Releasing

```bash
git tag <name>-v<N> && git push origin <name>-v<N>                     # image build, then shared finalization
gh workflow run release.yml --ref develop -f model=deim_dfine_n_coco   # artifact only
```

`N` is one above the model's last tag (`git tag -l '<name>-v*'`). The Release column of
[The models](#the-models) and the consumers' locks then move to the new release.
A local `bash scripts/build.sh <name> dist` only builds and packs in the family image. It does not publish.
The tag workflow checks identity before that build and uploads flat `dist/` as `model-<name>`.
The [shared finalizer](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/data-repositories.md#shared-release-finalization)
receives the actual `HEAD` revision and owns notes, verification and publication.

An existing release is read-only. Verification fails for a draft, wrong tag or target, asset set, bytes, or notes.
Only line endings and trailing newlines may differ in notes. For an existing release, no upload, replacement,
clobber, delete, edit or repair occurs. An absent release is created at the built revision and verified.
Changed bytes still need a new `N`.

Manual dispatch accepts only a model name. It checks the strict safe name and `model.json` name, without
inventing a tag or version. It uploads `model-<name>` and never calls the finalizer.
The export checks and contract cases above still apply.

Every model kind carries `<name>.LICENSE` and `<name>.NOTICE` (ship both with the model), `<name>.model.json`,
`<name>.contract.tar.gz` and `SHA256SUMS`. Detector releases also carry `<name>.onnx` and the pinned upstream
checkpoint, mirrored so rebuilding does not depend on Google Drive. GenAI payloads use the archive, Debian
package and both Flatpaks named in [A language model](#a-language-model), rather than an ONNX and checkpoint.
An embedding model and one that reads scans have the archive alone.
The contract archive also carries the project `LICENSE` and `NOTICE`; the shared package verifier checks all
four texts before the archive is published. The shared mutation workflow checks that omission and bypassing
the verifier both fail CI.

## An embedding model

A model with `"kind": "text-embedding"` in `model.json` is a directory that ONNX Runtime runs without a
server, built by `scripts/export_embedding.py`. `embeddinggemma_2` is the text part of Google's
EmbeddingGemma 2, from the ONNX Community's 8-bit conversion. The export takes the inputs for pictures,
video and audio out of the graph and asks for int8 arithmetic (`accuracy_level` 4). Without that,
ONNX Runtime computes the 8-bit weights in float, less than half as fast. The weights stay the published file.

| Tensor | Name | Type and shape | Holds |
| --- | --- | --- | --- |
| input | `input_ids` | int64 `[batch, tokens]` | `<bos>` (2), the text, `<eos>` (1); `<pad>` (0) behind a shorter row |
| input | `attention_mask` | int64 `[batch, tokens]` | 1 for a token, 0 for padding |
| output | `sentence_embedding` | float32 `[batch, 768]` | the point: the mean over all tokens, with length 1 |

- Files: `model.onnx`, its weights `model_quantized.onnx_data` beside it, `tokenizer.json`,
  `config_sentence_transformers.json` with the publisher's instruction words, `LICENSE` and `NOTICE`.
- Instruction words: a question is `task: search result | query: ` and the text, a stretch of a document
  `title: none | text: ` and the text; a title may stand in place of `none`.
- Limits: 8,192 tokens. The time grows faster than the length, so search uses short stretches.
  A shorter point is the first 512, 256 or 128 numbers, brought back to length 1.
- Never float16: Google's card rules it out for this model.
- Contract: `contracts/text-embedding-v1.json` ([what a case holds](../contracts/README.md#text-embedding-contract-v1)).
- Uses it must not have: the card says "Deployments must adhere to the
  [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy)". An app that offers the model
  shows this link with `LICENSE` and `NOTICE`.

Compared with the full-precision GGUF in llama.cpp, on 2,293 stretches and 510 questions in German, English
and French, on Windows x64. "Same list" counts the questions, of 255, that find the very same files
in the same order when the documents' points come from the GGUF:

| Weights | Size | Lowest cosine | Median | Same first file | Same list |
| --- | --- | --- | --- | --- | --- |
| float32 | 1,084 MB | 0.99995 | 1.00000 | 255 | 252 |
| 8 bits, as published | 314 MB | 0.99954 | 0.99993 | 253 | 246 |
| 8 bits, int8 arithmetic (this model) | 314 MB | 0.99930 | 0.99984 | 255 | 234 |
| 4 bits, int8 arithmetic | 174 MB | 0.95776 | 0.98178 | 235 | 141 |

Speed with the family's ONNX Runtime 1.31.1 on a Ryzen 9 9950X that other work kept half busy, stretches of
900 letters (about 245 tokens) per second. Several texts side by side, each on one thread of the same session,
beat one text on many threads. A padded batch is slower still and takes more memory:

| Threads | Side by side | One text at a time | One batch of 4 | One batch of 8 | Memory, side by side |
| --- | --- | --- | --- | --- | --- |
| 2 | 5.5 | 4.6 | 4.3 | 4.0 | 0.7 GB |
| 4 | 9.5 | 6.9 | 6.0 | 5.7 | 0.9 GB |
| 6 | 12.9 | 7.7 | 7.0 | 6.6 | 1.1 GB |

Loading takes half a second, the tokenizer another one to two. One question takes 20 to 32 ms. The oneDNN and
XNNPACK providers are half as fast as the CPU provider.

## Comparing a candidate

Before a model replaces another, run both on real pictures from the cameras that will use it (they
stay local; never commit them):

```bash
docker run --rm -v "$PWD:/workspace" -w /workspace ghcr.io/kataglyphis/kataglyphis_beschleuniger:latest \
  python3 scripts/compare.py --model old.onnx --model new.onnx --class 15 pictures/*.jpg
```

It prints each model's time per run (2 threads, like the cameras) and what it finds, after each
model's own preprocessing (`kataglyphis.preprocess`; a model without it is letterboxed) at the
input size it was exported for.

`export_deim.py --size 480` (or 320) exports the same checkpoint at a smaller input; the anchors
and position embeddings the checkpoint saved for 640 are rebuilt for it. The release stays at 640:
on real camera pictures the smaller inputs ran faster but lost small cats at a picture's edge.

## Adding a model

A model belongs here when its code **and** its weights are under a permissive license (Apache-2.0,
MIT, BSD-2-Clause, BSD-3-Clause) and its training data allows it, or under one of the two community
licenses the owner approved: `LicenseRef-Llama-Community` and `LicenseRef-Gemma`.
Ultralytics' YOLO models (AGPL-3.0) do not qualify.

A community license adds `license_obligations` to `model.json`: what every release and consumer
must do, such as shipping the agreement and its use policy, or displaying "Built with Llama".
`models/<name>/LICENSE` holds the agreement itself, and the release notes print the license and
every obligation from `model.json`. Multimodal Llama
models exclude users resident in the EU, so none is added. `scripts/license_policy.py` is the rule;
`check.sh` fails a model outside it.

1. `models/<name>/model.json` pins the upstream repository, commit, config and checkpoint
   (SHA-256); `models/<name>/LICENSE` is the upstream license and `models/<name>/NOTICE` names
   its authors and what the export changed.
2. An export script writes the `[1, 300, 6]` layout and names the preprocessing and the layout in
   the metadata (`scripts/export_deim.py` is the DEIM one).
3. Compare it (above), then tag `<name>-v1`; the consumers move their lock files to the release's
   SHA-256.
4. Add it to the table in [The models](#the-models).

## Using one

Pin the release asset's URL and SHA-256 in the consumer and verify it after the download, as the
family's scripts do for every binary they fetch. The lock's format and what every fetcher checks:
[`data-repositories.md` § The lock](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/data-repositories.md#the-lock).
