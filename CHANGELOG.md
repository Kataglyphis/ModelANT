# Changelog

## Unreleased

### 2026-12-31 — A model for search by meaning

- `embeddinggemma_2` is the text part of Google's EmbeddingGemma 2 for ONNX Runtime, 8 bits on the CPU, and the first model
  of the new kind `text-embedding`. An app runs it without a server. `scripts/export_embedding.py` cuts the media inputs out
  of the ONNX Community's file and turns int8 arithmetic on, which makes it more than twice as fast. Released as
  `embeddinggemma_2-v1`.
- `contracts/text-embedding-v1.json` holds texts in German, English and French with their tokens and points. The points come
  from llama.cpp with the full-precision GGUF, so an index made there and a question asked here fit together.
- An upstream file may lie in a folder of its repository: `path` names it there, `file` stays the plain name in the lock.

### 2026-12-29 — A program may drop a second box after the decode

- The detection contract says so now: the decode still keeps every row, and dropping a second box on one object is a step of
  its own. No case changed.

### 2026-12-27 — Qwen3 for DirectML loads on a card

- `qwen3_0_6b_dml` release 2 loads on a graphics card; release 1 loads on none. The builder stored the shared embedding as
  int4 `GatherBlockQuantized`, which DirectML has no kernel for, and GenAI refuses a DirectML model with a compute node on
  the CPU. The embedding is now 16-bit (`genai.extra_options`), so the weights grow from 346 to 657 MB. Release 2 decoded on an
  RTX 2080 and an RX 9070 XT on 2026-12-27. The export refuses that operator in a `-dml` directory from now on.

### 2026-12-27 — The same badges as every repository

- The badges follow the hub's one set: the same names in the same order in every repository, and the rest behind
  `All workflows`. A badge turns red only for a run on the default branch.

- `deim_dfine_m_coco`: DEIM-D-FINE-M, the larger detector for whoever can spend the time, from the commit N is built from.
  On OxidANT's 50 labelled photos it finds 38 of 47 cats at score 0.25 where N finds 30, and takes 1 of 21 photos
  without a cat for one where N takes 6. On one CPU thread a picture takes about six times as long.
- The flags of the lint gates stand once, in `quality-report.toml`. The push hook and a run by hand now check
  copied code too, as CI does.
- A language-model release adds `<package>-<release>-<x86_64|aarch64>.flatpak`, the model as an extension of
  `org.kataglyphis.Model`, beside the `.deb`. An app declares the extension point to mount it
  ([how](docs/models.md#mounting-the-flatpak)).
- CodeQL scans the Python and workflow files each week and on demand, through the hub's `codeql.yml`, as the
  family's other code repositories do.
- `AGENTS.md` documents the hook installation: `core.hooksPath` set by absolute path to the hub's consumer hooks, so a commit runs the staged gates and a push the full lint gates.
- CI runs in the family's three tiers. Pull requests and pushes to main and develop run `check.yml` and the
  sub-minute gates, each with a concurrency group that never cancels a develop run; a feature-branch push
  no longer runs them a second time. `nightly.yml` runs `check.yml`, `mutation-gates.yml` and `docs.yml` each
  night develop moved, then the `Nightly verdict`. The site now publishes from that nightly run, not from
  every push.
- `release.yml` has a group per tag that never cancels, so a release never stops half-way.
- The README shows the newest release in its Release row, by the
  [family's versioning rule](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/versioning.md).
- A docs site on GitHub Pages, `kataglyphis.github.io/ModelANT`: `docs.yml` calls the hub's `docs-pages.yml`
  with `builder: markdown`, which renders the README, `docs/` and `contracts/` in the family theme. The
  README links it and has its badge; `.docs-markdown/`, the local build, is ignored.
- `AGENTS.md` takes the family template's six sections; its rules are unchanged, now one bullet each
  under the pitfalls. The hub's `agents-drift` gate is on, with the README as the docs index in
  `quality-report.toml`. The words census row rises from 321 to 549, the owner-directed exception for the
  template. `BACKLOG.md` joins the layout, and the README links it and the changelog.
- Qwen3-0.6B (Apache-2.0), the family's baseline tool-calling model (OmniAccelerANT TP-W6.6, LAI-M4): `qwen3_0_6b`
  (int4, CPU) and `qwen3_0_6b_dml` (int4 for DirectML, built without a GPU), from revision `c1899de2` with every
  file's SHA-256. `contracts/tool-calling-v1.json` is new: OpenAI-style function tools go into the chat template,
  and the greedy answer must hold exactly the expected Hermes `<tool_call>` and the recorded ids. Qwen3-0.6B calls
  `get_weather` for Paris, not `set_thermostat`, after thinking; the release runner decodes both exports to the
  local build's bytes and ids. Its `text-generation-v1` case uses Qwen3's `/no_think` switch. `export_genai.py`
  decodes every case on the CPU with the directory's provider cleared, so the DirectML export is checked on the
  release runner. A CUDA export is not here: for CUDA the builder fuses the Q/K norm into `GroupQueryAttention`,
  which the CPU cannot run, so no CPU runner can check it. No web export either: per-tensor int8 decodes other ids
  with and without VNNI (on the runner the tool call came out as XML), and 7-bit weights lost the capital case. Five
  `genai.tool-*` and `genai.contract-on-the-cpu` recipes.

- `smollm2_135m_instruct_web`: SmolLM2-135M-Instruct for ORT Web's CPU build (OmniAccelerANT browser port, step 11).
  `export_genai.py` gains `genai.quantize`: from the builder's fp32 export, `quantize_dynamic` turns `MatMul` and
  `Gather` into int8 `MatMulInteger`, which ORT Web's wasm runs with SIMD kernels, where the int4 model's
  `MatMulNBits` dequantizes on every call. `tied_embedding` makes the embedding gather from the int8 copy of the
  tied `lm_head` weight and dequantize the rows, so the 113 MB fp32 table leaves the archive. Its
  `text-generation-v1` case records the int4 model's exact ids, which both the native decode and Chrome match. On a
  Pi 5 in Chrome it decodes 12.2 tokens/s at 2 threads against 2.3 for int4; the archive is 89 MB (128 MB without
  the tied embedding). Ten `genai.quantize-*` and `genai.tie-embedding-*` recipes.
- The new case names a model that OxidANT's `crates/text/tests/contract.rs` and OrchestrANT's replay do not lock.
  When they move their ModelANT pin, each replays only the cases whose `model` its own `llm.lock` pins, and
  reports the others as skipped instead of failing on a missing directory.

- The docs match the tree again; no data or code changed. The README quick start clones with `--recurse-submodules`,
  which `build.sh` needs to source the hub, and says the image's uid 1001 must write `dist/`. `docs/models.md` counts
  six image-shared pins (sympy came with the GenAI export), shows the `check.sh` call, tags `<name>-v<N>` instead of
  the existing `deim_dfine_n_coco-v2`, and moves the uid note and the build measurement to Building.
  `contracts/README.md` points the two raw YOLO layouts at their seven cases instead of saying they have none.

- `contracts/inference-v1.json` gains two sections (hub BACKLOG CON288 (e)); `schema_version` stays 1, as no published
  case changes. `digest_cases` holds four full-size frames compared by the SHA-256 of their NCHW float32 tensor: a
  2304x1296 frame stretched and letterboxed to 640x640, a 1279-pixel-wide frame with rows padded to 3840 bytes, and an
  RGBA frame 64 bytes into its buffer, each frame built byte by byte from a formula, with five sampled values beside
  the digest. `raw_decode` fixes the raw heads the owner kept (D6), `cxcywh_objectness_scores` and
  `cxcywh_scores_by_anchor`, under five rules (objectness times the best class over every class column, the
  threshold, corners from centre and size, same-class suppression above IoU 0.45 in model-input pixels in descending
  score with ties to the lower candidate, then the mapping and cut), with seven cases, two equal scores among them.
  `decode_contract.py` checks both sections and publishes their cases' digests; `test_preprocess_contract.py`
  rebuilds each frame and matches its digest through `compare.prepare`, and four new tests prove the raw and digest
  checks fail. The detectors replay both sections at their next contract lock.

- `contracts/fixtures/two_cats.png`: the lossless RGB decode of `two_cats.jpg` (480×659, Pillow 11.1.0, PNG level 9,
  SHA-256 `c6cd81c5…` in `fixtures/NOTICE`), so the three detectors' golden tests can hand the model the same pixels
  instead of three JPEG decoders' output (hub BACKLOG CON234, its first point). `large-files.allow` freezes it at
  514 KiB; `test_lossless_fixture.py` holds the decode and the digest. The JPEG stays.
- `contracts/README.md` names, under rule 4, what fails when a detector suppresses overlapping rows anyway:
  OrchestrANT's recipe `cv.contract-corner-rows-suppressed`, AccelerANTgine's weekly C++ recipe
  `cxx.decode-corner-rows-suppressed`, and in OxidANT, which has no suppression code for the layout, the replayed
  case `overlapping_boxes_all_stay` (hub BACKLOG CON234, its second point). No data changed.
- `contracts/README.md` names the detectors' one default score threshold, 0.25 (owner decision
  2026-11-13, hub BACKLOG CON235). The cases keep their own thresholds; no data changed.
- `contracts/inference-v1.json` says how the output's rows are decoded, so the detectors of
  OxidANT, AccelerANTgine and OrchestrANT can replay one reference (hub BACKLOG CON234). `decode`
  holds the owner's five rules for rows of the layout `xyxy_score_class` (a finite score of at
  least the threshold, a class inside `class_range` cut to an integer, finite corners in order,
  no overlap suppression, the box mapped back and cut to the frame) and nine cases: raw rows, a
  threshold, a mapping and the expected detections, worked out by hand. `onnx_metadata` lists
  `kataglyphis.preprocess` and `kataglyphis.output` with their allowed values. No existing key
  or case changed, so `schema_version` stays 1; no model is released. `scripts/decode_contract.py`
  checks the new sections in `check.sh`: their form, every rule on the expected detections, a
  recorded digest per published case, and each `model.json`'s metadata values, with a mutation
  recipe per check.
- `export_deim.py` writes D-FINE's box integral as a matrix product of a column (`scripts/onnx_compat.py`). DirectML computes MatMul by a 1-D vector wrongly: on AMD GPUs `deim_dfine_n_coco-v1` returned no detection on the two-cat photo, with every operator on the GPU. CPU results change by under 0.001 pixels. Released as `deim_dfine_n_coco-v2`; the two-cat photo gives the same five detections on the CPU and on a Radeon RX 9070 XT.
- The release workflow checks out the ANTfrastructure submodule, which `build.sh` has sourced since
  the shared overlay; a tag push failed before building anything. Its notes print each model's
  license and obligations from `model.json` instead of stating Apache-2.0 for every model.
- Build text-generation models for ONNX Runtime GenAI: `scripts/export_genai.py` fetches the pinned
  Hugging Face files through the hub's lock fetcher, exports them with the image's chain GenAI
  builder, checks `contracts/text-generation-v1.json`, and packs a reproducible `.tar.xz` and an
  architecture-independent `.deb`. `build.sh` dispatches on `model.json`'s `kind`. The first model
  is `smollm2_135m_instruct` (int4, CPU). `onnx-ir` joins the export lock, with `sympy` pinned to
  the image's version.
- Accept the Llama and Gemma community licenses beside Apache-2.0, MIT and BSD (owner decision
  2026-10-30, ANTfrastructure `docs/language-ai.md`). `scripts/license_policy.py` is the rule; a
  community license must list its `license_obligations`. The metadata check moved from
  `check.sh`'s heredoc into `scripts/model_metadata.py`, unchanged otherwise, so both are
  unit-tested and mutation-proven.
- Include and verify the project license and notice alongside the fixture notices in contract archives.
- Lock export dependencies with uv and validate their image-provided dependencies before installing a fresh overlay.
- Search this repository and its direct submodules before adding Bash or PowerShell code.
- Fail CI on duplicated tracked blocks through the shared duplication scanner, with no frozen
  exceptions in this repository.
- Reuse ANTfrastructure's Python interpreter probe in the image check and rely on the shared
  lint workflow for tracked shell scripts on every push and pull request.
- Use the shared Windows Git helper so a WSL Renovate run can update a Windows checkout without
  treating its CRLF `.gitmodules` as a local edit.
- Bootstrap a missing pinned ANTfrastructure checkout during a real Renovate apply and update
  direct submodules to their remote default tips; reports and previews do not clone.
- Add the shared Renovate configuration and one-command local dependency update wrapper.
- Add shared CI size, complexity, duplication and Ruff/ty reports, with a manual Python
  refactor preview. Generated local reports stay in ignored `logs/`.
- Reject nonfinite model outputs, confidence/class errors and vacuous positive-fixture checks.
- Validate every export on the existing two-cat regression photo and a blank frame.
- Publish a versioned preprocessing contract, portable tensor cases and fixture provenance
  with each model release. Python comparisons use the same nearest sampling and exact
  rounded letterbox mapping as the native consumers.
