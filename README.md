<div align="center">
  <a href="https://jonasheinle.de">
    <img src="https://raw.githubusercontent.com/Kataglyphis/ModelANT/develop/images/logo.svg" alt="An ant in a detection box labelled ant 0.99" width="200" />
  </a>

  <h1>ModelANT</h1>

  <h4>ML models for the Kataglyphis projects, built from pinned upstream sources and published as releases.</h4>
</div>

<!-- readme-badges:start -->
<table align="center">
<tr><td align="right"><b>Build</b></td><td><a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/docs.yml"><img alt="Docs" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/docs.yml?branch=develop&amp;label=Docs&amp;style=flat-square"></a> <a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/check.yml"><img alt="Check" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/check.yml?branch=develop&amp;label=Check&amp;style=flat-square"></a></td></tr>
<tr><td align="right"><b>Release</b></td><td><a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/release.yml"><img alt="Release" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/release.yml?branch=develop&amp;label=Release&amp;style=flat-square"></a></td></tr>
<tr><td align="right"><b>Quality</b></td><td><a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/submodule-pins.yml"><img alt="Submodule pins" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/submodule-pins.yml?branch=develop&amp;label=Submodule%20pins&amp;style=flat-square"></a> <a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/code-quality-report.yml"><img alt="Code quality" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/code-quality-report.yml?branch=develop&amp;label=Code%20quality&amp;style=flat-square"></a> <a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/mutation-gates.yml"><img alt="Mutation gates" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/mutation-gates.yml?branch=develop&amp;label=Mutation%20gates&amp;style=flat-square"></a> <a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/python-static.yml"><img alt="Python static" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/python-static.yml?branch=develop&amp;label=Python%20static&amp;style=flat-square"></a> <a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/lint-gates.yml"><img alt="Quality gates" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/lint-gates.yml?branch=develop&amp;label=Quality%20gates&amp;style=flat-square"></a></td></tr>
<tr><td align="right"><b>Security</b></td><td><a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/security-audit.yml"><img alt="Security audit" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/security-audit.yml?branch=develop&amp;label=Security%20audit&amp;style=flat-square"></a> <a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/renovate-entrypoint.yml"><img alt="Renovate" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/renovate-entrypoint.yml?branch=develop&amp;label=Renovate&amp;style=flat-square"></a></td></tr>
<tr><td align="right"><b>Tools</b></td><td><a href="https://github.com/Kataglyphis/ModelANT/actions/workflows/python-refactor.yml"><img alt="Refactor preview" src="https://img.shields.io/github/actions/workflow/status/Kataglyphis/ModelANT/python-refactor.yml?branch=develop&amp;label=Refactor%20preview&amp;style=flat-square"></a></td></tr>
<tr><td align="right"><b>Community</b></td><td><a href="https://github.com/Kataglyphis/ModelANT"><img alt="Top language" src="https://img.shields.io/github/languages/top/Kataglyphis/ModelANT?style=flat-square"></a> <a href="https://www.youtube.com/channel/UC3LZiH4sZzzaVBCUV8knYeg"><img alt="YouTube" src="https://img.shields.io/badge/YouTube-Kataglyphis-FF0000?logo=youtube&amp;logoColor=white&amp;style=flat-square"></a> <a href="https://twitter.com/Cataglyphis_"><img alt="X" src="https://img.shields.io/badge/X-@Cataglyphis__-000000?logo=x&amp;logoColor=white&amp;style=flat-square"></a> <a href="https://www.paypal.com/donate/?hosted_button_id=BX9AVVES2P9LN"><img alt="Donate" src="https://img.shields.io/badge/Donate-PayPal-00457C?logo=paypal&amp;logoColor=white&amp;style=flat-square"></a></td></tr>
</table>
<!-- readme-badges:end -->

[**Docs site**](https://kataglyphis.github.io/ModelANT/) · [Releases](https://github.com/Kataglyphis/ModelANT/releases)

The Kataglyphis family's machine-learning models, kept apart from the code that runs them. Each
model is built here from its pinned upstream source and published as a GitHub release; the code
repositories (OmniAccelerANT, OxidANT, AccelerANTgine, OrchestrANT) fetch it by URL and check its
SHA-256, so no model file sits in their git history. Every model's license and its obligations are on record.

## Highlights

- **Licenses on record**: Apache-2.0, MIT or BSD, or the Llama and Gemma licenses with their obligations ([docs/models.md](docs/models.md#adding-a-model)).
- **Built from a pinned upstream**: `model.json` pins the repository, commit, config and checkpoint SHA-256.
- **Built and checked in the family's image**: its pinned CPython, torch and chain-built ONNX Runtime, never PyPI's.
- **One release per model version**, tag `<name>-v<N>`, with the ONNX, its `LICENSE` and `NOTICE`, a license-checked contract archive, and `SHA256SUMS`.
- **One output layout**: `[1, 300, 6]` boxes, score and COCO class; the ONNX metadata names it and the preprocessing.
- **Compared on real camera pictures** before a model replaces another (`scripts/compare.py`).

## The models

| Model | License | Classes | Params | GFLOPs | COCO AP | Input | Release |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `deim_dfine_n_coco` | Apache-2.0 | COCO 80 | 4 M | 7 | 43.0 | 640x640, plain resize | `deim_dfine_n_coco-v2` |

Language models for ONNX Runtime GenAI are all Apache-2.0, each with a `.deb` package
([docs/models.md](docs/models.md#a-language-model)). `smollm2_135m_instruct` is int4 on the CPU.
`qwen3_0_6b` is the tool-calling baseline, int4 on the CPU or DirectML (`_dml`). SmolLM2 has an int8
`_web` variant for the browser.

## Quick start

```bash
git clone --recurse-submodules --branch develop https://github.com/Kataglyphis/ModelANT.git
cd ModelANT
docker run --rm -v "$PWD:/workspace" -w /workspace -e MODELANT_WORK=/tmp/work \
  ghcr.io/kataglyphis/kataglyphis_beschleuniger:latest bash scripts/build.sh deim_dfine_n_coco dist
```

It builds in the family's Linux image, on its pinned CPython, torch and chain-built ONNX Runtime,
and needs network and a `dist/` the image's uid 1001 can write ([docs/models.md](docs/models.md#building)).
A consumer does not build: it pins the release asset's URL and SHA-256 in a lock, as
[`data-repositories.md` § The lock](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/data-repositories.md#the-lock)
describes.

To refresh this repo's Python, workflow and submodule dependencies from Linux or WSL, run
`bash scripts/renovate-local.sh --apply`; it initializes a missing pinned hub. For a report or
`--apply --dry-run`, first initialize the hub or use an existing checkout. The upstream model
commit and checkpoint hash require separate validation in [docs/models.md](docs/models.md#dependency-updates).
Python export dependencies are declared in `pyproject.toml` and locked in `uv.lock`; the image's
Torch and ONNX Runtime are checked and retained during installation.

## Documentation

| Topic | Read |
| --- | --- |
| This README and docs/ as a site | [kataglyphis.github.io/ModelANT](https://kataglyphis.github.io/ModelANT/) |
| Rules for agents and contributors | [AGENTS.md](AGENTS.md) |
| What a model looks like, and how it ran on the cameras | [docs/models.md](docs/models.md#what-a-model-looks-like) |
| Updating dependencies | [docs/models.md](docs/models.md#dependency-updates) |
| Building a model in the image | [docs/models.md](docs/models.md#building) |
| Releasing a model | [docs/models.md](docs/models.md#releasing) |
| Comparing a candidate, and smaller input sizes | [docs/models.md](docs/models.md#comparing-a-candidate) |
| Shared inference tensors, decode rules and model validation | [contracts/README.md](contracts/README.md) |
| Adding a model | [docs/models.md](docs/models.md#adding-a-model) |
| Why models live outside the code | [`data-repositories.md`](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/data-repositories.md) |
| Quality reports, Ruff, ty, refactor previews | [quality tooling](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/code-quality-tooling.md) |
| Known work; changes | [BACKLOG.md](BACKLOG.md), [CHANGELOG.md](CHANGELOG.md) |

## Contributing and contact

ModelANT is one of the [Kataglyphis repositories](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/repository-family.md),
which share one way to contribute and one contact. Licence: the scripts are Apache-2.0, see
[LICENSE](LICENSE) and [NOTICE](NOTICE); each model keeps its upstream licence, shipped in its
release as `<name>.LICENSE` and `<name>.NOTICE`.
