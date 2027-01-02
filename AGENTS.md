# AGENTS.md — ModelANT

Rules for agents and contributors. The
[family rules](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/AGENTS.md#rules-for-every-family-repository) apply too:
reuse the hub before writing a helper, comment only the why, search with `rg`, and open a pull request
against `develop`.

## 1. What this project is

The family's ML models, kept out of the code. Each model is built from a pinned upstream source in the
family image and released as `<name>-v<N>`. Consumers pin the asset's URL and SHA-256 in a lock.

| Path | What lives there |
| --- | --- |
| `models/<name>/` | One model: `model.json` (upstream, commit, checkpoint SHA-256), `LICENSE`, `NOTICE` |
| `contracts/` | The contracts the code repositories test against |
| `scripts/` | The build, check, export, validation and comparison scripts; their tests in `scripts/tests/` |
| `third_party/ANTfrastructure/` | The hub |

## 2. What ANTfrastructure owns — links only

| Topic | Where |
| --- | --- |
| Which page owns a topic | [`INDEX.md`](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/INDEX.md) |
| Data repositories and the consumers' lock | [`data-repositories.md`](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/data-repositories.md) |
| Renovate and dependency updates | [`dependency-updates.md`](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/dependency-updates.md) |

## 3. Critical invariant: submodule pins

The scripts source the hub at the recorded `third_party/ANTfrastructure` gitlink.
`git submodule update --init` restores it, and `lint-gates.yml` checks it.

## 4. Pitfalls specific to this project

- A change adds a file to `changelog.d/` and leaves `CHANGELOG.md` alone ([how](third_party/ANTfrastructure/docs/changelog-entries.md)).
- Never commit weights or camera pictures. Weights ship only in releases.
- Build and check only in the family image: ONNX Runtime must be the chain build
  ([building](docs/models.md#building)).
- Local builds and manual dispatch never publish. Manual dispatch uploads `model-<name>` only.
  Tag pushes use the [shared finalizer](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/data-repositories.md#shared-release-finalization),
  which verifies existing releases without replacement ([releasing](docs/models.md#releasing)).
- An upstream commit or checkpoint hash moves only with a rebuild and the full check
  ([dependency updates](docs/models.md#dependency-updates)).
- `contracts/inference-v1.json` is shared: append cases freely, but changing a case or its meaning
  needs a new contract version. `check.sh` fails a changed decode case.
- A new GenAI model needs a case in `contracts/text-generation-v1.json`; recording its ids is a
  reviewed commit.
- An embedding model needs cases in `contracts/text-embedding-v1.json`. Take their points from another program.
- A model that reads scans needs a case in `contracts/text-recognition-v1.json`. Invent its page.
- `scripts/license_policy.py` decides which licences may join
  ([adding a model](docs/models.md#adding-a-model)).
- Keep the exporter's checks as strict as they are.

## 5. Build, run, test

Run checks locally in the family image first
([how](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/consumer-image-contract.md#run-it-locally-first)).
The README's quick start shows the image command.

| Task | Command | Runs in |
| --- | --- | --- |
| Check every model and the tests | `bash scripts/check.sh` | CI image |
| Build one model | `bash scripts/build.sh deim_dfine_n_coco dist` | CI image |
| Compare a candidate | `python3 scripts/compare.py --model old.onnx --model new.onnx --class 15 pictures/*.jpg` | CI image |
| Release a model | `git tag <name>-v<N> && git push origin <name>-v<N>` | host |
| Lint gates | `bash third_party/ANTfrastructure/linux/scripts/run-lint-gates.sh .` | host |
| Install the git hooks, once per clone ([why absolute](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/adopting-in-a-new-project.md#the-git-hooks-by-reference)) | `git config core.hooksPath "$(git rev-parse --show-toplevel)/third_party/ANTfrastructure/shared/linux/templates/git-hooks"` | host |

| Workflow | What it runs |
| --- | --- |
| `check.yml`, `release.yml` | `check.sh`; image build and artifact, with tag-only shared finalization |
| `lint-gates.yml` | Hub gates, Ruff and ty, the lockfile audit, the Renovate config, the submodule pins |
| `mutation-gates.yml`, `python-refactor.yml` | Hub gates |
| `code-quality-report.yml`, `security-audit.yml` | Hub reports |
| `codeql.yml` | Weekly code scanning |
| `docs.yml` | The site |
| `nightly.yml` | Each night develop moved: `check.yml`, `mutation-gates.yml`, `docs.yml`, then the verdict |

## 6. Docs owned by this repo

`README.md` is the front page; `docs/models.md` builds, releases, compares and adds a model;
`contracts/README.md` holds the shared tensors and decode rules. The
[site](https://kataglyphis.github.io/ModelANT/) is built from them. A behaviour change updates its doc
in the same commit.
