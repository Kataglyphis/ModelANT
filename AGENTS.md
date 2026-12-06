# AGENTS.md — ModelANT

Rules for agents and contributors, in the
[family template](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/repository-family.md).

**Reuse before adding Bash or PowerShell code.** Search here and the submodules. Extend the
owner; pass project values as arguments. Shared behavior goes to one module; product logic stays here.

## 1. What this project is

| Path | What lives there |
| --- | --- |
| `models/<name>/` | One model's pinned upstream, export recipe and metadata; a release each |
| `contracts/` | The inference, text-generation and tool-calling contracts native consumers test against |
| `scripts/` | `build.sh`, `check.sh`, the exporters and validators; `tests/` |
| `third_party/ANTfrastructure/` | The hub |

## 2. What ANTfrastructure owns — links only

| Topic | Where |
| --- | --- |
| Every topic, by owning page | [`INDEX.md`](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/INDEX.md) |
| Data repositories | [`data-repositories.md`](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/data-repositories.md) |

## 3. Critical invariant: submodule pins

Scripts are supported only at the recorded `third_party/ANTfrastructure` gitlink;
`git submodule update --init` restores it and `submodule-pins.yml` checks it.

## 4. Pitfalls specific to this project

- Models and reference data are checksum-pinned releases; never commit weights. Exports run in
  the family image on its ONNX Runtime.
- Model source commits and checkpoint hashes need the rebuild and validation in `docs/models.md`;
  Renovate cannot move them. The export environment uses `pyproject.toml` and `uv.lock`. Image
  packages and matching constraints must satisfy the shared overlay check before installation, and
  the ORT census runs on both sides.
- `contracts/inference-v1.json` is shared with native consumer tests. Change its version when
  changing existing cases or their semantics; new cases may be appended. A decode case is published
  with its digest in `scripts/decode_contract.py`: changing one fails `check.sh` and needs a new
  schema version.
- The exporter must check a real positive fixture, a blank frame, finite outputs, exact confident
  classes and separate confidence and coordinate tolerances.
- `contracts/text-generation-v1.json` holds the greedy token ids of every GenAI model directory. A
  new GenAI model needs a case there, and recording its ids is a reviewed commit.
- A release includes the deterministic contract archive and its licences in `SHA256SUMS`. The
  archive includes the project LICENSE and NOTICE and the fixture notices; the shared package
  verifier checks it before publication. The mutation workflow proves that the licence is packed
  and that a failed verification cannot publish a replacement.

## 5. Build, run, test

Prefer local runs: [how](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/consumer-image-contract.md#run-it-locally-first).

```bash
git submodule update --init
bash scripts/check.sh                 # metadata and numerical regression tests, in the family image
bash scripts/renovate-local.sh        # what is behind; --apply moves it through the hub
```

| Workflow | What it runs |
| --- | --- |
| `check.yml`, `release.yml` | `check.sh`; a `<name>-v<N>` tag built and released |
| `lint-gates.yml`, `mutation-gates.yml`, `python-static.yml`, `python-refactor.yml` | Hub gates |
| `code-quality-report.yml`, `security-audit.yml` | Hub reports |
| `submodule-pins.yml`, `renovate-entrypoint.yml` | Pin suite; Renovate check |
| `docs.yml` | The site (hub `docs-pages.yml`) |

## 6. Docs owned by this repo

| Doc | Holds |
| --- | --- |
| `README.md`, `docs/models.md` | The front page; building, releasing, comparing and adding a model |
| `contracts/README.md` | The shared tensors, decode rules and validation |
| `BACKLOG.md`, `CHANGELOG.md` | Open work; what changed |
| [The site](https://kataglyphis.github.io/ModelANT/) | Built from these |

A behaviour change updates these in the same commit.
