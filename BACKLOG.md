# Backlog

Open work for ModelANT, in the format the agentic loop reads: `- [ ]` is a task, `- [b]` a blocked one
([the loop](https://github.com/Kataglyphis/ANTfrastructure/blob/develop/docs/windows-agentic-loop.md)). Done work
leaves this file; `CHANGELOG.md` and git keep its history.

- [ ] **MOD2 — `embeddinggemma_2` ran on Windows x64 only** [S, ★★★]. Run `build.sh embeddinggemma_2` in the family image and
  its contract on Linux x64, Linux arm64 and Windows ARM64. All four runtimes are the same ONNX Runtime commit and hold every
  operator of the graph; int8 kernels differ per processor, so the cosine and the speed need a run.
