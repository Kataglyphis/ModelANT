# Added (2027-01-02, Qwen3.5-2B)

- `qwen3_5_2b` is the text part of Qwen3.5-2B (Apache-2.0) for ONNX Runtime GenAI, int4 on the CPU: the larger and better
  choice beside `qwen3_0_6b`.
- The tool-calling contract knows a second way to write a call, `coder`: `<function=name>` with one `<parameter=key>` per
  argument. Qwen3.5 writes its calls so.
