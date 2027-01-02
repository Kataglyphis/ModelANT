# A model that reads scans

A model with `"kind": "text-recognition"` in `model.json` is a directory of two models that ONNX Runtime runs one
after the other, packed by `scripts/export_recognition.py`. `pp_ocrv6` is PaddlePaddle's PP-OCRv6, its small
finder and its medium speller. Both stay the published files; the export only names them and writes the letters
as a plain list.

| File | Input | Output |
| --- | --- | --- |
| `find.onnx` | float32 `[1, 3, height, width]`, both sides in steps of 32 | `[1, 1, height, width]`: how sure it is of a letter at each point |
| `spell.onnx` | float32 `[lines, 3, 48, width]`, one line of writing each | `[lines, steps, 18710]`: how sure it is of each letter at each step |

- `letters.txt` holds the letters 1 to 18,708, one a line. 0 is no letter, 18,709 the space. A letter that goes on
  over several steps counts once.
- Colours come in the order blue, green, red, from 0 to 1. The finder takes `(value - mean) / spread` with the means
  0.485, 0.456, 0.406 and the spreads 0.229, 0.224, 0.225; the speller takes 0.5 and 0.5.
- The finder wants the page with its longer side at 1,280 points: twice as much found no more lines. A line is a
  patch over 0.2 with a mean over 0.45, grown by 1.4 times its area over its perimeter.
- It knows no page that lies on its side or its head. The speller's certainty tells: 0.98 and more upright, 0.6 to 0.8
  otherwise.
- Contract: `contracts/text-recognition-v1.json` ([what a case holds](../contracts/README.md#text-recognition-contract-v1)).

Thirty invented German pages at 200 points an inch, as JPEG and as black and white, some crooked, turned or spoiled,
read by OxidANT with ONNX Runtime on Windows x64, a Ryzen 9 9950X and a Radeon RX 9070 XT. 96.5 % of the words are
right, and 99 % without the three spoiled black and white pages:

| Device | Pages at once | Time a page | Memory |
| --- | --- | --- | --- |
| CPU, 8 threads | 1 | 1.2 s | 0.8 GB |
| CPU, 8 threads | 8 | 1.1 s | 3.6 GB |
| DirectML | 1 | 0.42 s | 0.6 GB |
| DirectML | 4 | 0.20 s | 0.65 GB |
