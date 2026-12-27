# Third-Party Notices

`chonk` (`Chonk Girl`) is licensed under the MIT License (see [LICENSE](LICENSE)).

Portions of this repository port or adapt small routines and definitions from the following permissively licensed projects:

---

## llama.cpp / ggml (MIT License)

Quantization block layouts and conversion helpers in `src/chonk_types.h`, `shaders/chonk_ops.metal`, and `shaders/chonk_smoke.metal` (`chonk_fp16_to_f32`, `chonk_e8m0_to_f32_half`, `chonk_kvalues_mxfp4`, `chonk_dequant_mxfp4`, `chonk_dequant_q8_0`, and softplus/MXFP4 LUT definitions) are ported from `llama.cpp` / `ggml` to maintain bit-exact parity with GGUF weight formats.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## FP16 (MIT License)

The IEEE-754 binary16-to-binary32 conversion bit-manipulation logic (`chonk_fp16_to_f32`, ported via `ggml_compute_fp16_to_fp32`) originates from Marat Dukhan's `FP16` library.

```text
The MIT License (MIT)

Copyright (c) 2017 Facebook Inc.
Copyright (c) 2017 Georgia Institute of Technology
Copyright (c) 2010-2017 Marat Dukhan

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Additional Acknowledgements & Dynamically-Linked Libraries

- **`xoshiro256**` & `splitmix64`** (`src/chonk_sampler.c`): Written in 2018 by David Blackman and Sebastiano Vigna (public domain / CC0-1.0).
- **Mistral Tekken v15 pre-tokenizer regexes & chat template fixture** (`src/chonk_tokenizer.c`, `goldens/chat_templates.json`): Derived from the `mistral_common` Tekken v15 specification and GGUF metadata for exact chat-template parity.
- **Dynamically-linked system/Homebrew libraries** (not vendored): `pcre2` (BSD-3-Clause), `json-c` (MIT), and Apple macOS frameworks (`Metal`, `Foundation`, `ImageIO`, `CoreGraphics`).
