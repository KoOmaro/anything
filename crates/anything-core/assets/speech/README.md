# Speech detection model

`silero-vad-v6.2.gguf` is the Silero voice activity detector, version 6.2,
as converted to GGUF for transcribe.cpp. Anything builds it into the
program and uses it to tell where somebody speaks in a recording, so that
music and noise are not handed to the speech model (see `src/speech/`).

- Model: <https://github.com/snakers4/silero-vad>, commit `5cd7945`,
  copyright (c) 2020-present Silero Team, MIT licence (below).
- Conversion: <https://huggingface.co/handy-computer/silero-vad-v6.2-gguf>,
  file `silero-vad-v6.2-F32.gguf`, SHA-256
  `0d871a800c420fdd5d1b17a3aea4296d1c39608f0ff4a9295eb76457eb1c88e6`.
  The conversion repackages the weights, renaming and re-laying-out
  tensors; they were not retrained or fine-tuned.

```
MIT License

Copyright (c) 2020-present Silero Team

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
