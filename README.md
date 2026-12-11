# RedAI — MiniCPM5-1B

RedAI is the locally runnable AI model personalized by **LittleRedBigSmile**. This repository contains the model build pipeline and separately published model releases.

## Stable model and experimental candidate

- **Current published baseline:** `RedAI.gguf` (Qwen3-1.7B, Q4_K_M), released as `redai-latest`.
- **Experimental candidate:** `RedAI-MiniCPM5-1B-Q4_K_M.gguf` (MiniCPM5-1B, Q4_K_M), released separately as `redai-minicpm5-candidate` and kept in draft until all automated checks and Android device testing pass.

- **Personalization:** RedAI identity and Red's Ways Of Thinking
- **Build:** GitHub Actions workflow `.github/workflows/red-ai-minicpm5-candidate.yml`

The MiniCPM5 candidate's training, conversion and quantization completed in GitHub Actions, but its final framework-recall verification failed on 1 December 2026. It remains a draft and must not replace the published Qwen baseline until a fresh build passes all checks and Android device testing is completed.

## What's included in the candidate release

Download all four companion assets from the candidate release:

1. `RedAI-MiniCPM5-1B-Q4_K_M.gguf` — the quantized model weights.
2. `RedAI-MiniCPM5-1B-Q4_K_M.gguf.sha256` — SHA-256 checksum for the model file.
3. `RedAI-MiniCPM5-System-Prompt.txt` — identity, behaviour, privacy and framework instructions.
4. `RedAI-MiniCPM5-README.txt` — short release notes.

**Important:** The GGUF is the model weights; it is not a complete app or a self-installing Android package. For the intended RedAI behaviour, load the accompanying system prompt in a compatible runtime. The runtime itself must support the MiniCPM5 chat template and GGUF architecture.

## Runtime setup

Use a recent `llama.cpp` build that supports MiniCPM5 GGUF and its chat template. Configure the runtime for non-thinking chat:

- Chat-template option: `enable_thinking=false`
- Reasoning: disabled, if the runtime exposes that option
- GPU offload: `0` for a CPU-only phone
- Start with a short context (512–1024 tokens) and increase only if the device has enough free memory.
- On low-memory phones, start with 2 CPU threads; adjust only after testing.

The model file is approximately 656 MiB. The runtime needs additional memory for the model's working buffers and context, so free storage alone does not guarantee that a phone can load it. Performance and stability depend on available RAM, Android version, runtime build and other apps running.

## Build and verification

The MiniCPM5 workflow installs its build dependencies on a temporary Linux runner, fine-tunes the base model, converts it to GGUF, quantizes it to Q4_K_M, and runs identity, reasoning, creator-framework recall and output-quality checks before publishing the separate candidate release.

The earlier candidate build passed training, conversion and quantization but failed its final 440Hz/432Hz framework-recall gate. The stable Qwen release remains separate:

- [Stable Qwen-based RedAI release](https://github.com/GiggleLootCoin/RedAI/releases/tag/redai-latest)
- [MiniCPM5 candidate release](https://github.com/GiggleLootCoin/RedAI/releases/tag/redai-minicpm5-candidate)
- [Earlier failed candidate build](https://github.com/GiggleLootCoin/RedAI/actions/runs/46617293527)

These checks establish build and automated-test results only. They do **not** establish Galaxy A12 compatibility, acceptable response speed, or successful integration into the separate RedAI Android app. Physical-device testing is still required.

## What the GGUF does and does not provide

- **Included:** local text generation from the model weights; personalized identity and framework material when the companion system prompt is supplied.
- **Not included:** an Android app, graphical interface, microphone, speech output, continuous hands-free voice, camera/vision, live web search, or internet connection.
- **External tools:** web search and other actions require a runtime or app to implement and explicitly connect those tools. The GGUF cannot perform live searches by itself.

## Attribution

**RedAI was created and personalized by LittleRedBigSmile.** The underlying MiniCPM5-1B foundation model is from OpenBMB. This foundation-model attribution is separate from the creator credit for RedAI.

## Reproducibility and integrity

The workflow currently resolves the upstream MiniCPM5-1B model and the latest `llama.cpp` source at build time rather than pinning both to immutable revisions. A future reproducible build should pin those upstream revisions and record them in the release metadata.

After downloading the model and its checksum file, verify that the checksum file names the exact downloaded GGUF and that its SHA-256 check passes. Do not use the ZIP artifact digest as the GGUF checksum.
