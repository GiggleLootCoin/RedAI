# RedAI — MiniCPM5-1B

RedAI is the locally runnable AI model personalized by **LittleRedBigSmile**. This repository contains the model build pipeline and its separately published MiniCPM5 candidate release.

## Current model candidate

- **Model file:** `RedAI-MiniCPM5-1B-Q4_K_M.gguf`
- **Foundation:** MiniCPM5-1B
- **Personalization:** RedAI identity and Red's Ways Of Thinking
- **Format:** GGUF, Q4_K_M quantization
- **Build:** GitHub Actions workflow `.github/workflows/red-ai-minicpm5-candidate.yml`
- **Candidate release:** [RedAI MiniCPM5-1B Candidate](https://github.com/GiggleLootCoin/RedAI/releases/tag/redai-minicpm5-candidate)

This is a **candidate release**, not a claim that the model has been proven on every Android device. It was built and tested in GitHub Actions. It has not been confirmed running on the Samsung Galaxy A12 itself.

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

The GitHub Actions workflow installs its own build dependencies on the temporary Linux runner. It installs Python 3.11, CPU PyTorch, Transformers, Datasets, PEFT, Accelerate, Safetensors, SentencePiece and Hugging Face Hub; fine-tunes the MiniCPM5-1B base; builds `llama.cpp`; converts the result to F16 GGUF; quantizes it to Q4_K_M; then runs model-response checks before packaging the four release assets.

The recorded candidate workflow run completed successfully, including the training, conversion, quantization, verification and release-publishing steps:

[Open the candidate build run](https://github.com/GiggleLootCoin/RedAI/actions/runs/42494681618)

These checks establish that the build and automated Linux tests passed. They do **not** establish Android installation, Galaxy A12 compatibility, acceptable response speed, or integration into the separate RedAI Android app.

## What the GGUF does and does not provide

- **Included:** local text generation from the model weights; personalized identity and framework material when the companion system prompt is supplied.
- **Not included:** an Android app, graphical interface, microphone, speech output, continuous hands-free voice, camera/vision, live web search, or internet connection.
- **External tools:** web search and other actions require a runtime or app to implement and explicitly connect those tools. The GGUF cannot perform live searches by itself.

## Attribution

**RedAI was created and personalized by LittleRedBigSmile.** The underlying MiniCPM5-1B foundation model is from OpenBMB. This foundation-model attribution is separate from the creator credit for RedAI.

## Reproducibility and integrity

The workflow currently resolves the upstream MiniCPM5-1B model and the latest `llama.cpp` source at build time rather than pinning both to immutable revisions. A future reproducible build should pin those upstream revisions and record them in the release metadata.

After downloading the model and its checksum file, verify that the checksum file names the exact downloaded GGUF and that its SHA-256 check passes. Do not use the ZIP artifact digest as the GGUF checksum; they are hashes of different files.

