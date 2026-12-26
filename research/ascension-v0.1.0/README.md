# MIWI Ascension

**Research preview v0.1.0** · [Model weights](https://github.com/miwilabs/Ascension/releases/tag/v0.1.0) · [Noncommercial license](LICENSE)

Ascension combines a raw UTF-8 byte model with experimental reasoning and audiovisual components. This release exposes the Genesis 404M GPU training path, separate trained extensions and a small set of runnable demonstrations. It is intended for people who want to inspect, reproduce and improve these experiments together.

The weights are separate checkpoints. The CLI scores short prompts over digits 0–9. It has no general chat interface. The story reader uses a restricted grammar and entity tracking. The films use authored artwork and procedural rendering, learned detail correction and frame interpolation. The synthetic voices have hand-timed articulation. This project does not demonstrate arbitrary text-to-video generation or human speech quality.

## Get started

Use Python 3.11 or later on a 64-bit host. GPU examples need a compatible NVIDIA driver with PTX 7.0 support and a Turing or newer GPU. Allow at least 4 GiB of free device memory for the one-record training demo. The media examples also use Node.js. The included PTX runs directly through the driver. No pip packages or external ML frameworks are needed for these examples.

1. Download the [v0.1.0 source](https://github.com/miwilabs/Ascension/archive/refs/tags/v0.1.0.zip) and extract it.
2. Get [Ascension-Weights-v0.1.0.7z](https://github.com/miwilabs/Ascension/releases/download/v0.1.0/Ascension-Weights-v0.1.0.7z) from the same release. Its SHA-256 is `302c9b2b3dddc2a7d90125ec6f72511971568d795d2f11e5f6ffa16998764d89`.
3. Extract the archive into the directory containing `ascension.py`. Keep the repository's copies of LICENSE, NOTICE and weights.json. The checkpoint paths must match weights.json.
4. From that directory run the following commands. Leave Python assertions enabled.

```sh
python -B ascension.py verify
python -B ascension.py smoke
python -B ascension.py score "2 + 3 ="
python -I -B Identity/Final/story.py Identity/Media/story.txt
```

Verification checks all 36 payloads without a GPU. The smoke test runs one example, changes parameters in memory and checks that the logits change. It never overwrites weights. On our RTX 2070, the base predicted 1 for the example above, where 5 is correct. The separate identity demo returned 16 for Fin. Treat these as execution checks only.

## Train a small experiment

Create a UTF-8 JSON Lines file named `examples.jsonl`. Each record contains a prompt of 1–48 bytes and one integer label.

```jsonl
{"prompt":"2 + 3 =","answer":5}
{"prompt":"7 - 4 =","answer":3}
```

```sh
python -B ascension.py train examples.jsonl trial.miwi
```

This starts from the pinned base every time, runs one pass with batch size one and writes a new FP32 checkpoint of about 1.62 GB. The file begins with MIWIGBP1, a seed field of zero, the parameter count and a SHA-256 of genesis.slots. The remaining floats follow the slot order. The trainer reads fixed offsets from the verified base file and uses tied embeddings. Keep separate evaluation examples and check individual regressions before adopting any trial. Three earlier full-model updates lost previously correct answers and are excluded from this release.

## Explore the components

| Directory | What it contains |
| --- | --- |
| Backprop/Engine | The 24-block core, GPU forward and backward passes, weight layout and Z3R0 source |
| Native | Earlier raw-byte and guard kernels |
| Reasoning, Direction, ReplayProof, Meaning, World | Research kernels and training functions for specialist modules |
| Identity | Multi-party transfer tracking and the Exchange demonstration |
| Cinema | Original Sky Tide scene, audio, detail training and learned motion experiments |

The historical fitting functions refer to separate experimental data. Original training corpora, hosted notebooks, benchmark answer sets, full app, compiler toolchain, user profiles and internal services are outside this release. See [media instructions](MEDIA.md) for runnable examples and [weight records](weights.json) for file hashes. The source includes Z3R0 kernels plus Python and JavaScript hosts. Precompiled PTX is included where needed for the demos.

## Collaboration and license

Open issues with a minimal example, expected behavior, exact tag, GPU and driver. Use synthetic prompts. Keep personal data, credentials, datasets and model binaries out of pull requests. Compare before and after on the same held-out inputs and document any regressions.

The source and weights are available under [PolyForm Noncommercial 1.0.0](LICENSE). Include the license and [required notice](NOTICE) with redistributed copies. This is a source-available research release. Contact LABS by MIWI for commercial licensing.
