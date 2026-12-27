# MIWI Community

A local workspace for developing MIWI's project memory, reasoning tools and audiovisual experiments. This source-available edition starts with clean history and empty project memory. It runs without an account, API token or server.

**[Noncommercial license](LICENSE)** · [Start contributing](CONTRIBUTING.md) · [Project map](docs/ROADMAP.md) · [Model and training guide](research/ascension-v0.1.0/README.md)

## Start in five commands

Use 64-bit Python 3.11 or newer. Run from the repository root. On Windows, use `py` if that is your Python launcher.

```sh
git clone https://github.com/miwilabs/MIWI-Community.git
cd MIWI-Community
python miwi.py --project film remember "The hero marble is ceramic"
python miwi.py --project film recall ceramic
python miwi.py media tc 120 24
```

The last command returns `00:05:00`. Try the same recall under `--project other`. It should find nothing. The note store is local SQLite in `~/.miwi-community/<project>/`. Override its base folder with MIWI_COMMUNITY_HOME outside your clone. The database is unencrypted. Project separation here is for organization, not adversarial multi-user isolation. Use synthetic notes when testing. Command arguments can appear in shell history.

## Plan a shot and export a mesh

Install NumPy in a separate environment for these optional modules. The core memory and timing tools use the Python standard library.

```sh
python -m pip install numpy
python miwi.py rigs
python miwi.py shot shot.json --frames 96 --fps 24 --beats 12 48
python miwi.py mesh "bronze torus" demo.obj
```

The JSON contains one camera pose per frame, lens and focus values and stereo timeline markers at 48 kHz. Frame 48 lands at sample 96000. The OBJ is procedural geometry selected by keywords. Choose new filenames for each export. These commands plan and model a scene. They do not synthesize a new film.

## Continue with training and Cortex

[Run the motion trainer and reversible Cortex example](research/motion/README.md). The offline smoke test needs no downloads. The separate 96-clip replay uses a pinned public source manifest. This update also fixes two gradient launch counts in the Backprop host. It leaves the original checkpoint files unchanged.

## Try the model research

The [Ascension v0.1.0 snapshot](research/ascension-v0.1.0/) preserves the original mixed research release. Run its instructions from that subdirectory. Download [the matching weights](https://github.com/miwilabs/Ascension/releases/tag/v0.1.0) there, verify the manifest, and keep the weights out of Git. GPU examples need a compatible NVIDIA driver. Media rendering also uses Node.js. See the [media examples](research/ascension-v0.1.0/MEDIA.md).

For new development Ascension covers video and audio. Nexus and Synthesis are working names for conversational and coding research. They are not trained products in this repository.

## What is included

| Directory | Starting point |
| --- | --- |
| core | Infinite Cortex notes, retrieval, backlinks, explicit remember and recall, integer media math |
| cinema | Camera trajectories, optics, beat alignment, surface modelling, mesh export, camera projection and physics |
| shell | Small JavaScript reasoning, language, code-template and scene helpers. Some expect a host callback. Review generated code before use. |
| research/ascension-v0.1.0 | Pinned Z3R0 source, PTX, Python hosts, renderer and original synthetic audio experiments |
| tests | Offline checks for project isolation, deletion, timeline, geometry, templates and arithmetic |

This edition is a starting point for collaborators. It excludes the installed desktop shell, account services, private research data, app distribution infrastructure, the OS image and other applications. The compiled examples are not a general assistant. See [the public Z3R0 project](https://github.com/miwilabs/Z3R0) for separate language work.

## Test

```sh
python -B -m unittest discover -s tests -v
node tests/tools.cjs
```

The three optional cinema checks skip when NumPy is absent. The JavaScript checks only need Node.js. The GPU suite is separate. Development snapshots can fail on unfamiliar tasks. Report reproducible failures alongside successes.

## Terms

Use, modification and redistribution are governed by [PolyForm Noncommercial 1.0.0](LICENSE). Retain the [notice](NOTICE) and nested notices. Contact LABS by MIWI for commercial licensing.
