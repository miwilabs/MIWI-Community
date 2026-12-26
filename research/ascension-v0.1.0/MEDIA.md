# Media experiments

Run these commands in a scratch copy after extracting and verifying the weights. Each example writes local results and can replace earlier demo outputs. Use the stated working directory. All artwork, score and synthetic voices in these scenes are authored for MIWI.

## Exchange

From the repository root, the following single command reads a story, checks three identity models and creates a new output folder with a film and WAV.

```sh
python -I -B Identity/Final/story.py Identity/Media/story.txt --render ExchangeDemo --width 768
```

Use a fresh folder name each time. The renderer supports three distinct ASCII names separated by ampersands, six numbered transfers of one to three units, and a question matching the starting participant. The supplied timeline can also run separately from the story reader.

```sh
cd Identity/Media
node suite.cjs
python -B render.py 768
python -B audit.py
```

The audit checks the original demo, including its expected score hash. A modified scene needs its own reference checks.

## Sky Tide

From the repository root, build the instrumental mix first. The next stage reads those stems and adds two synthetic vocal registers. The phrase demo uses manually timed English phonemes. These scripts synthesize the original demo, without cloning or sampling a person.

```sh
cd Cinema/Audio
python -B sound.py
python -B voices.py
python -B phrase.py
cd ../Visual
python -B render.py 320 pilot 81
```

For the full scene, continue inside Cinema/Visual. Allow several gigabytes of working space. The raw intermediate is approximately 1.06 GB.

```sh
python -B render.py 1280 base
python -B film.py
node convert.cjs
cd ../Motion
python -B tide.py 42 12
```

Visual/film.py applies the learned detail filter. Motion/tide.py produces a slow-motion cut from the koi shot. The first argument selects seed 42, 137 or 256 and the second selects a start frame from 1 through 21.

## Train the motion filter

After conversion, run these commands in Cinema/Motion.

```sh
python -B crops.py
python -B learn.py
```

The fit uses 36 small training windows and 12 held-out windows from the same four shots. The reported errors compare copying, linear interpolation and predicted midpoints. Generalization to new films is untested. Local training writes Motion-*.miwi in this directory. The demo reads the archived T4 models from Cinema/Results. Keep those separate for comparisons.
