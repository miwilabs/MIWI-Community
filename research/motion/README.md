# Replaying the Ascension motion experiment

This trainer predicts the missing midpoint of a joint rotation from four surrounding poses. It uses local Z3R0 kernels, their paired PTX and a Python standard-library host. No compiler, account or external weights are needed. Use 64-bit Python 3.11+ and an NVIDIA driver that accepts sm_75 PTX 7.0. Use trusted local files only. Run from the repository root with checks enabled.

## Smoke test

```sh
python -I -B research/motion/prepare.py
python -I -B research/motion/fit.py
python -I -B research/motion/audit.py
```

The default preparation writes three small synthetic angle sequences under local/. This exercises the same 27 configurations, three seeds and evaluation code. Their errors do not estimate real-world performance. Preserve both local/ and outputs/ outside the checkout before switching datasets, or use a fresh clone. The fitter refuses an existing outputs directory. Do not commit those folders.

## Replay on 96 recorded motions

In a separate clean checkout, run the following commands. Only the first one uses the network. Review the [source terms](https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean/blob/6fb1a0e673f023f44684fd53aeb695e492aa36d5/LICENSE.md) before downloading. The local receipt includes file hashes, counts and rates. Interruptions during downloads can be resumed by repeating the preparation command.

```sh
python -I -B research/motion/prepare.py --cmu
python -I -B research/motion/fit.py
python -I -B research/motion/audit.py
```

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. We used the cleaned BVH conversion from EntVista Studio. This repository contains a list of public source identifiers and checksums. The motion data is separate from the repository license.

## Read the result

* The training input is arranged in 96 channels. Skip three root translations. For each remaining axis use angles at times -h, 0, h and 2h to predict the change at h/2. Express differences in degrees with a single wrap at ±180. A linear midpoint provides the initial estimate. A one-hidden-layer network predicts a bounded residual.
* The split is by performer. There are 54 training, 22 validation and 20 held-out clips. Report raw error and check the wrapped results in outputs/audit.json. Windows overlap. Fixed or nearly stationary joints can make absolute errors look small.
* Compare 8, 14 and 20 inputs, 8, 24 and 48 hidden units and three learning rates. Select the epoch per seed on validation. Freeze the configuration minimizing mean validation RMSE, breaking ties on MAE. Seeds are 42, 137 and 256. The audit reads the winner from outputs/frozen.json, checks its weights and scores each clip.
* Reference on RTX 2070 with 2,035,863 held-out angle targets. Mean RMSE was 2.985 degrees versus 3.179 linear and 3.227 for the cubic control. The learned result improved on linear for 20/20 clips and on both for 19/20. These numbers describe recorded motion interpolation. No character drawing or new video generation was tested.
* Keep any future architecture selection on training and validation clips. Once these test results shape your design, use new performers for a fresh blind result.

## Keep a reversible project record

In a separate project directory, record only small experiment metadata. Revisions are local, unencrypted and append-only. Undo restores the previous object and leaves the audit log intact. Approval is a caller decision. This helper does not authenticate users, sign events or store model tensors.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from core.infinite_cortex import InfiniteCortex
from core.revisions import Revisions

with TemporaryDirectory() as folder:
    history = Revisions(InfiniteCortex(Path(folder) / "demo.db"), "demo")
    first = history.apply(history.state(), {"seed": 42}, approved=True)
    second = history.apply(first, {"seed": 137}, approved=True)
    restored = history.undo(second, approved=True)
    assert restored[1] == first[1] and history.verify() == 3
```

## Separate training correction

The v0.1.0 Backprop host now dispatches one loss-gradient worker per record and one head-gradient worker per final-state component. Earlier calls overran the logical input ranges. No pretrained weights or model defaults are replaced. The tests check these launch counts, without claiming a full 404M training run or an accuracy gain.
