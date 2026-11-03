# Model weights

Download the CaGE checkpoint from [Zenodo](https://doi.org/10.5281/zenodo.23460926)
or install it with the `foundry` CLI:

```bash
foundry install run14
```

`run14` is the default checkpoint for inference. It predicts structures without
confidence scores.

| Checkpoint | Contents | Trained by |
| --- | --- | --- |
| `run14` | Structure model with all five design conditions. | Frank DiMaio |

## Downloads and checksums

Checkpoint DOI: [10.5281/zenodo.23460926](https://doi.org/10.5281/zenodo.23460926).

| File | Size | SHA256 |
| --- | --- | --- |
| [run14.ckpt](https://zenodo.org/records/23460926/files/run14.ckpt?download=1) | 1,423,455,749 B (1.33 GiB) | `8aa680d8ebdb553f3d996ad4dd10292a371e0ef1c5b3c0a4acb760d6a9a267cf` |

For manual downloads, save [SHA256SUMS](https://zenodo.org/records/23460926/files/SHA256SUMS?download=1)
beside `run14.ckpt`, then verify it with:

```bash
sha256sum -c SHA256SUMS
```

## Installing and selecting a checkpoint

```bash
# List the registered checkpoints
foundry list-available

# Install the default checkpoint into ~/.foundry/checkpoints
foundry install run14

# Install into a directory of your choice
foundry install run14 --checkpoint-dir /path/to/checkpoints
```

Select a registered checkpoint by name:

```bash
rf3 fold inputs='models/rf3/tests/data/5vht_from_json.json' out_dir=./predictions ckpt_path=run14
```

You can also pass a local file with `ckpt_path=/path/to/checkpoint.ckpt`.
Name-based lookup searches the colon-separated directories in
`FOUNDRY_CHECKPOINT_DIRS`, followed by `~/.foundry/checkpoints`.
`FOUNDRY_CHECKPOINTS_DIR` is accepted as a legacy environment-variable name.

## Checkpoint contents

The checkpoint contains inference weights and the model configuration. It uses
402-dimensional atom features and supports the five CaGE design conditions.
Per-stream confidence scoring requires a checkpoint with a confidence head,
provided through `ckpt_path=/path/to/checkpoint.ckpt`. `run14` has no confidence
head; `confidence_streams` and `ranking_stream` fall back to the main stream.

The [export script](../models/rf3/scripts/export_release_checkpoint.py) removes
optimizer and scheduler state, replaces internal paths in the configuration, and
retains the EMA weights used for inference. It checks parameter names and shapes
against the model before writing the checkpoint.

To inspect the configuration:

```python
import torch

ckpt = torch.load("run14.ckpt", map_location="cpu", weights_only=False)
print(ckpt["train_cfg"].model.net)
```

`weights_only=False` is needed to load the embedded OmegaConf configuration.

## Training configuration

| Checkpoint | Configuration |
| --- | --- |
| `run14` | [`rf3_run14_invfold.yaml`](../models/rf3/configs/experiment/rf3_run14_invfold.yaml), derived from [`rf3_run14.yaml`](../models/rf3/configs/experiment/rf3_run14.yaml). |

The structure model was trained with the five design conditions.

## Citation

Cite the [CaGE manuscript](../CITATION.cff) and the weight DOI
[10.5281/zenodo.23460926](https://doi.org/10.5281/zenodo.23460926), and specify
which checkpoint you used.
