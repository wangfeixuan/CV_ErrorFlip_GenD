# Released Checkpoints

The final Adapter checkpoints are distributed as a GitHub Release asset to
avoid placing hundreds of binary files directly in Git history.

Download:

- [Release page](https://github.com/wangfeixuan/CV_ErrorFlip_GenD/releases/tag/cv-checkpoints-20261206)
- [Checkpoint bundle](https://github.com/wangfeixuan/CV_ErrorFlip_GenD/releases/download/cv-checkpoints-20261206/CV_ErrorFlip_GenD_Checkpoints_20261206.tar.gz)
- Integrity manifest: [`CHECKSUMS.sha256`](CHECKSUMS.sha256)

Bundle SHA-256:

```text
8a1275abe94f1a85853cab1cb6b3f0dee99401f9c7c8db4f47f08cefcf66b5eb
```

## Bundle contents

- 42 `best.pt` files.
- 14 experiment configurations.
- 3 random seeds per configuration: 2026, 2027 and 2028.
- Training history, run configuration, split manifest, aggregate test output,
  and per-video test predictions for each run.

The experiment configurations are:

```text
uniform
clean_only
flip_weighted
flip_hard
consistency
restore
mixed
mixed_full
jpeg_only
resize_only
k1_random
k2_random
k3_random
k4_random
```

Each checkpoint is a small task Adapter and binary classification head on top
of frozen GenD/CLIP features. It does not contain the CLIP ViT-L/14 backbone.
Use the upstream GenD backbone in `data/model.safetensors` when reproducing
inference.

## Checkpoint format

`best.pt` contains PyTorch tensors and the original split mapping, including:

- `state_dict`: Adapter and classification-head parameters;
- `head_weight` and `head_bias`: original GenD head initialization;
- `config`: model and training settings;
- `split_by_video`: source-group-safe train/validation/test assignment;
- epoch and validation-loss metadata.

Load the Adapter with `src.residual_stage2.load_model` or the equivalent
`GenDAdapter.from_pretrained_head` followed by `load_state_dict`.

## Integrity

See `CHECKSUMS.sha256` for SHA-256 hashes of all model checkpoints. Verify the
downloaded release asset with:

```bash
shasum -a 256 -c CHECKSUMS.sha256
```

These files were copied from the AutoDL RTX 4090 work directory after the
experiments completed. The VADE project and its files were not accessed.
