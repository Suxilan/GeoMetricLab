# Relation-supervised training

[base.yaml](base.yaml) selects `GeoPipeline` with `supervision: relations`.
Supply a relation dataset, compatible loss and a collator such as `PadSubgraphs`.

The collator pads image subgraphs and retains valid-node masks, pair masks and
sample identities. GT decoding defines which pairs are positive, negative or
unknown. Relations do not have to form classes.

## Example: GL3D

[gl3d_supscene_peft_dinov2_scpp.yaml](gl3d_supscene_peft_dinov2_scpp.yaml)
trains PEFT DINOv2 + SCPP. Prepare the [scene data](../../../datasets/README.md#gl3d)
and [DINOv2 repository](../../../third_party/README.md) first.
The recipe uses pretrained weights and one subgraph of up to 128 images per GPU.

Create `local.yaml` in this directory:

```yaml
extends: gl3d_supscene_peft_dinov2_scpp.yaml
optimizer:
  lr: 0.00002
runtime:
  run_dir: results/gl3d_local
  trainer:
    accelerator: gpu
    devices: 1
    precision: bf16-mixed
```

```bash
python -m gmlab.train --config config/gmlab/relation/local.yaml --print-config
python -m gmlab.train --config config/gmlab/relation/local.yaml
```

Set the inherited data paths for your copy. This recipe uses the held-out GL3D
test scenes for checkpoint selection; evaluating those scenes again is not an
independent test.

[u1652_global_circleloss_a6k.yaml](u1652_global_circleloss_a6k.yaml) shows the same
interface with University1652 relation GT and CircleLoss.

## Other input layouts

For modality routing, use the [multimodal base](../multimodal/README.md), set
`supervision: relations` and supply a relation collator. The built-in
`PadSubgraphs` handles homogeneous image tensors; image/point mixtures need
their own collator and batch adapter.

For several sources, use the [joint base](../joint/README.md) and set relation
supervision under `pipeline.task` or in a source's task options.

## Directed dual-SALAD reference

`directed_dual_salad.yaml` composes a shared PEFT DINOv3 ViT-B/16 and independent
SALAD q/k heads with continuous sigmoid supervision. Supply the local pretrained
weight path, image roots and external annotations before training. The formal
recipe uses GPU bf16 mixed precision and n_sub=128; it does not inherit CPU smoke
settings. Both branches consume the same patch map. This explicit baseline uses
SALAD's existing optional-CLS fallback (patch GAP as the global token), rather
than passing the backbone's CLS token. It contains no AdaM component.

Training annotations live in `<gt_root>/<scene>/image_index.json` and `gt.npz`.
The reused folder reader requires image names `<view>/<scene>/<filename>` relative
to dataset_path. Configure views and priority/anchor modalities explicitly; m1,
m2 and m3 are example names only. Directed COO entries include evaluated zeros;
missing edges remain unknown. Sampler hard-negative guidance does not alter GT.

Validation uses `RetrievalImages` with `direct_dbImages.npy`, `direct_qImages.npy`
and `direct_gt.npy`. GT rows contain gallery positions. The q/k streams are
collected together and compared asymmetrically, including R@1% and CMC@1%.
For direct versus auxiliary propagation on the same checkpoint, use two named
`data.valid.sources`, each with the same dataset and preprocessing and its own
`evaluation.bridge` setting (null versus a score/feature bridge mapping).
A dataset containing a separate auxiliary pool must include those manifest rows
and declare `aux_indices` in eval_meta, with auxiliary q/k stream selectors in
evaluation options. The basic two-pool RetrievalImages reader does not invent a
third pool. Named sources report `val/<source>/...` metrics; select the checkpoint
monitor accordingly. No auxiliary GT or training state is inferred.

Validate without loading data or weights:

```bash
python -m gmlab.train --config config/gmlab/relation/directed_dual_salad.yaml --print-config
```

The local synthetic CPU test replaces only the expensive shared backbone and
head widths, retaining real SALAD heads, directed data sampling/collation,
objective binding, Lightning training, both retrieval paths and Top-K export.
It demonstrates wiring, not pretrained-model accuracy or GPU performance.
