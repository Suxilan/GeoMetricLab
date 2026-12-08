# Component contracts

GeoMetricLab composes PyTorch models, PyTorch Metric Learning objectives and
Lightning training. YAML declares components; Python callers can inject the same
objects directly. See [installation](INSTALL.md), [training](README.md),
[multimodal inputs](MULTIMODAL.md) and [feature storage](artifacts/README.md).

## Configuration

Recipes contain `model`, `optimizer`, `data` and `runtime`, with optional
global `loss`, `pipeline`, `scheduler`, `evaluation` and `initialization`. A global loss is
required unless every named training source declares its own.
Built-in components use registered short `type` names; external components use
explicit import paths.

## Pipeline routing

`gmlab.pipeline.GeoPipeline` binds Tensor models to label, relation or named GT
contracts. `MultimodalPipeline` handles grouped inputs, including grouping valid
relation nodes without changing GT. Both supply the actual training/inference
adapters used by native `MetricModule`, standalone evaluation and extraction.
`MultiDatasetPipeline` composes one of these task routes with named sources and
finite interleaving. `build_pipeline(config)` constructs the experiment owner;
`resolve_pipeline_route(config, source=None)` resolves the executable task route,
including source-local options. Pipeline-owned validation runs before data/model
construction; native constructors retain validation of their own arguments.
See the [recipe tutorials](../config/gmlab/README.md) and
[extension contracts](MULTIMODAL.md) for configuration.

## Model and retrieval components

Backbones include ResNet, DinoV2, PEFTDinoV2, DinoV3, PEFTDinoV3, ConvNeXt
(DINOv3), SwinTransformer and DepthAnythingV2Backbone. External implementations
and weights remain explicit assets. `pretrained=False` means random initialization.
Depth-Anything uses native attention by default; `native_attention=False` selects
the upstream xFormers path where supported. DINOv2's upstream CPU fallback can
be selected with `XFORMERS_DISABLED=1` before importing the external repository.

Aggregators include Avg, CLS, GeM, SCPP, SuperGeM, BoQ, Salad, NetVLAD,
GhostVLAD, SuperVLAD, CosPlace, EigenPlace, CricaVPR, CFP, SoftPCFP, RegVPR,
DGeM, CGeM, DAME and GGeM. They return `(descriptor [N,D], auxiliary)` and expose
`out_channels`. `DinoAggregation(aggregator=...)` passes DINO's tuple to
CLS-dependent aggregators; patch-only heads use the `patch_tokens` adapter.

`gmlab.rerank.apply_reranking(method, queries, gallery, **options)` accepts
`aqe`, `dba`, `dfs`, `gnn`, `krnn`, or an injected callable. Inputs are finite
`[Q,D]` / `[G,D]` on one device; refinement preserves row order and may change
width. GNN still requires quadratic adjacency storage. No external
GPU-Re-Ranking checkout or CUDA extension is imported. The algorithms reuse
the shared exact-search backend.

`evaluate_retrieval(..., reranking={"method": "aqe", "k": 10})` applies refinement
before ranking, without changing roles or GT. Reranking is opt-in and its
candidate population and parameters belong to the experiment configuration.
`gmlab.retrieval.retrieve(queries, gallery, k=20, reranking=...)` returns actual
ranked gallery positions without requiring GT. Evaluation, result export and
pair construction share this retrieval path. See [RETRIEVAL.md](RETRIEVAL.md)
for online/cache usage and the population dependence of each implementation.

`WeightedSupConLoss` is a PML extension with finite nonnegative `[A,R]`
positive-pair weights. Weights normalize the positive log-probability mean per
anchor; they do not weight the negative denominator. PML retains its forward
lifecycle, distance, reducer, statistics and embedding regularization.
Constructor arguments must match the selected component's signature.

`extends` names one YAML file relative to the declaring file. Mappings merge
recursively; lists and scalars replace their inherited values. Other paths remain
relative to the launch directory. `--print-config` resolves and validates a recipe
without loading samples or model weights.

Each data split declares `dataset`, optional `transform` and native DataLoader
options in `loader`. Named `data.valid.sources` and `data.test.sources` give each
retrieval source its own dataset, preprocessing and protocol. Monitor
names include the source, for example `val/drone2satellite/mAP`.
Example readers live in the checkout's `datasets/train` and `datasets/valid`.
Recipes reference them by Python path, for example
`datasets.train.gl3d.GL3DSubgraphDataset`. Run these examples from the repository
root. Your own installed readers can use their package paths in the same way.
The core library contains shared [dataset utilities](datasets/README.md), not
dataset-specific registrations. Collators use the built-in names `stack_samples`,
`group_samples` or `modality_collate`.

`data.train.sources` declares independent training datasets, loaders, losses and
optional `adapters.batch`/`adapters.embedding` overrides. Source names are route
keys, never GT types. One optimizer updates the shared model and all registered
objectives. The source's native collator constructs its batch; the source adapter
selects model input and criterion arguments. A source-local loss overrides the
global fallback. One step consumes one source, so cross-source pairs are not
inferred. Training metrics use `train/<source>/...`; validation sources remain
independent and checkpoint monitoring selects one explicit metric. Python callers
use `TrainingSource(criterion, batch_adapter, embedding_adapter)` records from
`gmlab.training.module`. A single legacy criterion is normalized into one default
record, preserving its existing checkpoint parameter keys. Named sources keep
their own registered criterion parameters; both use the same step execution.
Per-source step curves contain only that step's active source, emitted directly
to the injected Lightning loggers; epoch curves use native Lightning aggregation.

The joint GL3D/U1652 recipe uses MultiSimilarityLoss for GL3D and CircleLoss
(`m=0.4`, `gamma=80`) for U1652; each retains its configured ranking auxiliary.
It validates four separately named retrieval protocols every five epochs and at
the final step: GL3D, University1652 drone-to-satellite, SUES-200 mixed-height
drone-to-satellite and DenseUAV all-height drone-to-satellite. Only GL3D mAP
selects checkpoints. `datasets.valid.uav.sues200_retrieval` also accepts
`height: 150/200/250/300`; it and `datasets.valid.uav.denseuav_retrieval` accept
`direction: satellite2drone` for the reverse protocol. Existing JSON annotation
checksums and GT are verified; no training dataset is constructed for independent
evaluation. These held-out protocols used during training are not an untouched
final test set.

`GeoDataset.sampling_multiplier` defaults to 1.0 and supports positive finite
fractions. A 0.5 multiplier takes a shuffled half-round; 1.5 takes one complete
round and a new shuffled half-round. Half-rounds in consecutive epochs are
independent selections, not complementary halves. `shuffle: false` preserves
the reader's deterministic base order. One `GeoEpochSampler` consumes the
Dataset's `epoch_requests`; grouped readers override a base round, not multiplier
or rank-partition logic. Its `distributed_sharding` declaration identifies
rank-aware samplers without a reader-type whitelist. Adaptive partial-scene
plans with unequal scene exposure are rejected because the budget can vary.
Each source's effective DataLoader length,
including batch size, rank partition and `drop_last`, defines its epoch budget.
The shared training loader interleaves those budgets deterministically and logs
planned batches, completed batches and source shares. Sampling exposure does not
change loss weights. Multi-rank training requires rank-aware source samplers;
source-specific parameters require DDP unused-parameter detection. Declare
`strategy: ddp_find_unused_parameters_true` explicitly for multi-source DDP;
the runtime validates the actual DDP model without rewriting strategy selection.
This conservative strategy supports conditional or trainable source objectives;
it does not imply that a shared-encoder recipe has any source-specific head.

Named source loader seeds are derived from the runtime seed and stable source
name, independently of mapping order. Explicit sampler `seed: null` inherits the
loader seed; an integer override remains authoritative. The revised local-RNG
plans are deterministic under this version, but are not promised to reproduce
the historical scene sampler's exact permutation.

For a named training recipe, `runtime.experiment_name` derives
`results/gmlab/<experiment_name>` and the SwanLab experiment name. An explicit
`runtime.run_dir` remains available for callers that need another location.

Standard recipes need no manual batch/output conversion section. Collators declare
`batch_format`; training assembly selects its processor. `PadSubgraphs` declares
padded scene graphs; `stack_samples` declares flat labelled rows; `group_samples`
declares modality-grouped rows. External Python callers can still inject processors
into `MetricModule`. Tensor outputs, GeoEncoder tuples and explicit `embeddings`
mappings share descriptor selection; multi-output objectives select named outputs.

`--dev` runs one batch per native Lightning loop; `--dev N` runs up to N.
Model, sampling, transforms, batch size, devices and precision stay as configured.
Tracking, checkpoint saving and early stopping are disabled. Partial validation
runs inference but does not report full-collection retrieval metrics. Each run
writes its record under a fresh `<run_dir>/dev/run-*` directory. `--dev --print-config`
shows the execution overrides without constructing datasets or creating outputs.

## Inputs and supervision

Inference datasets provide model inputs and stable row indices. Query/gallery
membership and retrieval GT belong to dataset metadata; pure extraction needs
neither labels nor GT. Data components own static identities, annotations,
sampling and transforms, never optimizers or online GPU queues.

Descriptor tensors have shape `[N,D]`. Class labels have shape `[N]`; native PML
`indices_tuple` values index descriptor rows. Relations retain their own knownness
and positive/negative masks. A non-transitive relation graph is not a class label.
SupScene inputs use `[B,N,C,H,W]` images, `[B,N,N]` overlap and explicit valid-node
masks. Missing edges within the existing scene GT mean negatives; absent relations
between different subgraphs are resolved from the registered full-scene GT
when available; otherwise they remain unknown. Cross-scene negatives
require reliable identities and the Dataset exclusivity declaration. SubgraphDataset
provides this declaration; its recipes do not need an exclusive_scenes switch.

`GeoMetricLoss` combines injected primary, additional metric and auxiliary
objectives with explicit weights. Independent GT is routed to each objective;
one target never supplies missing labels or relations for another. Model tensors
retain gradients for objectives; logging consumes detached values.

Objectives declare the same-name supervision fields they consume, so ordinary
single-GT recipes configure the objective directly. `BoundObjective` is available
for explicit named output selection or remapping independent GT fields; it is not
needed for identity mappings. Overlap ranking uses PML with within-subgraph
triplets and a rank-local mean. It has no backend or distributed switch. DDP still
averages parameter gradients. At an exactly zero hinge, PML's zero subgradient
differs from PyTorch margin_ranking_loss; this boundary is part of its semantics.


`PMLObjective` (`gmlab.losses`) evaluates one native PML loss on supervision
that is already selected: labels, explicit tuples or pair weights. It performs no
mining and no cross-rank gathering. `MetricObjective` (`gmlab.training`) is the
training objective: it binds relation GT, prepares local or distributed
candidates, runs an optional native or relation-aware miner, then executes the
selected PML loss. Use `PMLObjective` for already prepared inputs or standalone
use; use `MetricObjective` inside training recipes.

`MetricObjective` prepares candidates and executes the selected PML loss.
Pair weights and objective weights have different meanings. Supported pair
weights are finite nonnegative `[N,N]` tensors in local descriptor order;
distributed labels-only weights cannot describe missing cross-rank candidates.
Explicit tuples preserve their declared candidate coverage. PML's efficient
distributed mode is not an exact global-batch gradient guarantee.

## Models and named outputs

Models compute features independently of dataset names. `NamedBranches` explicitly
composes shared or separate encoders, heads and postprocessing; input routes select
which branches run. A modality need not own a tower and need not execute every head.
See [multimodal configuration](MULTIMODAL.md) for routing and stable row order.

A global output stream declares shape `[D]`; a fixed spatial stream declares
`[C,H,W]`. Published tensors retain the original sample indices. Token grids need
explicit height, width and special-token counts; variable grids are not supported
by fixed-shape storage. Output position, normalization and whitening are explicit
parts of the stream contract.

Whitening may be an offline-fitted affine or a trainable layer. Fitted artifacts
must identify their source model state, preprocessing, output space and mount
location. Validate source compatibility before assembly; arbitrary subclasses and
unverified forward implementations do not inherit a mounting guarantee.

## Training and resource ownership

`gmlab.training.runtime.fit` returns a native Lightning Trainer. Its
`trainer_options` are native options; callbacks and optimizer/scheduler factories
remain explicit components. `initialization.checkpoint` initializes a new model;
`runtime.resume` restores the training graph's checkpoint state. These modes are
mutually exclusive. Model-only weights cannot restore optimizer state.

`logger=False` disables tracking. An injected logger is borrowed; a configured
logger or default SwanLab logger is owned and finalized by the entrypoint.
Validation can follow the native schedule, require a final-step result or force
that result. Optional testing explicitly selects current, best or last weights.
The multi-source loader checkpoints its source cursor and DataLoader generator
starts. Resume re-reads and decodes the completed prefix to reproduce the
iterator's progression; it is not a seek operation. Avoiding that work requires
a sampler/worker augmentation-state contract and is not implemented here.
Deterministic, zero-worker mid-epoch replay, including gradient accumulation
and learning-rate scheduler state, is tested; worker prefetch,
random augmentation state and arbitrary custom sampler state are not guaranteed.
Other loaders retain their existing checkpoint boundaries. No per-rank RNG
restoration is implied.

Shared early stopping can be configured as `runtime.early_stopping`, a mapping
of native Lightning `EarlyStopping` arguments (without `type`). Recipe
inheritance merges mappings recursively but replaces lists, so this mapping
inherits independently of `runtime.callbacks`: experiment-specific observers do
not remove it. Set it to `null` to disable it. Do not also add an
`EarlyStopping` to `runtime.callbacks`. Patience counts validation checks, not
epochs. `StopAfterEpoch(epoch)` stops after a completed one-based epoch while
the learning-rate schedule keeps its configured horizon.

## Feature extraction and precision

`gmlab.extraction.extract_features` accepts a model and native sequential
DataLoader with stable sample/preprocessing identities. It produces named stream
records; `extract_global_features` is the global descriptor convenience API.
`run_extraction` constructs these inputs from configuration. See the
[producer and reader API](artifacts/README.md#public-producer-and-reader-apis)
for runnable examples, record fields and indexed reading.

The model is moved to the requested device and left there; module training flags
are restored. Caller-owned loaders, datasets and stores are not closed or
reconfigured. Extraction does not restore generator, sampler, dataset or worker
state/cursors. Successful
cache publication and reuse persist. Features from separate datasets remain
separate immutable objects; consumers may select compatible objects together.

Offline extraction defaults to FP32. AMP and CUDA TF32 are explicit computation
policies; storage dtype only controls conversion when writing features. FP32
storage cannot make AMP computation equivalent to FP32 inference. Ordinary and
cached evaluation comparisons must use the same computation policy. Runtime
contexts restore temporary backend settings. Hardware, batch size and workers are
execution records, not independent cache-reuse barriers.

GeoDataset.geo_id(group) creates a portable namespace/group identity. Readers
must use stable source keys, not rank-local or batch-local positions. GL3D uses
scene names within identity_namespace; unrelated collections reusing those
names need distinct namespaces. University1652 uses source_scope (dataset_name
by default), class names for GeoID, and relative image paths for sample identity.
Replicas must share namespaces; unrelated sources must not share them.
GeoID is not automatically a class label. Native class-dependent losses retain
real labels and reject relation-only supervision. ClassDatasetCollection combines declared class vocabularies into one contiguous
label mapping for native metric and proxy losses.

Subgraph recipe assembly binds a read-only GT query using the collator's declared
thresholds. Each relation value carries its source and threshold identity, so a
query cannot silently replace another named GT. Explicit Python composition can
use bind_dataset_relations(criterion, loader) from gmlab.training.recipes.
Native relation mining currently supports MultiSimilarityMiner, PairMarginMiner,
TripletMarginMiner, BatchEasyHardMiner and BatchHardMiner. Other miners require
a verified mine_candidates extension; unsupported combinations fail explicitly.

ClassDatasetCollection accepts dataset instances or component specifications.
Each source must expose class_geo_ids in its local label order and return
canonical items containing rows. University1652 supplies this declaration;
scene-only datasets do not. Each source owns its transforms and sampling.
The collection preserves physical sample identities and remaps only class labels.
Its num_classes supplies the class count for native proxy losses, while
class_geo_ids records the ordered vocabulary. Source reordering does not change
labels. Adding or removing classes can change labels; restore proxy weights only
with the same vocabulary or an explicit weight remapping. Unrelated collections
of the same reader must declare different identity namespaces/source_scope.

```python
from gmlab.datasets.utils.classification import ClassDatasetCollection
from gmlab.datasets.utils.samples import stack_samples
from torch.utils.data import DataLoader

training_data = ClassDatasetCollection([first_dataset, second_dataset])
loader = DataLoader(training_data, batch_size=8, collate_fn=stack_samples)
# PML receives the resulting batch["labels"] directly.
```

Full Lightning training checkpoints persist the ordered class_geo_ids vocabulary.
Training resume rejects missing or changed vocabularies, including reorderings
with the same class count. Historical checkpoints without that metadata cannot
be resumed against a declared vocabulary; model-only initialization is a separate
operation and does not restore the criterion or optimizer state. Independent
inference without a training vocabulary does not enforce this training check.

SubgraphDatasetCollection composes scene datasets using their existing GeoIDs
and one shared query domain. Sources own their transforms and sampling; use a
normal DataLoader over the collection with PadSubgraphs. Different source
namespaces prevent coincident local scene names from colliding. Shared GeoIDs
are allowed only when node ordering and sparse GT agree. The collection queries
all registered sources even when a rank's local batch contains only one source.
All children use the collator's overlap thresholds and exclusive-scene contract.

For independent GT definitions, a Dataset may expose
relation_resolvers(**relation_options), returning queries with distinct keys.
Recipe assembly registers each query. Each RelationSupervision.source selects
its matching query; BoundObjective routes named supervision without rewriting
it. Unregistered sources and contradictory observations fail explicitly.
This does not synthesize class labels from graph GT or merge independent GTs.

When a miner is enabled, MetricObjective reports candidate and selected positive/
negative pair counts plus miner/rate. Counts use unique directed
pairs, projecting triplets onto their positive/negative edges; the rate is not a
triplet occurrence ratio. Empty candidate sets report zero. Distributed mining
reports the gathered candidate domain. Epoch aggregation follows the normal
Lightning batch-weighted scalar averaging, not a ratio of epoch-wide totals.
Additional objectives retain these reports under their objective names.

Datasets with independent class GTs can declare class_vocabularies, mapping each
supervision name to its ordered tuple of class GeoIDs. Recipe assembly records
these vocabularies in full training checkpoints and checks every declared entry
on resume. Providers must declare all class-supervised vocabularies; the runtime
does not infer class semantics from integer tensors or graph identities.

## Exact retrieval search

`gmlab.search.exact_search_chunks` serves retrieval evaluation and pair building.
Experiment YAML does not need backend, threshold, GPU preference or tie-order
settings. The shared code defaults to automatic exact search: above 4000 gallery
rows it prefers a GPU FAISS Flat index, falling back to CPU FAISS and then CPU
PyTorch when unavailable or constrained. Small galleries use PyTorch directly.
Native backend ordering is the default for equal scores. This is exhaustive
search; no approximate index is selected implicitly.
Backend selection and failures are logged. Features and index storage still
scale with gallery size; query chunks bound temporary score/result storage.
Full mAP requires all gallery ranks, so GPU FAISS large-k limits can cause CPU
fallback. Search operates on FP32 descriptors; extraction precision is separate.
Low-level Python callers can explicitly request historical PyTorch ordering or
stable index ordering for comparisons; these pin PyTorch and are not required
experiment settings. Historical result records retain their original policy.

`gmlab.retrieval.topk_neighbors` adapts self-search to COLMAP pair construction
and uses the same automatic policy. The pair CLI prefers GPU by default;
`--no-prefer-gpu` disables GPU selection. Vocabulary assignment in classical
VLAD tools owns its existing index lifecycle and is not retrieval ranking.

## Optimizer learning-rate multipliers

`optimizer.lr` is the base learning rate. Each prefix-selected group may declare
an absolute `lr` OR `lr_scale`, never both. A scale requires an explicit base rate;
zero is allowed, but does not disable gradient computation. Unselected trainable
parameters use the optimizer defaults. Prefixes refer to the Lightning module,
including `model.` or `criterion.`; overlap and empty matches are errors.

```yaml
optimizer:
  type: AdamW
  lr: 0.0001
  weight_decay: 0.01
  groups:
    - name: backbone
      prefixes: [model.backbone]
      lr_scale: 0.1
    - name: gem_power
      prefixes: [model.aggregator.p]
      lr_scale: 10.0
      weight_decay: 0.0
```

Scales resolve once into native optimizer parameter groups. Native schedulers and
checkpoint restoration then own the rates; resume does not reapply multipliers.
Multiplicative schedules retain their ratios. A cosine scheduler with a common
absolute `eta_min` does not retain exact ratios near its floor; use `eta_min: 0`
if exact proportional rates are required with `WarmupCosine`.

`GeM` defaults to the official `clamp(x, eps)` power mean with an unconstrained
shared exponent. Its gmlab adapter returns `(descriptor [B,C], {p: [1,1,1]})`.
Use `mode: signed` to pool positive and negative magnitudes separately with the
shared exponent and subtract the results. This replaces the `abs` mode.
Use the original operator to reproduce descriptors from an `abs` checkpoint.
Recompute cached descriptors when changing the pooling operator.
See the [GeM operator documentation](models/aggregator/README.md) for the formula.

Keep the exponent away from zero. The official shared-p optimizer uses a 10x
learning rate and zero decay. The multiplier remains an explicit experiment
choice.

## Parameter, auxiliary-output and image observations

`TensorMonitor` is an opt-in native Lightning callback. It logs mean/min/max/std
of selected parameters, their gradients and forward outputs. It never adds a
loss, changes an output, or runs a second model forward. For GeM:

```yaml
runtime:
  callbacks:
    - type: TensorMonitor
      every_n_steps: 50
      parameters:
        pooling_p: model.aggregator.p
      outputs:
        pooling_p:
          module: model.aggregator
          selector: [1, p]
          broadcast_batch: true
```

Curves include `observe/parameter/pooling_p/mean`,
`observe/gradient/pooling_p/mean`, `observe/gradient/pooling_p/present` and
`observe/output/pooling_p/mean`. Parameters are recorded at training start and after
selected optimizer steps; gradients are sampled after AMP unscale, before
clipping/step. A missing gradient reports `present=0`, not a fabricated zero.
For DGeM, omit the parameter selection and keep the auxiliary-output selection:
its p is a predicted [B,1,1] Tensor, not a standalone parameter. Arbitrary module
outputs/intermediate features use the same index/key selector. Observations are
global interval statistics over all training forwards and ranks, including all
accumulation microbatches. Mean/std use element counts, while min/max use global
extrema, not averages of batch extrema. Epoch end emits any remaining interval.
`count` records observed elements (sample-group values for grouped p), not unique
images. For shared GeM p, `broadcast_batch: true` weights each forward by its input
batch size; omit it for dynamic outputs. Validation and backward recomputation
are excluded. Partial intervals restart on resume. Parameter/gradient summaries
remain rank-zero snapshots. Conditional outputs can be absent on some ranks.
Only detached FP64 moments survive a hook; communication occurs at emission.
Cleanup also runs on failure. These diagnostics are sent directly to native loggers (including
CSV and SwanLab), not the default console or checkpoint-monitor metric namespace.

Image logging already uses `ValidationMedia`, now also available by short type:

```yaml
runtime:
  callbacks:
    - type: ValidationMedia
      render: my_package.visualization.render_retrieval
      every_n_epochs: 1
      max_items: 4
      key: val/retrieval_images
```

The renderer is an importable function or a Python callable with signature
`render(batch, outputs, max_items) -> (images, captions)`. It receives detached
CPU tensors from the existing validation step. It should limit work to max_items
and return the same number of images/captions. Images go to compatible logger
`log_image` methods (including SwanLab); a scalar-only CSV logger cannot store
images. Rendering is skipped during sanity checking, on nonzero ranks, or without
a compatible sink. Optional `source` selects a named validation loader. This is
validation media, not automatic logging of every training image. Additional media
such as tables/audio use native logger APIs from injected callbacks; no universal
media conversion or task-specific rendering is imposed on models or losses.

## DAME official-code conformance

`DAME` adapts the authors' `DAME_var`, rather than filling in missing details
from the paper. The pinned source is:
https://github.com/scape-research/DAME-WEB/blob/aefe876c80f36fad02221e98c027afcadb77e230/lib/TYY_DAME_model.py

Code author: Tsun-Yi Yang. Paper: Yang, Nguyen, Heijnen and Balntas, *DAME WEB*,
ICCV Workshops 2019. The adaptation retains GPL-3.0 in LICENSES/DAME-WEB.txt
and attribution in NOTICE. It is not covered solely by the root MIT license.

The following details match upstream:

- Raw spatial sample variance, with N-1 divisor (`correction=1`).
- One C->1 FC layer. Weights start at zero; bias is `(ini_p-1)/delta_scale`.
- `p = 1 + delta_scale * sigmoid(alpha * fc(variance))`.
- Defaults: delta_scale=4, ini_p=3, alpha=1. Initial p is about 3.489837,
  not 3. The sigmoid's inverse is deliberately NOT used to "fix" upstream.
- Raw inputs clamped at 1e-6, powers, native average pooling, reciprocal power.
  There is no abs option, LayerNorm, hidden MLP or forced FP32/cast-back path.
- FC state dict names match upstream. The surrounding encoder owns normalization.

Adapter differences: accept `in_channels` instead of `ch`, return `[B,C]` plus
`{"p": [B,1,1]}` instead of a bare `[B,1]` p Tensor, and reject spatial size
N<=1 instead of producing undefined sample variance. Noncontiguous inputs are
accepted through flatten. Native AMP follows the installed PyTorch operations;
this is not a claim of reproducing the authors' 2019 runtime bit-for-bit.
Conformance tests use an extracted, otherwise unmodified upstream class and
compare initialization, outputs and gradients, including nonzero trained head
weights, float32/float64 and CPU BF16 autocast.

Only the pooling operator is adapted. Backbone freezing, training objectives,
normalization and whitening remain external pipeline choices. Using this
component alone does not reproduce the full DAME-WEB training or compression
protocol. A component configuration with upstream defaults is:

```yaml
type: DAME
delta_scale: 4.0
ini_p: 3.0
alpha: 1.0
```

The encoder injects `in_channels`. Configure it explicitly when constructing
this component directly in Python.

## Static grouped GeM

`GGeM` independently implements the pooling equations in Ko et al., *Group
Generalized Mean Pooling for Vision Transformer*, using Appendix B.1,
Algorithm 1: https://arxiv.org/abs/2212.04114v1.

```yaml
type: GGeM
groups: 12
p: 3.0
eps: 1.0e-6
mode: clamp
```

Input is `[B,C,H,W]`, with C divisible by `groups`; the encoder injects C as
`in_channels`. Each group has one static trainable exponent. Channel c uses
exponent `c % groups`, following the appendix's interleaved reshape rather than
the main text's contiguous-group description. These groups do not necessarily
correspond to transformer attention heads.

The output is `(descriptor [B,C], {p: [B,groups,1]})`. Shared group exponents are
expanded across images for observation; `broadcast_batch` is not needed.
`mode: clamp` follows the published operator; `mode: abs` is an explicit
magnitude-input adaptation. Native autocast and dtype promotion are retained.
As with GeM, exponents are unconstrained during optimization and must remain
away from zero. Optimizer learning-rate multipliers are explicit recipe choices.

### Directed static scene relations

`SceneGraph(..., directed=True, missing_as_unknown=True, weight_field="weight")`
keeps outgoing COO edges, including explicit zero scores. Weights must be finite,
are clipped to `[0, 1]`, and duplicate edges use their maximum.
`dense_relations(indices)` returns float32 scores and boolean known masks `[N,N]`;
missing edges and repeated physical images are excluded. Defaults retain symmetric
missing-as-zero annotations. `neighbor_lists(direction="out" | "in" | "both")`
selects edge orientation.

`SceneRelations.resolve(scene_ids, sample_ids)` returns `(scores, known, positive,
negative)` on the input device; cross-scene entries remain unknown for the training
exclusivity policy. Its `provenance` records each graph's annotation semantics.
The existing callable interface still returns only positive and negative masks.

`SubgraphDataset` readers can pass `graph_options` into `SceneGraph` construction.
The University1652 reader exposes these options and arbitrary configured `views`.
Items carry `pair_mask`; `PadSubgraphs` preserves it and aligns continuous scores
and opaque modality strings in top-level `supervision["scores"]` (float32 `[M,M]`,
zero where unknown) and optional `supervision["modalities"]` (a tuple of `M` strings
in valid-row order). `RelationSupervision` retains only binary masks and identity
metadata; objectives consume continuous scores and modalities through explicit
bindings.

`PrioritySubgraphSampler` accepts ordered `modality_priority`, matching
`modality_quotas` (integer caps or `None` for remaining capacity), and optional
`pos_th`, `hard_neg_th`, `hard_neg_ratio`. Missing modalities consume no budget;
subsequent modalities fill within their caps. Selection uses outgoing known GT
from earlier modalities by default. Optional `anchor_modalities` must be a unique
subset of `modality_priority`; when set, only selected nodes of those modalities
classify candidates. Missing anchors leave ordinary candidate selection in effect.
Known negatives reserve `floor(quota * hard_neg_ratio)`
slots when available; positives then negatives precede other candidates.
Sampling never duplicates nodes. Pass a NumPy `rng` to reproduce a selection, or
use the default worker-seeded NumPy state.

### Directed continuous objectives

`BoundObjective(outputs={"query": "q", "key": "k"}, arguments={"relations":
"relations", "scores": "scores", "modalities": "modalities"}, objective=...)`
binds two floating model outputs with matching leading row counts. `outputs`
is mutually exclusive with `output`; output argument names cannot collide with
supervision argument names. Selection preserves each tensor's autograd graph.

`DirectedRelationObjective(loss={type: SoftSigmoidLoss, reduction: per_row})`
accepts aligned `query` and `key` `[M,D]`, binary `relations`, continuous `scores`
`[M,M]` and optional `modalities` (M opaque strings). Scores and modalities remain
explicit top-level supervision keys; they are not fields of `RelationSupervision`.
`bind_dataset_relations` binds the same source-scoped `SceneRelations` queries
through `BoundObjective` and `GeoMetricLoss` compositions.

Both `MetricObjective` and `DirectedRelationObjective` use shared candidate
collection and authoritative full-graph resolution. The resolver preserves known
neutral scores, unknown directed edges and observed zeros, and rejects local GT
contradictions. Only `exclusive_scenes=True` enables cross-scene negatives; equal
physical `(scene_id, sample_id)` candidates are excluded. Gathered modalities keep
rank order; all ranks must consistently provide or omit modality metadata.
Arbitrary strings require a small object gather because Lightning's injected
`all_gather` transports tensors. Descriptor gathers continue to use the injected
Lightning runtime when available, with PyTorch transport for independent use.

`MetricObjective(query=q, key=k, relations=...)` (also `embeddings`/`ref_emb`)
runs native PML losses/miners over two aligned streams with explicit relation GT.
The labels/explicit-tuples entry point retains its existing single-stream path.
PML's native `ref_emb` executes the loss math; nontransitive graphs are not labels.

`SoftSigmoidLoss` is independently usable in PyTorch, without training imports.
It consumes `query [A,D]`, `key [R,D]`, `targets [A,R]`, boolean `known [A,R]`,
optional nonnegative `pair_weights`, and optional modality names (use
`ref_modalities` for a rectangular candidate set). Its default similarity is
`exp(logit_scale) * normalize(query) @ normalize(key).T + logit_bias`.
`init_logit_scale=10`, `max_logit_scale=100`, `init_logit_bias=-10` configure
log-parameterized scale and bias. `learnable_scale` and `learnable_bias` default
to true; fixed values are checkpoint buffers. Computation disables autocast and
uses FP32. Known targets must be finite probabilities; unknown targets are zeroed
before BCE. Empty supervision returns a differentiable zero connected to both
streams, scale and bias. Detached telemetry includes `logit_scale` (the actual
clamped scale), `logit_bias`, `active_pairs`, `pos_mean_sim` and `neg_mean_sim`.

The reductions are `mean` (weighted known pairs), `per_row` (mean of nonempty
weighted row means), `pos_neg_balanced` (mean of active target partitions above
and below `pos_threshold`, default zero), and `per_modality_pair` (sample-weighted
mean within each ordered modality pair, then a modality-weighted group mean).
`modality_pair_weights={"m1->m2": 1, "m2->m1": 0.5}` can be configured on the
training wrapper or standalone soft loss. Unspecified pairs default to zero when
a mapping is supplied and one otherwise; `default_pair_weight` overrides that
choice. Zero-weight pairs contribute no loss or gradient. In the group reduction,
modality weights mix group means once, without giving dense groups extra weight.
Configuring a modality map on the loss and explicit modality settings on its
wrapper simultaneously raises ValueError.
Explicit local sample pair weights are gathered as rank blocks; unprovided
cross-rank weights remain zero even when the full graph supplies those relations.

An injected soft `nn.Module` replaces only tensor math: its callable receives
`query, key, targets, known` and keyword inputs `pair_weights`, `modalities`,
`modality_pair_matrix`, and returns a mapping with scalar `loss`. It owns its
normalization and mathematical parameters. The wrapper owns gathering, GT lookup,
identity exclusions and configured modality-pair matrix construction.

Each rank evaluates the same global scalar without a world-size multiplier.
Differentiable gather sums remote contributions to the local embeddings, so their
raw gradients are world-size times the single-global-batch slice. DDP's parameter
averaging cancels that replication; model and loss parameter gradients match the
single-process global objective. Unequal/empty local row counts are supported.
This CPU/gloo evidence does not replace GPU/NCCL/AMP acceptance at standard scale.

### Multi-stream retrieval and auxiliary propagation

`GeoPipeline(retrieval_outputs=["q", "k"])` selects a mapping of finite floating
`[N,D]` descriptors in input row order. The option is mutually exclusive with
`retrieval_output`; stream names are unique. `MultimodalPipeline` inherits the
same output selection. Each stream can have its own descriptor width, although
query/gallery roles compared by retrieval must use compatible dimensions.
`inference_identity` includes the selected streams; omitting the new option
retains the existing single-stream identity. The existing explicit feature-stream
export interface remains independent of retrieval selection.

`MetricModule` predict/test/validation and `evaluate_records` accept either one
Tensor or named streams. CPU validation records retain manifest indices and align
all streams independently, including distributed sampler duplicates. Every record
must declare the same stream names; missing rows, inconsistent duplicate features
and mixed schemas fail on every rank. Named evaluation sources can share the same
model and dataset while declaring different stream selections or fusion options.

`evaluate_retrieval(embeddings, query_stream="q", gallery_stream="k", ...)`
compares those streams from a manifest-aligned mapping. Tensor inputs retain the
single-stream protocol and reject query/gallery stream selectors. Query/gallery
indices address manifest rows; GT still addresses gallery positions. Retrieval
uses cosine similarity or negative Euclidean distance, with the established
normalization, tie and chunk policies. `percent_k_values=[1.0]` adds `R@1%` and
`CMC@1%` at `max(1, ceil(0.01 * G))`, where G is the declared gallery size.
As before, R is positive coverage and CMC is any-positive hit rate; they need
not be equal with multiple positives. Standard metrics remain percentages.

`extra_metrics` accepts a sequence or named mapping of callbacks. Each receives
`RetrievalContext` and returns a mapping of distinct finite scalar metrics. Names
cannot overwrite standard metrics or another callback's results. The context has
CPU `query_indices`, `gallery_indices`, `positive_sets`, per-query `rankings` and
matching `scores`, plus optional caller `metric_metadata`. Rankings use gallery
positions after self exclusion. Empty-GT query rows are retained in the context;
callbacks choose their own validity policy. Custom units are not rescaled.
Enabling this hook collects O(Q*K) ranked indices/scores, including the full
ranking when `full_ranking=True`; the default path does not collect that context.

`retrieve_chunks(..., return_scores=True)` yields `(offset, positions, scores)`;
the existing default remains `(offset, positions)`. Scores correspond to the
refined descriptors if reranking was enabled. `export_topk(path, query_indices=...,
gallery_indices=..., topk_indices=..., topk_scores=...)` writes these four arrays
to NPZ without a new search. `topk_indices [Q,K]` contains gallery positions;
`gallery_indices[topk_indices]` recovers manifest rows. Scores are finite,
descending, higher-is-better values (cosine or negative Euclidean distance).
The caller owns self exclusion and export filename selection.

`aux_indices`, `aux_query_stream` and `aux_gallery_stream` declare an aligned
auxiliary pool. Auxiliary stream selectors default to the direct query/gallery
selectors. `bridge=None` evaluates direct retrieval even if auxiliary metadata is
present. A bridge mapping configures `mode: score` or `mode: feature`, `top_k`,
`temperature` and `alpha`. The built-in strategy takes top-K query-to-auxiliary
neighbors, softmaxes their affinities divided by temperature, then propagates
auxiliary-query descriptors toward gallery descriptors. Score mode combines
`(1-alpha)*S_QG + alpha*W_QA*S_AG`; feature mode normalizes
`(1-alpha)*q + alpha*W_QA*q_aux` before the ordinary search. `alpha=0` returns direct scores in score mode or direct descriptors in feature
mode; cosine descriptors are normalized, while L2 retains their scale. L2
feature fusion also preserves the fused descriptor scale. No GT or concrete modality names affect fusion.

A custom bridge callable receives `(queries, gallery, aux_query, aux_gallery,
metric=...)` and returns either a finite `[Q,G]` score matrix (larger is better)
or a pair of descriptor tensors preserving query/gallery row order. Score-mode
rankings use PyTorch with the declared tie policy; descriptor outputs use the
normal exact-search backend. Bridge and descriptor reranking cannot be enabled
simultaneously, avoiding an implicit ordering of the two transformations.
The built-in bridge is an opt-in dense reference: affinity, auxiliary/gallery
and query/gallery matrices scale with pool sizes. It does not change the default
chunked direct-search memory contract or claim large-gallery throughput.


The public `config/gmlab/relation/directed_dual_salad.yaml` reference composes
PEFT DINOv3, independent SALAD q/k heads and the directed objective. Its patch-map
adapter uses SALAD's patch-GAP global-token fallback explicitly. See the relation
recipe README for external annotation/weight prerequisites and named bridge
validation sources; the CPU synthetic wiring test is separate from that GPU/AMP
reference configuration.

### Offline dual-stream convenience paths

`gmlab.evaluate --extract` also supports `pipeline.retrieval_outputs` without an
`artifacts` section. It exports each selected global stream using the existing
verified producer into `<output-name>.streams/stream-<ordinal>/features.h5`, with separate
sidecars and a top-level `streams` mapping in the requested JSON record. Selection,
model state, input adapter, preprocessing and numeric execution remain recorded.
No descriptor width, normalization or whitening setting is guessed. This bounded
convenience path repeats model inference for each stream; use explicit
`artifacts.streams` for a single shared forward with declared shapes/semantics.
Single-stream extraction retains its existing filename and record structure.

`tools/retrieval/retrieve.py` accepts `--aux-record`, `--aux-query-stream`,
`--aux-gallery-stream` and `--export-topk`. Configure `bridge` in the same YAML as
`search` (mode, top_k, temperature, alpha). Auxiliary stream names default to the
query/gallery stream names. Both auxiliary streams must have identical ordered
image names. Input records are verified by the public feature reader; bridge math
is the same `bridge_retrieval` function used in live evaluation. Auxiliary options
without bridge configuration and bridge combined with reranking are rejected.

For example, using three independent multi-stream extraction records:

```bash
python tools/retrieval/retrieve.py \
  --query-record query.json --query-stream q \
  --gallery-record gallery.json --gallery-stream k \
  --aux-record auxiliary.json --aux-query-stream q --aux-gallery-stream k \
  --config bridge.yaml --topk 20 --output ranked.jsonl --export-topk ranked.npz
```

```yaml
search: {metric: cosine, tie_break: index, chunk_size: 128}
bridge: {mode: score, top_k: 10, temperature: 0.1, alpha: 0.5}
```

The JSONL metadata includes both verified auxiliary stream records when enabled.
NPZ query/gallery indices address their respective input record row spaces;
`topk_indices` are gallery positions, and matching scores are higher-is-better.
Image names remain in JSONL. Pools are explicit: no GT or self-exclusion policy is
inferred from names. Export retains O(Q*K) results; the bridge remains a dense
reference implementation. The default two-record JSONL retrieval path is unchanged.


Priority sampler relation guidance reads the canonical sparse COO graph directly;
no anchor/candidate or whole-scene square matrix is built during selection.
Temporary guidance memory is O(E + N + C), for graph edges E, nodes N and current
modality candidates C. The dataset materializes dense GT only after selecting the
subgraph. Known-zero missing edges under the legacy policy and unknown missing
edges under the directed policy retain their distinct threshold semantics.


### Independent ID and partially observed relation supervision

`prepare_relation_supervision(..., labels=...)` accepts integer labels in `[B]`
(group labels) or `[B*N]` padded row order. It returns aligned valid-row `labels`,
`scene_ids` and `sample_ids` as separate top-level fields. `relations` remains
binary/identity metadata; `scores` and `modalities` remain top-level fields.
`PadSubgraphs` also accepts optional item `labels` (scalar group ID or `[N]`
per-image IDs), validates consistent presence, and aligns them through padding.
Bind these independent fields to separate objectives with `BoundObjective`.
Neither ID equality nor a missing graph annotation fills another GT's values.

`SceneRelations(..., node_maps={scene_id: {sample_id: graph_node_id}})` maps stable
physical sample IDs into an incomplete graph. Missing entries or `-1` mean
unannotated images, whose incident within-scene relations remain unknown. Valid
node mappings must be injective. Every graph scene must be declared; additional
scenes can be declared with `{}` to retain images from scenes without graph GT.
An undeclared scene still raises. Physical identities never change when mapping
into GT. Mapping identity participates in resolver provenance and cross-rank
consistency checks; it does not alter collate-compatible source keys. Collections preserve
child mappings (including explicitly declared unannotated scenes), reject shared
scene mapping conflicts, and propagate the selected score view.

`score_view="symmetric_max"` is available in `prepare_relation_supervision`,
`PadSubgraphs`/`make_pad_collate`, and dataset `relation_resolver`. At each originally
known position it uses the maximum of the observed forward/reverse values. An
unknown reverse edge stays unknown; the transform does not add supervision.
`raw_scores` preserves original values in prepared supervision. Use the same view
for collate and its authoritative resolver; the source key distinguishes views.
The graph and sampler stay unchanged, allowing the same sampled images across
supervision-view comparisons.

`MetricObjective("CircleLoss", positive_modality_pairs=["m1->m2", "m2->m1"])` accepts
aligned `query/key [M,D]`, `labels [M]`, optional `scene_ids/sample_ids [M]`, and
`modalities` of length M. It uses PML's native label-pair construction, native loss
and common candidate gather/miner path. Nonnegative equal labels give positives;
different nonnegative labels give negatives; negative labels are ignored in this
explicit ID-candidate adapter. Self rows and repeated physical images are excluded.
Supply both physical identity vectors to exclude duplicates across rows/ranks.
`labels_scope="rank"` keeps IDs rank-local; `"global"` compares IDs across ranks.
The original single-stream labels path retains native PML semantics. Explicit
ID candidates cannot be mixed with relation GT or explicit tuples in one call;
class-only objectives without pair-candidate support reject this adapter.
Binary `positive_modality_pairs` and `negative_modality_pairs` independently
restrict the corresponding GT candidates: None is unrestricted, [] disables that
polarity, and a list selects ordered src->dst pairs. Removed positives never
become negatives. Raw known/scores remain unchanged by binary eligibility.
`DirectedRelationObjective.modality_pairs` independently restricts continuous
observations; None is unrestricted and [] disables every continuous pair. Empty
eligibility itself does not require modality metadata; injected losses may impose
their own modality requirements. Nonempty lists require names.
The former binary `modality_pairs` keyword has been removed.

### Ordered-pair sigmoid calibration

`SoftSigmoidLoss(pair_calibration=...)` optionally replaces shared scale/bias with
independent ordered-pair parameters. For example:

```yaml
type: SoftSigmoidLoss
reduction: per_modality_pair
pair_calibration:
  m1->m2: {init_logit_scale: 10, init_logit_bias: -10}
  m2->m1: {init_logit_scale: 8, init_logit_bias: -8, learnable_bias: false}
modality_pair_weights: {m1->m2: 1, m2->m1: 0.5}
```

Each entry accepts `init_logit_scale`, `init_logit_bias`, `learnable_scale`, and
`learnable_bias`; omitted settings inherit constructor defaults. Calibration
settings do not filter candidates. Every active known pair must have
an explicit calibration entry; missing entries raise. Explicit positive modality
weights without matching calibration entries are rejected at construction.
Use `modality_pair_weights` or objective `modality_pairs` to select eligible pairs.
For ordered group g, logits are
`exp(clamp(log_scale_g, max=log(max_logit_scale))) * cosine(q_i,k_j) + bias_g`.
The scale is an inverse temperature multiplier. Computation remains FP32 under
AMP. Parameters for absent groups receive connected zero gradients, including
entirely empty supervision; reports expose `logit_scale/<pair>` and
`logit_bias/<pair>`. State ordering is deterministic across ranks/checkpoints.

For `per_modality_pair`, let `a_ij` be explicit sample/pair weights and `w_g` the
modality-pair weight. Each active group has
`L_g = sum(a_ij * BCE_ij) / sum(a_ij)` over known eligible positive-weight pairs.
The result is `sum(w_g * L_g) / sum(w_g)` over nonempty groups. Thus modality
weights enter the outer group mean once. `mean` instead averages all pairs with
`a_ij*w_g`; `per_row` averages nonempty weighted row means;
`pos_neg_balanced` averages nonempty target partitions. Objective weights still
belong to `GeoMetricLoss`. Training wrappers share candidate preparation and can
inject another soft-loss module without changing data or communication.

### Model composition and observed-relation diagnostics

Existing `GeoEncoder` and `NamedBranches` can compose one
aggregator per modality followed by configurable q/k endpoints. Put the aggregator
in the branch encoder, use `pooled_descriptor` as its adapter, and put endpoints
in branch heads. Shared encoder computation is cached within that forward.
`Affine(initialization="identity")` initializes a square native Linear to identity
and its bias to zero. Endpoints may use other registered heads; no width, rank,
parameter-count or architecture constraint is imposed by the infra.

`gmlab.evaluation.evaluate_relation_ranking` consumes ranked gallery positions and
model scores plus original `targets/known [Q,G]`. Optional `candidate_mask`
declares the diagnostic pool independently of GT. It reports annotation coverage,
retrieved known fractions, and conditional `known_NDCG@K`: unknown results are
filtered before discounting, and ideal gain uses all known eligible candidates.
Queries with zero ideal gain are omitted and counted. These are conditional
annotation diagnostics, not full-GT retrieval estimates. Per-query records retain
names, model scores, known flags and raw relevance (`None` when unknown).
`require_fully_known=True` rejects pools with unknown eligible pairs. Callers own
pool/index assembly and must pass original annotations before symmetrization or
policy negatives. Retrieval and bridge ranking remain driven only by model scores.

### SwanLab namespace compatibility

`create_swanlab_logger` uses SwanLab's official integration when it subclasses the
active `pytorch_lightning` Logger. If that integration is absent or uses the
separate `lightning.pytorch` namespace, a small SDK adapter binds SwanLab to the
active Logger interface. It forwards the existing SwanLab init options and logs
hyperparameters, scalars and images through the public SDK. It does not switch
backends or require a second Lightning installation. Normal `runtime.fit` owns
run finalization, including checkpoint/resume; `mode="offline"` can verify this
same logging path without online uploads. Runtime development mode still disables
logging and therefore does not validate this integration.


### Layout-independent facts and candidate audit

`stack_samples` and `group_samples` retain the same original row order. Both
return labels when supplied, modalities, and signed-int64 scene_ids/sample_ids.
Scoped `(scope, physical_id)` identities produce a stable scope hash and a stable
sample code (nonnegative integers retain their value; strings and scoped negative
integers are type-tagged before hashing). Explicit integer row scene_id/sample_id
are also accepted; negative explicit values denote unknown identity. Original
identities remain in sample_keys. Dataset item indices never substitute for GT
or physical identity. Existing raw-reader/inference identity contracts stay local
to their collators.

`stacked_id_batch` and `modality_id_batch` pass labels directly and optional
modalities/scene_ids/sample_ids/relations/scores through a supervision mapping.
They also preserve an existing supervision mapping, rejecting duplicate fields.
`MetricObjective.supervision_keys` selects relations, modalities, scene_ids and
sample_ids through GeoMetricLoss; labels remain the native argument. Explicit
BoundObjective bindings can select independent GT for different objectives.
Candidate selection no longer belongs to data adapters: cross_modal_id_batch,
cross_modality_pairs and group_cross_modal_samples have been removed.

Plain single-stream labels with both binary policies None and
exclude_same_image=False keep the native PML path. Merely supplying metadata
never forces a square relation allocation or changes class-only loss behavior.
exclude_same_image=True opts into physical identity exclusion and requires both
identity vectors. Binary filtering, dual streams and relation candidates already
exclude known equal physical images. Pair-based filtering on a class-only loss
fails explicitly. Self row pairs are excluded in candidate adapters.

Both objectives expose last_candidate_audit, reset at call entry. It is an ordinary
mapping of detached Python integer snapshots, never retained tensors or loss
terms. Stage keys are pre_filter, post_filter, pre_miner and post_miner. Pre-filter
means legal GT candidates AFTER authoritative lookup, exclusivity and identity
exclusion; post-filter means objective eligibility. Pre-miner equals post-filter;
without mining, post-miner equals pre-miner. Pair/triplet miner outputs count
unique directed pairs, not triplet occurrences. Native labels are counted with
O(N) storage; classification counts describe ID candidate facts, not a claim that
a class loss evaluates those pairs.

Binary stage keys are positive_pairs and negative_pairs. With modality metadata,
keys also include intra_modal_positive_pairs, cross_modal_positive_pairs,
intra_modal_negative_pairs and cross_modal_negative_pairs. Gathered candidates
also report intra_rank_positive_pairs, cross_rank_positive_pairs,
intra_rank_negative_pairs and cross_rank_negative_pairs. Rank ownership addresses
the current step only, including variable local batch sizes. Native local labels
also report rank-zero ownership. No cross-batch cache is involved.

Continuous audit uses known_pairs and, when metadata is available,
intra_modal_known_pairs/cross_modal_known_pairs and
intra_rank_known_pairs/cross_rank_known_pairs. It counts eligible observations
without imposing binary thresholds; loss weights and calibration remain separate
math inputs, so these counts may exceed a loss's positive-weight active_pairs.
Existing scalar report names remain unchanged; inspect the structured audit on
the objective directly. For two IDs with one image per each of two modalities,
all-ID supervision has 4 directed positives and 8 directed negatives. Selecting
both cross-modal directions still has 4 positives (2 unordered pairs); selecting
one direction has 2 positives. This audit always reports directed counts.


Explicit indices_tuple already defines candidate eligibility and cannot be
combined with binary modality policies or exclude_same_image; this combination
raises rather than silently ignoring a policy. Use labels or prepared relations
when applying those policies. Scope-derived integer scene_ids identify physical
identity domains; they do not assert scene mutual exclusion or geometric GT.


### Named branch execution and modality output slots

NamedBranches is the composable model container; GeoEncoder is the simple
single-tower entry. Its fixed stages are encoder, head, normalization and
postprocess, followed by optional per-branch L2. Each pool entry is instantiated
once. With Tensor inputs, every declared branch returns a named output. With
grouped inputs, modality_routes supports either modality -> branch (one [N,D]
Tensor) or modality -> {slot: branch} (named [N,Dslot] Tensors). Route forms cannot
be mixed; all declared modalities must expose the same nonempty slot names.
Widths must agree across present modalities per slot. Original row positions are
restored independently for every output. Missing modalities execute nothing.

execution_groups is an optional mapping from encoders/heads/normalizations/
postprocessors to disjoint modality groups. Every group contains at least two
unique declared modalities and requires identical module keys per output slot.
Adapters follow module keys, so grouped requests use identical adapters too.
Unlisted modalities execute individually; absent group members are omitted.
Merged inputs require identical trailing shapes, dtypes and devices; structured
encoder features may use matching Tensor trees with aligned batch-axis leaves.
No automatic resize/cast or fabricated missing rows occurs.

Parameter sharing alone leaves separate per-modality calls. A normalization group
explicitly requests mixed BN; without it a shared BN uses multiple calls and ONE
shared running-state buffer, not independent modality running statistics. Native
BN singleton constraints remain. SyncBN requires matching collective schedules
across ranks; arbitrary missing-modality schedules are not automatically repaired.

Each stage caches results inside the current forward only. Reuse requires the
same module instance, adapter and actual upstream input objects within the same
execution unit. Thus shared encoder/head requests for q/k reuse work, while a
shared head on different encoder outputs executes separately. Identical input
requests also reuse stateful/stochastic modules: BN updates and dropout sampling
occur once per reused invocation. This is an intentional change from repeated
branch calls. Use distinct modules when independent executions are required.

The removed modality container's checkpoints need explicit downstream state-path
migration; no alias loader or silent model conversion is supplied. New recipes
reconstruct ordinary NamedBranches pool paths. Existing whitening assembly still
supports GeoEncoder and unrouted NamedBranches only; routed stream provenance
remains outside that stable mounting contract.


### Shared PEFT backbones and named adapter views

PEFTDinoV2 and PEFTDinoV3 accept adapters=None (native default adapter, unchanged
state keys) or a nonempty sequence of unique named LoRA adapters. A single frozen
base owns all adapters; adapters are not copies of the base. train_norm=True
retains the existing final-norm training policy (DINOv3 applies final norms only
at full depth); false freezes those norms. Multi-adapter mode requires
lora_bias=none for the frozen base contract; single-default settings retain their
existing validation. Both backbones support nonreentrant gradient_checkpointing with
RNG preservation; attention capture and checkpointing are mutually exclusive.

forward(images, adapter=...) requires an explicit declared name in multi-adapter
mode. Single-default mode accepts None or default. Every checkpointed tail block
binds its adapter inside the recomputed callable, preventing a later view from
changing the adapter used during backward. Adapter selection uses native PEFT
set_adapter and restores caller requires_grad flags, preserving earlier forwards'
gradient paths and explicit freezing. Shared views execute serially; concurrent
adapter switching on the same backbone is not a supported execution contract.

NamedBranches assembly accepts shared_encoders, instantiated once as local
construction dependencies. A PEFTAdapterView encoder selects its backbone with
{ref: name}; the actual base is owned through ordinary child-module references:

```yaml
type: NamedBranches
shared_encoders:
  base:
    type: PEFTDinoV2
    adapters: [view_a, view_b]
    train_norm: true
    gradient_checkpointing: true
encoders:
  first: {type: PEFTAdapterView, backbone: {ref: base}, adapter: view_a}
  second: {type: PEFTAdapterView, backbone: {ref: base}, adapter: view_b}
# Supply head pools, encoder adapters, branches and modality routes as usual.
```

The reference is local to encoder backbone arguments, not a global registry or
arbitrary dependency graph. Different views are different encoder keys and
cannot be put into one merged encoder execution group. Shared weights are deduped
by named_parameters/optimizer iteration; state_dict retains ordinary alias paths.
Rebuild the same sharing before loading a full checkpoint. Parameter prefixes use
the first registered ownership path, e.g.
encoders.first.backbone.dino.blocks.0.attn.qkv.lora_A.view_a. Inspect
named_parameters for exact model-specific paths. freeze_parameters and optimizer
group prefixes keep their existing behavior; switching adapters never unfreezes a
user-frozen parameter. Merely grouping by a view prefix does not isolate that
adapter, because each view references the entire shared backbone.


### Candidate-count-sensitive sigmoid reduction

SoftSigmoidLoss additionally accepts reduction="per_modality_pair_row_sum".
For each ordered modality group g, let A_g be query rows with at least one known,
eligible, positive-weight candidate; let a_ij be sample/pair weights. It computes
R_g = (1 / |A_g|) * sum_i_in_A_g sum_j_active a_ij * BCE_ij,
then L = sum_g(w_g * R_g) / sum_g(w_g) over nonempty groups, using the same
modality-group weights as per_modality_pair. No within-row denominator divides
by candidate count or pair-weight sum. Both positive and negative contributions
therefore scale with the observed candidate count. This is a distinct explicit
objective: duplicating otherwise identical candidate columns doubles its loss
and query gradient, while per_modality_pair is unchanged. Empty groups are
omitted; an entirely empty mask returns a connected zero for both streams and
all loss parameters. FP32 autocast-disabled math, unknown-edge exclusion,
calibration and zero-weight handling retain their existing contracts. Existing
reduction defaults and prior modes are unchanged. Query/reference modality lists
are required (separate ref_modalities for rectangular candidates).
