"""Training candidate collection; generic communication stays in utils."""

import torch

from ..losses.distributed import MetricCollectives
from .candidates import RelationBatch
from ..utils.distributed import gather_objects, broadcast_object


class CandidateCollectives(MetricCollectives):
    """Gather aligned candidate tensors without interpreting raw annotations."""

    def global_relations(
        self, batch: RelationBatch, *, labels_scope="global"
    ) -> RelationBatch:
        """Gather descriptors and preserve observed GT as diagonal rank blocks."""
        sizes = self.sizes(len(batch.embeddings), batch.embeddings.device)
        group_counts = self.sizes(batch.num_groups, batch.embeddings.device)
        embeddings = torch.cat(
            self.gather_variable(batch.embeddings, sizes, sync_grads=True)
        )
        matrices = [
            torch.block_diag(*self.gather_variable(matrix, sizes, square=True))
            for matrix in (
                batch.positive,
                batch.negative,
                batch.pair_weights,
                batch.known,
            )
        ]
        groups = self.gather_variable(batch.groups, sizes)
        offset = 0
        for index, count in enumerate(group_counts):
            groups[index] = groups[index] + offset
            offset += count
        references = (
            None
            if batch.references is None
            else torch.cat(
                self.gather_variable(batch.references, sizes, sync_grads=True)
            )
        )
        scores = (
            None
            if batch.scores is None
            else torch.block_diag(
                *self.gather_variable(batch.scores, sizes, square=True)
            )
        )
        modalities = batch.modalities
        modalities = self.modality_names(modalities)
        labels = None
        if batch.labels is not None:
            parts = self.gather_variable(batch.labels, sizes)
            labels = _combine_labels(parts, labels_scope, negative_unknown=True)
        return RelationBatch(
            embeddings,
            *matrices,
            torch.cat(groups),
            torch.cat(self.gather_variable(batch.scene_ids, sizes)),
            torch.cat(self.gather_variable(batch.sample_ids, sizes)),
            sum(group_counts),
            references,
            scores,
            modalities,
            labels,
            self.rank_ids(sizes, embeddings.device),
        )

    def modality_names(self, names):
        """Gather opaque names in the same rank/row order as tensor candidates."""
        if names is None or not self.active:
            return names
        parts = gather_objects(names)
        return broadcast_object(
            tuple(name for part in parts for name in part) if self.rank == 0 else None
        )

    @staticmethod
    def rank_ids(sizes, device):
        """Return same-step candidate ownership, including unequal rank counts."""
        return torch.repeat_interleave(
            torch.arange(len(sizes), device=device),
            torch.tensor(sizes, device=device),
        )

    def ids(
        self, embeddings: torch.Tensor, labels: torch.Tensor, labels_scope: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather [N,D] descriptors and [N] IDs; rank-local classes stay distinct."""
        if labels_scope not in {"global", "rank"}:
            raise ValueError("labels_scope must be global or rank")
        sizes = self.sizes(len(embeddings), embeddings.device)
        embeddings = torch.cat(self.gather_variable(embeddings, sizes, sync_grads=True))
        parts = self.gather_variable(labels, sizes)
        return embeddings, _combine_labels(parts, labels_scope)


def _combine_labels(parts, scope, *, negative_unknown=False):
    if scope == "global":
        return torch.cat(parts)
    if scope != "rank":
        raise ValueError("labels_scope must be global or rank")
    keys = [
        torch.stack((torch.full_like(part, rank), part), dim=1)
        for rank, part in enumerate(parts)
    ]
    labels = torch.unique(torch.cat(keys), dim=0, return_inverse=True)[1]
    # Negative ID annotations remain invalid rather than becoming new classes.
    return labels.masked_fill(torch.cat(parts) < 0, -1) if negative_unknown else labels
