#!/usr/bin/env python3
"""Rank verified query/gallery global feature records without requiring GT."""

import argparse
import json
from pathlib import Path
import sys

import yaml
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gmlab.datasets.utils.feature_io import read_global_features
from gmlab.retrieval import retrieve_chunks, rank_score_chunks, export_topk
from gmlab.rerank.bridge import bridge_retrieval


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-record", type=Path, required=True)
    parser.add_argument("--gallery-record", type=Path, required=True)
    parser.add_argument("--query-stream")
    parser.add_argument("--gallery-stream")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--aux-record", type=Path)
    parser.add_argument("--aux-query-stream")
    parser.add_argument("--aux-gallery-stream")
    parser.add_argument(
        "--export-topk",
        type=Path,
        help="NPZ gallery positions/scores with role-local indices",
    )
    parser.add_argument(
        "--config", type=Path, help="YAML with search and reranking sections"
    )
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument(
        "--output", type=Path, required=True, help="Ranked JSONL results"
    )
    args = parser.parse_args(argv)
    config = {} if args.config is None else yaml.safe_load(args.config.read_text())
    if not isinstance(config, dict) or config.keys() - {
        "search",
        "reranking",
        "bridge",
    }:
        raise ValueError("Retrieval config accepts only search, reranking and bridge")
    query = read_global_features(
        record=args.query_record, stream=args.query_stream, cache_root=args.cache_root
    )
    gallery = read_global_features(
        record=args.gallery_record,
        stream=args.gallery_stream,
        cache_root=args.cache_root,
    )
    search = dict(config.get("search", {}))
    if {"k", "return_scores"} & search.keys():
        raise ValueError("Use --topk and --export-topk for ranking output options")
    queries, references = query["features"], gallery["features"]
    auxiliary = None
    fused_scores = None
    bridge = config.get("bridge")
    if bridge is not None:
        if args.aux_record is None:
            raise ValueError("bridge requires --aux-record")
        if config.get("reranking") is not None:
            raise ValueError("bridge and reranking cannot be combined")
        aq = read_global_features(
            record=args.aux_record,
            stream=args.aux_query_stream or args.query_stream,
            cache_root=args.cache_root,
        )
        ak = read_global_features(
            record=args.aux_record,
            stream=args.aux_gallery_stream or args.gallery_stream,
            cache_root=args.cache_root,
        )
        if aq["image_names"] != ak["image_names"]:
            raise ValueError("Auxiliary streams must align to identical image names")
        auxiliary = {"query": aq["record"], "gallery": ak["record"]}
        fused = bridge_retrieval(
            queries,
            references,
            aq["features"],
            ak["features"],
            metric=search.get("metric", "cosine"),
            **bridge,
        )
        if isinstance(fused, tuple):
            queries, references = fused
        else:
            fused_scores = fused
    elif (
        args.aux_record is not None
        or args.aux_query_stream is not None
        or args.aux_gallery_stream is not None
    ):
        raise ValueError("Auxiliary options require bridge configuration")
    if fused_scores is None:
        rankings = retrieve_chunks(
            queries,
            references,
            k=args.topk,
            reranking=config.get("reranking"),
            return_scores=args.export_topk is not None,
            **search,
        )
    else:
        rankings = rank_score_chunks(
            fused_scores,
            k=args.topk,
            tie_break=search.get("tie_break", "native"),
            chunk_size=search.get("chunk_size", 128),
            return_scores=args.export_topk is not None,
        )
    # Validate and execute the first chunk before creating the output file.
    first = next(rankings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from itertools import chain

    if (
        args.export_topk is not None
        and args.export_topk.resolve() == args.output.resolve()
    ):
        raise ValueError("JSONL and Top-K output paths must differ")
    topk_rows, topk_scores = [], []
    with args.output.open("w") as stream:
        stream.write(
            json.dumps(
                {
                    "type": "metadata",
                    "schema_version": 1,
                    "query": query["record"],
                    "gallery": gallery["record"],
                    "topk": args.topk,
                    "config": config,
                    **({"auxiliary": auxiliary} if auxiliary is not None else {}),
                }
            )
            + "\n"
        )
        for chunk in chain([first], rankings):
            start, rows = chunk[:2]
            if args.export_topk is not None:
                topk_rows.append(rows)
                topk_scores.append(chunk[2])
            for offset, positions in enumerate(rows.tolist()):
                index = start + offset
                stream.write(
                    json.dumps(
                        {
                            "type": "ranking",
                            "query_index": index,
                            "query_name": query["image_names"][index],
                            "gallery_indices": positions,
                            "gallery_names": [
                                gallery["image_names"][i] for i in positions
                            ],
                        }
                    )
                    + "\n"
                )
    if args.export_topk is not None:
        args.export_topk.parent.mkdir(parents=True, exist_ok=True)
        export_topk(
            args.export_topk,
            query_indices=np.arange(len(query["image_names"])),
            gallery_indices=np.arange(len(gallery["image_names"])),
            topk_indices=torch.cat(topk_rows),
            topk_scores=torch.cat(topk_scores),
        )
    return args.output


if __name__ == "__main__":
    main()
