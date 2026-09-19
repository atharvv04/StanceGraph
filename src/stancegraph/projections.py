"""Cytoscape-ready heterogeneous, structural and stance-similarity projections."""

from collections import defaultdict
from datetime import date
from itertools import combinations
from statistics import mean
from typing import Iterable

from .corpus import Corpus
from .descriptive import graph
from .measurement import Measurement, actor_profiles


def cytoscape(payload):
    nodes = payload["nodes"]
    edges = payload["edges"]
    vertex_ids = {node["id"] for node in nodes}
    if any(edge["source"] not in vertex_ids or edge["target"] not in vertex_ids for edge in edges):
        raise ValueError("export contains dangling graph endpoints")
    if len(vertex_ids | {edge["id"] for edge in edges}) != len(nodes) + len(edges):
        raise ValueError("export contains duplicate graph IDs")
    return {"nodes": [{"data": row} for row in nodes], "edges": [{"data": row} for row in edges]}


def projection(corpus: Corpus, *, as_of: date | None = None, structural: bool = False):
    payload = graph(corpus, as_of)
    if structural:
        observed = {f"{item.relation}:{item.id}" for item in corpus.relationships}
        edges = [edge for edge in payload["edges"] if edge["id"] in observed]
        endpoints = {edge[key] for edge in edges for key in ("source", "target")}
        refs = {ref for edge in edges for field in ("evidence_ids", "end_evidence_ids")
                for ref in edge["properties"].get(field, [])}
        payload.update(edges=edges, nodes=[node for node in payload["nodes"] if node["id"] in endpoints],
                       evidence=[ref for ref in payload["evidence"] if ref["id"] in refs])
    payload.update(
        schema_version="1.0", mode="historical_as_of" if as_of else "retrospective",
        projection="documented_structure" if structural else "heterogeneous_observations",
        elements=cytoscape(payload),
    )
    return payload


def stance_similarity(rows: Iterable[Measurement], *, minimum_issues: int = 3,
                      minimum_per_actor_issue: int = 2):
    if min(minimum_issues, minimum_per_actor_issue) < 1:
        raise ValueError("require a positive number of issues and observations")
    rows = [row for row in rows if not row.organization_voice]
    if len({(row.organization_id, row.origin) for row in rows}) > 1:
        raise ValueError("compare one organization and label origin")
    groups = defaultdict(list)
    for row in rows:
        groups[row.issue_id].append(row)
    people = defaultdict(dict)
    for issue, items in sorted(groups.items()):
        for actor, profile in actor_profiles(items).items():
            if profile["evidence"] >= minimum_per_actor_issue:
                people[actor][issue] = profile["distribution"]
    edges = []
    for first, second in combinations(sorted(people), 2):
        shared = sorted(people[first].keys() & people[second].keys())
        if len(shared) < minimum_issues:
            continue
        value = 1 - mean(
            sum(abs(x - y) for x, y in zip(people[first][issue], people[second][issue])) / 2
            for issue in shared
        )
        edges.append({
            "id": f"similarity:{first}:{second}", "kind": "stance_similarity",
            "source": f"person:{first}", "target": f"person:{second}",
            "properties": {"similarity": value, "shared_issue_ids": shared},
        })
    nodes = [{"id": f"person:{actor}", "kind": "person", "properties": {"person_id": actor}}
             for actor in sorted(people)]
    return {
        "schema_version": "1.0", "projection": "descriptive_stance_similarity",
        "label_origin": rows[0].origin if rows else None,
        "status": "descriptive" if edges else "insufficient_shared_issue_coverage",
        "minimum_issues": minimum_issues, "minimum_evidence_per_actor_issue": minimum_per_actor_issue,
        "elements": cytoscape({"nodes": nodes, "edges": edges}),
    }
