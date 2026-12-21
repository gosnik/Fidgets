"""Compare two profile_island_schedules.c captures of the same active tower."""
import argparse
import json
import statistics
import struct
from collections import defaultdict
from pathlib import Path

RECORD = struct.Struct("<4I")
HEADER = struct.Struct("<7I")
DOMAINS = ("union", "joint", "contact")


def components(vertices, edges):
    """Fixed supports contribute incident records without connecting writable islands."""
    parents = list(range(len(vertices)))

    def root(v):
        while parents[v] != v:
            parents[v] = parents[parents[v]]
            v = parents[v]
        return v

    for a, b, _, _ in edges:
        if vertices[a][0] and vertices[b][0]:
            parents[root(a)] = root(b)
    members = defaultdict(list)
    incident = defaultdict(list)
    for i, vertex in enumerate(vertices):
        if vertex[0]:
            members[root(i)].append((i, vertex))
    for slot, edge in enumerate(edges):
        a, b, _, _ = edge
        if vertices[a][0] or vertices[b][0]:
            incident[root(a if vertices[a][0] else b)].append((slot, edge))
    return {tuple(rows): tuple(incident[key]) for key, rows in members.items()}


def read_world(prefix):
    rows = []
    with open(str(prefix) + ".records", "rb") as stream:
        for i in range(480):
            idx, miss, dirty, n, e, error, generation = HEADER.unpack(stream.read(HEADER.size))
            if idx != i or error or not 0 < n <= 512 or e > 4096:
                raise ValueError(f"Invalid schedule header at build {i}")
            graph = None
            if i % 3 == 0:
                vertices = tuple(RECORD.iter_unpack(stream.read(n * RECORD.size)))
                edges = tuple(RECORD.iter_unpack(stream.read(e * RECORD.size)))
                if len(vertices) != n or len(edges) != e:
                    raise ValueError(f"Truncated graph at build {i}")
                graph = components(vertices, edges)
            rows.append((miss, dirty, generation, graph))
        if stream.read(1):
            raise ValueError("Unexpected additional records")
    times = dict(map(int, line.split()) for line in Path(str(prefix) + ".time").read_text().splitlines())
    if set(times) != set(range(480)) or min(times.values()) < 0:
        raise ValueError("Incomplete timer capture")
    return rows, times


def analyze(before, after):
    captures = dict(before=read_world(before), after=read_world(after))
    visits = hits = members_unchanged = 0
    samples = []
    for step in range(41, 161):
        i = 3 * (step - 1)
        rows = captures["before"][0]
        graph, previous = rows[i][3], rows[i - 3][3]
        stable = sum(previous.get(key) == arcs and rows[i][2] == rows[i - 3][2]
                     for key, arcs in graph.items())
        unchanged = len(graph.keys() & previous.keys())
        hits += stable
        visits += len(graph)
        members_unchanged += unchanged
        if graph != captures["after"][0][i][3]:
            raise ValueError(f"Topology diverged in step {step}")
        sample = dict(step=step, islands=len(graph), same_members=unchanged, exact_hits=stable)
        for name, (records, times) in captures.items():
            sample[name] = dict(misses=[records[i + j][0] for j in range(3)],
                                nanoseconds=[times[i + j] for j in range(3)])
        sample["recolored_vertices"] = captures["after"][0][i][1]
        samples.append(sample)

    summary = {}
    for name in captures:
        summary[name] = {}
        for j, domain in enumerate(DOMAINS):
            d = {}
            for flag, label in [(0, "hit"), (1, "miss")]:
                ns = [s[name]["nanoseconds"][j] for s in samples if s[name]["misses"][j] == flag]
                d[label] = {"count": len(ns), "mean_us": statistics.mean(ns) / 1000 if ns else None,
                            "median_us": statistics.median(ns) / 1000 if ns else None}
            summary[name][domain] = d
        all_hit = [sum(s[name]["nanoseconds"]) / 1000 for s in samples if not any(s[name]["misses"])]
        summary[name]["all_hit_steps"] = len(all_hit)
        summary[name]["all_hit_median_us"] = statistics.median(all_hit) if all_hit else None
        summary[name]["mean_all_steps_us"] = statistics.mean(sum(s[name]["nanoseconds"]) / 1000 for s in samples)
    warmup = {}
    for name, (records, times) in captures.items():
        warmup[name] = {}
        for j, domain in enumerate(DOMAINS):
            builds = range(j, 120, 3)
            warmup[name][domain] = {}
            for flag, label in [(0, "hit"), (1, "miss")]:
                values = [times[i] / 1000 for i in builds if records[i][0] == flag]
                warmup[name][domain][label] = {"count": len(values),
                                               "median_us": statistics.median(values) if values else None}
    warmup_edits = []
    records = captures["after"][0]
    for step in range(2, 41):
        i = 3 * (step - 1)
        if records[i][0]:
            graph, previous = records[i][3], records[i - 3][3]
            stable = sum(previous.get(key) == arcs and records[i][2] == records[i - 3][2]
                         for key, arcs in graph.items())
            warmup_edits.append(dict(step=step, islands=len(graph), exact_hits=stable,
                                     recolored_vertices=records[i][1]))
    return dict(scene="tower-stress-active", warmup_steps=40, measured_steps=120,
                method="First continuous world, one solver iteration per dispatch and 12 per step. Compare steps 41–160 against their immediate predecessor. Exact island hit requires identical writable members with their complete vertex records, complete incident edge records in identical global slots/order, and union metadata generation. Fixed endpoints do not join components. Timing is a separate deterministic replay, with GL_TIMESTAMP immediately before the first dispatch and immediately after the last of each schedule. Includes any intervening radix sort. No topology readbacks in timing replay.",
                domain_order=DOMAINS, island_visits=visits, exact_hits=hits,
                unchanged_membership=members_unchanged, summary=summary, warmup=warmup, warmup_union_edits=warmup_edits, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before_prefix", type=Path)
    parser.add_argument("after_prefix", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.before_prefix, args.after_prefix), indent=2) + "\n")
