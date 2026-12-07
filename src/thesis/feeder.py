"""IEEE 123-bus feeder: graph roles, PMU check, frozen zone map and RQ3 exposure groups.

Protocol v2 §3 and §6.3. Graph extraction follows the T4 smoke test (src/feeder_smoke_test.py).
"""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from opendssdirect import dss

from .config import CONFIGS, PHASES, PMU_BUSES, SOURCE_BUS, SWITCH_CASES

DRIVER = 'IEEE123Switches.dss'
# The notebook builder fills this with {filename: text} so the notebook needs no feeder download.
EMBEDDED_FILES = None


def bus_key(bus):
    match = re.fullmatch(r'(\d+)(.*)', bus)
    return int(match[1]), match[2]


def feeder_path(cfg):
    """Directory holding the DSS files; embedded files are written to out_dir/feeder once."""
    if cfg.feeder_dir is not None:
        root = Path(cfg.feeder_dir)
    else:
        if EMBEDDED_FILES is None:
            raise RuntimeError('No feeder_dir given and no embedded feeder files available')
        root = cfg.dirs['feeder']
        root.mkdir(parents=True, exist_ok=True)
        for name, text in EMBEDDED_FILES.items():
            (root / name).write_text(text)
    manifest = root / 'SOURCE_MANIFEST.json'
    if manifest.exists():
        for rec in json.loads(manifest.read_text())['files']:
            digest = hashlib.sha256((root / rec['file']).read_bytes()).hexdigest()
            assert digest == rec['sha256'], f"Feeder file changed: {rec['file']}"
    return root


def command(text):
    dss.Text.Command(text)


def compile_config(root, config, load_multiplier=1.0, max_iterations=100):
    """Fresh compile of the explicit-switch feeder in one switch configuration, static controls."""
    dss.Basic.AllowChangeDir(False)
    command(f'compile "{Path(root) / DRIVER}"')
    command(f'set mode=snapshot controlmode=static maxcontroliter=100 '
            f'maxiterations={max_iterations} tolerance=0.000001')
    if config != 'nominal':
        case = SWITCH_CASES[config]
        command(f"open line.{case['open']} terminal=2")
        command(f"close line.{case['close']} terminal=2")
    command(f'set loadmult={load_multiplier}')


def extract_graph():
    """Bus adjacencies of conducting line/transformer elements in the compiled circuit."""
    buses = list(dss.Circuit.AllBusNames())
    phases = {}
    for bus in buses:
        dss.Circuit.SetActiveBus(bus)
        phases[bus] = tuple(n for n in dss.Bus.Nodes() if n in PHASES)
    elements = {}
    for name in dss.Circuit.AllElementNames():
        if not name.lower().startswith(('line.', 'transformer.')):
            continue
        dss.Circuit.SetActiveElement(name)
        if not dss.CktElement.Enabled():
            continue
        definitions = dss.CktElement.BusNames()
        assert len(definitions) == 2, f'Unspecified multi-terminal mapping: {name}'
        u, v = (d.split('.')[0] for d in definitions)
        nph = dss.CktElement.NumPhases()
        conducting = any(not (dss.CktElement.IsOpen(1, i) or dss.CktElement.IsOpen(2, i))
                         for i in range(1, nph + 1))
        if conducting and u != v:
            elements.setdefault(frozenset((u, v)), []).append(name)
    return buses, phases, elements


@dataclass
class Feeder:
    bus_ids: tuple                 # stable order; index i refers to bus_ids[i]
    phases: dict                   # bus -> present phases
    phase_present: np.ndarray      # bool [N, 3]
    pmu_idx: np.ndarray            # int [25], anchor order
    anchors: tuple                 # PMU buses in zone-id order
    zone_of_bus: np.ndarray        # int [N], frozen on the nominal graph
    adjacencies: dict              # config -> int [E, 2], sorted (i < j)
    edge_index: dict               # config -> int [2, 2E], arcs 2k = i->j, 2k+1 = j->i
    elements: dict                 # config -> list of element-name lists per adjacency
    hops: dict                     # config -> int [N, N] hop distances on G_distance(config)
    source_paths: dict             # config -> list of bus-index tuples from the source
    exposure: dict                 # case -> {'rerouted': bool [N], 'near_switch': bool [N]}
    degree: np.ndarray             # nominal degree, for the degree reference ranking

    @property
    def n(self):
        return len(self.bus_ids)

    def index(self, bus):
        return self.bus_ids.index(bus)


def _hop_matrix(n, adjacency):
    nbrs = [[] for _ in range(n)]
    for i, j in adjacency:
        nbrs[i].append(j)
        nbrs[j].append(i)
    hops = np.full((n, n), -1, dtype=np.int16)
    for s in range(n):
        hops[s, s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in nbrs[u]:
                if hops[s, v] < 0:
                    hops[s, v] = hops[s, u] + 1
                    queue.append(v)
    return hops, nbrs


def _source_paths(nbrs, bus_ids, source):
    """Unique source-to-bus path in a radial graph, neighbours visited in bus-key order."""
    s = bus_ids.index(source)
    paths = {s: (s,)}
    queue = deque([s])
    while queue:
        u = queue.popleft()
        for v in sorted(nbrs[u], key=lambda k: bus_key(bus_ids[k])):
            if v not in paths:
                paths[v] = paths[u] + (v,)
                queue.append(v)
    return [paths[i] for i in range(len(bus_ids))]


def build_feeder(cfg):
    """Extract all three configurations, check the protocol gates and freeze zones and exposures."""
    root = feeder_path(cfg)
    raw = {}
    for config in CONFIGS:
        compile_config(root, config)
        dss.Solution.Solve()
        assert dss.Solution.Converged(), config
        buses, phases, elements = extract_graph()
        for bus in buses:  # every present phase energized in the intact configuration
            dss.Circuit.SetActiveBus(bus)
            mags = dss.Bus.puVmagAngle()[::2]
            assert len(mags) and min(mags) > 0.1, (config, bus)
        raw[config] = (buses, phases, elements)
    bus_ids = tuple(sorted(raw['nominal'][0], key=bus_key))
    phases = raw['nominal'][1]
    for config, (buses, ph, _) in raw.items():
        assert set(buses) == set(bus_ids) and ph == phases, f'{config}: bus or phase set differs'
    n = len(bus_ids)
    pos = {b: i for i, b in enumerate(bus_ids)}
    phase_present = np.array([[p in phases[b] for p in PHASES] for b in bus_ids])

    adjacencies, edge_index, element_map, hops, nbrs_of, source_paths = {}, {}, {}, {}, {}, {}
    for config, (_, _, elements) in raw.items():
        pairs = sorted((tuple(sorted(pos[b] for b in key)), sorted(names)) for key, names in elements.items())
        adj = np.array([p for p, _ in pairs], dtype=np.int64)
        assert len(adj) == n - 1, f'{config}: expected a radial tree, got {len(adj)} adjacencies'
        arcs = np.empty((2, 2 * len(adj)), dtype=np.int64)
        arcs[:, 0::2] = adj.T
        arcs[:, 1::2] = adj[:, ::-1].T
        h, nbrs = _hop_matrix(n, adj)
        assert (h >= 0).all(), f'{config}: graph is not connected'
        adjacencies[config], edge_index[config], hops[config] = adj, arcs, h
        element_map[config] = [names for _, names in pairs]
        nbrs_of[config] = nbrs
        source_paths[config] = _source_paths(nbrs, bus_ids, SOURCE_BUS)

    for config, case in SWITCH_CASES.items():
        has = {tuple(e) for e in adjacencies[config].tolist()}
        opened = tuple(sorted(pos[b] for b in case['opened_pair']))
        closed = tuple(sorted(pos[b] for b in case['closed_pair']))
        assert opened not in has and closed in has, f'{config}: switch state not as specified'
    assert tuple(sorted(pos[b] for b in ('151', '300'))) not in {tuple(e) for e in adjacencies['nominal'].tolist()}

    anchors = tuple(sorted(PMU_BUSES, key=int))
    for b in anchors:
        assert b in pos, f'PMU bus {b} missing from the feeder'
    pmu_idx = np.array([pos[b] for b in anchors])
    h0 = hops['nominal']
    zone_of_bus = np.array([min(range(len(anchors)), key=lambda z: (h0[pmu_idx[z], i], z)) for i in range(n)])
    assert len(set(zone_of_bus.tolist())) == len(anchors), 'Every anchor must give a nonempty zone'

    exposure = {}
    for config, case in SWITCH_CASES.items():
        rerouted = np.array([source_paths[config][i] != source_paths['nominal'][i] for i in range(n)])
        ends = [pos[b] for b in (*case['opened_pair'], *case['closed_pair'])]
        near = h0[ends].min(axis=0) <= 2  # nominal distances; the closed edge is not inserted
        exposure[config] = {'rerouted': rerouted, 'near_switch': near}

    degree = np.bincount(adjacencies['nominal'].ravel(), minlength=n)
    return Feeder(bus_ids, phases, phase_present, pmu_idx, anchors, zone_of_bus, adjacencies,
                  edge_index, element_map, hops, source_paths, exposure, degree)


def feeder_summary(feeder):
    """Plain dict for logs and the manifest folder."""
    return {
        'buses': feeder.n,
        'adjacencies': {c: int(len(a)) for c, a in feeder.adjacencies.items()},
        'pmu_buses': list(feeder.anchors),
        'zone_sizes': np.bincount(feeder.zone_of_bus).tolist(),
        'rerouted_buses': {c: int(e['rerouted'].sum()) for c, e in feeder.exposure.items()},
        'near_switch_buses': {c: int(e['near_switch'].sum()) for c, e in feeder.exposure.items()},
        'rerouted_zones': {c: sorted({int(feeder.zone_of_bus[i]) for i in np.flatnonzero(e['rerouted'])})
                           for c, e in feeder.exposure.items()},
    }


def feeder_export(feeder):
    """Every map the analysis relies on, by stable bus ID (protocol §11): order, phases, PMUs, zones,
    per-configuration adjacencies with their physical elements and arc order, source paths, exposures."""
    ids = feeder.bus_ids
    return {
        'bus_ids': list(ids),
        'phases': {b: list(feeder.phases[b]) for b in ids},
        'pmu_buses_in_zone_order': list(feeder.anchors),
        'zone_of_bus': {b: int(z) for b, z in zip(ids, feeder.zone_of_bus)},
        'arc_order': 'column 2k = adjacency k forward (lower index -> higher), 2k+1 = reverse',
        'configurations': {c: {'adjacencies': [[ids[i], ids[j]] for i, j in feeder.adjacencies[c].tolist()],
                               'elements': feeder.elements[c],
                               'source_paths': {ids[k]: [ids[i] for i in path]
                                                for k, path in enumerate(feeder.source_paths[c])}}
                           for c in feeder.adjacencies},
        'exposure': {c: {kind: [ids[i] for i in np.flatnonzero(mask)] for kind, mask in e.items()}
                     for c, e in feeder.exposure.items()},
        'nominal_degree': {b: int(d) for b, d in zip(ids, feeder.degree)},
    }
