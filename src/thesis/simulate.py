"""Phase-valid scenario manifest and OpenDSS fault-on snapshots.

Protocol v2 §4 (sampling, verification sequence, exclusions) and §6.3 (paired re-simulation).
"""
from itertools import combinations
import time

import numpy as np
import pandas as pd
from opendssdirect import dss

from .config import FAMILIES, PHASES, RESISTANCES, rng
from .feeder import command, compile_config, feeder_path


# Effect checks (protocol §4). Current only has to be nonzero: a line-to-ground fault behind an
# ungrounded transformer winding draws almost no current yet shifts the phase voltages by ~1 p.u.
MIN_VOLTAGE_CHANGE = 1e-3   # p.u., largest change of any bus-phase magnitude
MIN_FAULT_CURRENT = 1e-6    # A
RECOVERY_TOLERANCE = 1e-5   # p.u., complex voltage difference after clearing the fault (T4 smoke test)


def phase_subtypes(phases):
    phases = sorted(phases)
    pairs = list(combinations(phases, 2))
    return {'LG': [(p,) for p in phases], 'LL': pairs, 'LLG': pairs,
            'ABCG': [tuple(phases)] if len(phases) == 3 else []}


def fault_definition(bus, family, subtype, resistance):
    """Explicit Fault object; LLG/ABCG use independent phase-to-ground resistors (protocol §4)."""
    p = '.'.join(map(str, subtype))
    if family == 'LG':
        spec = f'phases=1 bus1={bus}.{p} bus2={bus}.0'
    elif family == 'LL':
        spec = f'phases=1 bus1={bus}.{subtype[0]} bus2={bus}.{subtype[1]}'
    else:
        spec = f"phases={len(subtype)} bus1={bus}.{p} bus2={bus}.{'.'.join('0' * len(subtype))}"
    return f'new fault.event {spec} r={resistance} enabled=yes'


def build_manifest(cfg, feeder):
    """Ten draws per valid zone/family/resistance cell; buses balanced first, then phase subtypes."""
    zones = range(len(feeder.anchors)) if cfg.zones is None else [feeder.anchors.index(b) for b in cfg.zones]
    subtypes = {b: phase_subtypes(feeder.phases[b]) for b in feeder.bus_ids}
    rows = []
    # Development expansion would shift the frozen base IDs and split; it needs a separate ID and
    # seed domain appended after the frozen rows before it may be enabled (P3-10 review R14).
    if cfg.dev_extra_draws:
        raise NotImplementedError('dev_extra_draws must stay 0 until expansion keeps the frozen test manifest intact')
    draws = cfg.draws_per_cell
    for z in zones:
        members = [feeder.bus_ids[i] for i in np.flatnonzero(feeder.zone_of_bus == z)]
        for fi, family in enumerate(FAMILIES):
            eligible = [b for b in members if subtypes[b][family]]
            if not eligible:
                continue
            for ri, resistance in enumerate(RESISTANCES):
                g = rng(cfg, 'simulation', z, fi, ri)
                order = list(g.permutation(eligible))
                offsets = {b: int(g.integers(len(subtypes[b][family]))) for b in eligible}
                for d in range(draws):
                    bus = order[d % len(order)]
                    k = d // len(order)
                    subtype = subtypes[bus][family][(offsets[bus] + k) % len(subtypes[bus][family])]
                    rows.append({'zone': z, 'anchor': feeder.anchors[z], 'fault_family': family,
                                 'fault_resistance_ohm': resistance, 'draw': d,
                                 'development_only': d >= cfg.draws_per_cell,
                                 'fault_bus_id': bus, 'fault_bus': feeder.index(bus),
                                 'phase_subtype': '.'.join(map(str, subtype)),
                                 'load_multiplier': float(g.uniform(*cfg.load_range))})
    manifest = pd.DataFrame(rows)
    manifest.insert(0, 'base_scenario_id', [f'S{i:05d}' for i in range(len(manifest))])
    manifest.insert(1, 'parent_group_id', manifest['base_scenario_id'])
    manifest['base_index'] = np.arange(len(manifest))
    return manifest


def _bus_voltages(feeder):
    """Complex phase voltages in p.u. as [N, 3]; absent phases are NaN."""
    out = np.full((feeder.n, 3), np.nan + 0j, dtype=np.complex128)
    for i, bus in enumerate(feeder.bus_ids):
        dss.Circuit.SetActiveBus(bus)
        nodes = dss.Bus.Nodes()
        pu = dss.Bus.PuVoltage()
        for k, node in enumerate(nodes):
            if node in PHASES:
                out[i, node - 1] = complex(pu[2 * k], pu[2 * k + 1])
    return out


def _controls():
    taps = []
    for name in dss.Transformers.AllNames():
        dss.Transformers.Name(name)
        for w in range(1, dss.Transformers.NumWindings() + 1):
            dss.Transformers.Wdg(w)
            taps.append(dss.Transformers.Tap())
    caps = []
    for name in dss.Capacitors.AllNames():
        dss.Capacitors.Name(name)
        caps.extend(dss.Capacitors.States())
    return tuple(taps), tuple(caps)


def simulate_one(root, feeder, row, config, max_iterations=100):
    """Intact solve with static controls, then the fault with controls held. Returns (status, volts)."""
    compile_config(root, config, row['load_multiplier'], max_iterations)
    dss.Solution.Solve()
    if not dss.Solution.Converged():
        return {'status': 'excluded', 'exclusion_reason': 'intact_nonconvergence'}, None
    intact = _bus_voltages(feeder)
    controls = _controls()
    command('set controlmode=off')
    subtype = tuple(int(p) for p in row['phase_subtype'].split('.'))
    command(fault_definition(row['fault_bus_id'], row['fault_family'], subtype, row['fault_resistance_ohm']))
    dss.Solution.Solve()
    if not dss.Solution.Converged():
        return {'status': 'excluded', 'exclusion_reason': 'fault_nonconvergence'}, None
    dss.Circuit.SetActiveElement('fault.event')
    active = dss.CktElement.Enabled()
    current = max(dss.CktElement.CurrentsMagAng()[::2])
    connections = '|'.join(dss.CktElement.BusNames())
    dss.Text.Command('? fault.event.r')
    resistance = float(dss.Text.Result())
    volts = _bus_voltages(feeder)
    change = np.nanmax(np.abs(np.abs(volts) - np.abs(intact)))
    pmu_change = np.nanmax(np.abs(np.abs(volts[feeder.pmu_idx]) - np.abs(intact[feeder.pmu_idx])))
    held = _controls() == controls
    # Protocol §4: clear the fault and reproduce the intact solution with the held controls.
    command('edit fault.event enabled=no')
    dss.Solution.Solve()
    recovered = dss.Solution.Converged()
    recovery_error = float(np.nanmax(np.abs(_bus_voltages(feeder) - intact))) if recovered else np.nan
    status = {'fault_active': bool(active), 'fault_current_A': float(current),
              'max_voltage_change_pu': float(change), 'max_pmu_voltage_change_pu': float(pmu_change),
              'controls_held': held,
              'min_intact_pu': float(np.nanmin(np.abs(intact))), 'fault_connections': connections,
              'fault_resistance_readback_ohm': float(resistance), 'recovery_error_pu': recovery_error,
              'transformer_taps': ' '.join(f'{t:.5f}' for t in controls[0]),
              'capacitor_states': ' '.join(map(str, controls[1]))}
    reason = None
    if not active:
        reason = 'fault_not_active'
    elif change <= MIN_VOLTAGE_CHANGE:
        reason = 'fault_without_effect'      # e.g. next to the stiff source: no measurable voltage effect
    elif current <= MIN_FAULT_CURRENT:
        reason = 'fault_without_current'
    elif not status['controls_held']:
        reason = 'controls_changed'
    elif status['min_intact_pu'] <= 0.1:
        reason = 'deenergized_bus'
    elif not abs(resistance - row['fault_resistance_ohm']) <= 1e-9 * max(1.0, row['fault_resistance_ohm']):
        reason = 'fault_resistance_mismatch'
    elif not recovered or not recovery_error <= RECOVERY_TOLERANCE:
        reason = 'recovery_failed'
    status.update(status='ok' if reason is None else 'excluded', exclusion_reason=reason or '')
    return status, (volts if reason is None else None)


def run_simulations(cfg, feeder, manifest, config='nominal', log=None):
    """Simulate every manifest row in one configuration with the bounded retry policy.

    Returns (volts [M, N, 3] complex64 with NaN rows for exclusions, status DataFrame).
    """
    root = feeder_path(cfg)
    volts = np.full((len(manifest), feeder.n, 3), np.nan + 0j, dtype=np.complex64)
    records = []
    started = time.perf_counter()
    for m, row in enumerate(manifest.to_dict('records')):
        t = time.perf_counter()
        attempts = 0
        while True:
            attempts += 1
            status, v = simulate_one(root, feeder, row, config, 100 if attempts == 1 else 500)
            if status['status'] == 'ok' or 'nonconvergence' not in status['exclusion_reason'] \
                    or attempts > cfg.sim_retries:
                break
        if v is not None:
            volts[m] = v
        records.append({'base_scenario_id': row['base_scenario_id'], 'physical_topology_id': config,
                        'attempts': attempts, 'seconds': time.perf_counter() - t, **status})
        if log and (m + 1) % 500 == 0:
            log(f'{config}: {m + 1}/{len(manifest)} simulated, {time.perf_counter() - started:.0f} s')
    return volts, pd.DataFrame(records)
