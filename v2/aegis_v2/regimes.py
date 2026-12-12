"""Fault regimes (manuscript Table 5). `training` is the distribution the learners are trained on."""
from __future__ import annotations
from dataclasses import dataclass, replace

BASE_TYPES = ("cpu_spike", "latency_spike", "crash_loop", "mem_leak")
NOVEL_TYPES = ("network_partition",)


@dataclass(frozen=True)
class FaultConfig:
    fault_prob: float = 0.03
    dur_min: int = 5
    dur_max: int = 20          # duration ~ U{dur_min, ..., dur_max - 1}
    hub_bias: float = 0.0      # beta: probability that the target is drawn proportional to BR
    sim_q: float = 0.0         # probability that every other service is also faulted at an injection
    fault_types: tuple = BASE_TYPES
    persistent: bool = False   # True: a fault never expires by itself; only RESTART / MIGRATE removes it (network partitions: MIGRATE only)


TRAINING = FaultConfig()
REGIMES: dict[str, FaultConfig] = {
    "in_distribution": FaultConfig(),
    "high_rate": FaultConfig(fault_prob=0.10),
    "long_faults": FaultConfig(dur_min=30, dur_max=80),
    "novel_fault": FaultConfig(fault_types=NOVEL_TYPES),
    "simultaneous": FaultConfig(sim_q=0.5),
    "hub_targeted": FaultConfig(hub_bias=0.8),
    "worst_case": FaultConfig(fault_prob=0.10, dur_min=30, dur_max=80, hub_bias=0.6, sim_q=0.3, fault_types=NOVEL_TYPES),
}
# Candidate "combined-moderate" regimes, a stress ladder between in-distribution and worst case.
# scripts/find_moderate_regime.py picks the first rung at which agents still differ and recover.
LADDER: dict[str, FaultConfig] = {
    "cm1": FaultConfig(fault_prob=0.04, dur_min=8, dur_max=25, hub_bias=0.3, sim_q=0.1, fault_types=BASE_TYPES + NOVEL_TYPES),
    "cm2": FaultConfig(fault_prob=0.05, dur_min=10, dur_max=30, hub_bias=0.4, sim_q=0.15, fault_types=BASE_TYPES + NOVEL_TYPES),
    "cm3": FaultConfig(fault_prob=0.06, dur_min=12, dur_max=35, hub_bias=0.5, sim_q=0.2, fault_types=BASE_TYPES + NOVEL_TYPES),
    "cm4": FaultConfig(fault_prob=0.08, dur_min=15, dur_max=45, hub_bias=0.5, sim_q=0.25, fault_types=NOVEL_TYPES),
}
ALL_REGIMES = {**REGIMES, **LADDER}


# ---------------------------------------------------------------------------------------------------------------
# Persistent-fault suite ("v3"): faults stay until they are remediated, so acting has real value and do-nothing is a
# floor, not the winner. Training distribution = persist_in_distribution.
PTRAIN = FaultConfig(fault_prob=0.02, persistent=True)
PERSIST_REGIMES: dict[str, FaultConfig] = {
    "persist_in_distribution": PTRAIN,
    "persist_high_rate": FaultConfig(fault_prob=0.04, persistent=True),
    "persist_novel_fault": FaultConfig(fault_prob=0.02, fault_types=NOVEL_TYPES, persistent=True),
    "persist_simultaneous": FaultConfig(fault_prob=0.02, sim_q=0.3, persistent=True),
    "persist_hub_targeted": FaultConfig(fault_prob=0.02, hub_bias=0.8, persistent=True),
    "persist_combined": FaultConfig(fault_prob=0.03, hub_bias=0.4, sim_q=0.15, fault_types=BASE_TYPES + NOVEL_TYPES, persistent=True),
    "persist_worst": FaultConfig(fault_prob=0.05, hub_bias=0.6, sim_q=0.25, fault_types=BASE_TYPES + NOVEL_TYPES, persistent=True),
}
ALL_REGIMES.update(PERSIST_REGIMES)

SUITES = {
    "legacy": {"train": TRAINING, "calib": "in_distribution",
               "regimes": ["in_distribution", "high_rate", "long_faults", "novel_fault", "simultaneous", "hub_targeted", "worst_case"]},
    "persistent": {"train": PTRAIN, "calib": "persist_in_distribution", "regimes": list(PERSIST_REGIMES)},
}
