"""What the machine can give an ensemble: cores, memory, and how to split them over workers."""

from bores.simulation.ensemble.resources.planning import (
    ExecutionPlan,
    SystemInfo,
    available_core_count,
    available_memory,
    detect_container,
    detect_system_info,
    estimate_member_memory,
    memory_allows_launch,
    plan_execution,
    read_cgroup_cpu_limit,
    read_cgroup_memory,
    read_cpuset_core_count,
    set_numba_thread_count,
    thread_budget_environment,
    thread_environment,
)

__all__ = [
    "ExecutionPlan",
    "SystemInfo",
    "available_core_count",
    "available_memory",
    "detect_container",
    "detect_system_info",
    "estimate_member_memory",
    "memory_allows_launch",
    "plan_execution",
    "read_cgroup_cpu_limit",
    "read_cgroup_memory",
    "read_cpuset_core_count",
    "set_numba_thread_count",
    "thread_budget_environment",
    "thread_environment",
]
