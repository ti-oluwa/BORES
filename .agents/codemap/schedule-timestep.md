# schedule/ and timestep/ — event-driven model edits and time control

## schedule/ (generic, model-agnostic; `ModelT` is normally `CompiledBlackOilModel`)
- `base.py`: `Event` Protocol (callable `(model, context) -> bool`), `Action` Protocol (`(model, context) -> model`), `ScheduleItem(event, action, name, max_firings, min_interval)`, **`Schedule(items)`** (`apply`, `advance(model, context)` fires due items, `get_time_targets`, `validate`, `get/get_all`), `ScheduleContext(time, previous_time, time_step, previous_time_step, step_size, start_date, unit_system, extra, firings)` (`extra` carries `"workspace"`, `"timer"`, …), `Firings` (per-run counters; Serializable).
- `events.py`: `TimeEvent, TimeWindowEvent, TimeStepEvent, DateEvent, IntervalEvent, ThresholdEvent (+ComparisonOperator, level_triggered), AllOf, AnyOf`. Time-based ones expose `get_time_targets` so the Timer lands exactly on them.
- `actions.py`: `EndRun(reason)`, `NoOp(label)`, `RunSequence(actions)`.
- `utils.py`: `at(time, action)`, `item`, `schedule`, `all_of`, `any_of` factories.
- `summary.py` (868L): `Summary` Protocol (`key`, `get_value(model, context)`), `SummaryRecord`, **`SummaryReport(StoreSerializable)`** (records list + key index; `series(key)`, `last`, `at`, `between`, `as_dataframe`), `RecordSummary(quantities)` action, `build_summary_schedule`, `record_every/record_at`.
- Well-specific events/actions live in `wells/schedule.py`; reservoir summary vectors in `reservoir/summary.py`, well/field in `wells/summary.py`, timing in `timestep/summary.py`.

## timestep/
- `control.py` (1477L): **`Timer`** — adaptive time stepper: initial/min/max step, `simulation_time`, `unit_system`, `time_targets`, CFL (`maximum_cfl`, `cfl_safety_margin`), growth (`ramp_up_factor`, `maximum_growth_per_step`, cooldown, smoothing), backoff (`backoff_factor`, aggressive), MBE limits (absolute/relative per phase and total), `maximum_rejections`, `target_utilization`, `metrics_history_size`, `enforce_constant_step_size`. API: `next_step`, `propose_step_size`, `reject_step`, `is_acceptable`, `check_mbe_violations`, `add_time_targets/update_time_targets`, `retune(settings)`, `done`, `is_last_step`, `time_remaining`, `average_cfl/newton_iterations`; `StepMetrics`, `TimerState` (TypedDict for serialization), helper `Time(days=…, …)` converts components to the unit system's time. (This is a refactor of `simulation.old/timing.py`.)
- `targets.py`: `TimeTargets(times, periodic)` (`next_after`, `snap`, `scaled`), `PeriodicTarget(every,start,end)`, Protocols `SupportsTimeTargets` (Schedule) / `SupportsReportTimes` (DeckFile), `build_time_targets`.
- `deck.py`: `load_timer` (schedule length from TSTEP/DATES + TUNING in effect at start → `tuning_to_timer_settings`), `load_timer_schedule` (later TUNING → `RetuneTimer` items), summary vectors for TIMESTEP/NEWTON.
- `schedule.py`: `RetuneTimer(settings)` action; `summary.py`: `TimeStepSize`, `NewtonIterations` vectors (read `context.extra["timer"]`).
