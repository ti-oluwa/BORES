"""The live terminal panel of an ensemble: its members, their progress and the ensemble's totals."""

from __future__ import annotations

import collections
import functools
import json
import logging
import math
import threading
import time as clock
import typing
from pathlib import Path

import attrs

from bores.errors import ValidationError
from bores.filesystem.files import atomic_write
from bores.logs.utils import escape_control_characters, format_duration, warn_once
from bores.simulation.ensemble.displays import describe_counts
from bores.simulation.ensemble.observers import EnsembleInfo, EnsembleObserver, MemberProgress
from bores.simulation.monitoring.panel import (
    DRAWS_PER_SECOND,
    NEWTON_ALARM_FRACTION,
    NEWTON_WARN_FRACTION,
    PANEL_PADDING,
    get_load_style,
    get_tolerance_style,
)
from bores.simulation.monitoring.reports import RunInfo
from bores.types import Boolean, Integer, Number

if typing.TYPE_CHECKING:
    from rich.console import Console
    from rich.live import Live

    from bores.simulation.ensemble.results.base import (
        EnsembleSummary,
        MemberFailure,
        MemberResult,
    )
    from bores.simulation.monitoring.metrics import Metric

__all__ = ["EnsemblePanelObserver", "MemberRow"]

logger = logging.getLogger("bores.simulation.ensemble.panel")
"""Where the panel reports what it could not draw or save, once for each cause."""

ACTIVE_STATES = frozenset({"starting", "compiling", "running", "retrying"})
"""The states of a member that has started and not ended."""

ENDED_STATES = frozenset({"finished", "failed", "stopped", "skipped"})
"""The states of a member that has ended."""

STATE_STYLES: dict[str, str] = {
    "finished": "green",
    "failed": "red",
    "stopped": "yellow",
    "skipped": "yellow",
    "retrying": "yellow",
    "compiling": "dim",
    "starting": "dim",
}
"""The colour of each state in the table."""

BAR_WIDTH = 16
"""Columns of the progress bar of a running member."""

MEMBER_WIDTH_LIMIT = 24
"""Most columns the member's id takes in the table. A longer id is cut with an ellipsis."""

NOTE_LIMIT = 110
"""Most characters of a failure or a reason that the panel shows."""

NOTES_SHOWN = 3
"""Most failures and reasons listed under the table, the latest ones."""

MINIMUM_WIDTH = 60
"""The panel's width in columns below which only the columns that cannot be left out are drawn."""

RECORD_INTERVAL = 5.0
"""The default of `EnsemblePanelObserver.record_interval`: seconds between two saved snapshots."""

MAXIMUM_RECORD_BYTES = 4 * 2**20
"""The default of `EnsemblePanelObserver.maximum_record_bytes`: the size the saved snapshots may
take together. The oldest are dropped first, and the latest is always kept."""

MAXIMUM_RECORD_MEMBERS = 2000
"""Most members listed in one saved snapshot. The running ones come first, then the last to end. The
totals count every member."""

LAST_COLUMNS = ("memory", "try")
"""The optional columns that come after the metrics, and are the first to be left out."""

FIXED_COLUMNS_WIDTH = 24
"""Columns the member's day and step take with the gaps between the columns that cannot be left
out."""

METRIC_WIDTH = 12
"""Columns a metric's column is assumed to take."""

COLUMN_WIDTHS = {
    "dt (day)": 9,
    "newton": 7,
    "cuts": 5,
    "mass bal.": 10,
    "wall": 9,
    "left": 9,
    "memory": 9,
    "try": 4,
}
"""The columns the panel leaves out, one at a time from the last, when the terminal is too narrow
for all, with the columns each takes at most."""

OPTIONAL_COLUMNS = ("dt (day)", "newton", "cuts", "wall", "left", "mass bal.", "memory", "try")
"""The columns that may be left out for a narrow terminal, in the order they are kept."""


def finite(value: Number | None) -> Number | None:
    """
    Makes a number safe for a JSON file, which has no `NaN` or infinity.

    :param value: The number, or `None`.
    :returns: The number, or `None` where it is `None`, `NaN` or infinite.
    """
    if value is None:
        return None
    try:
        return value if math.isfinite(value) else None
    except TypeError:
        return None


def cut_note(text: str | None) -> str:
    """
    Makes a message from a case or a file fit one line of the panel.

    :param text: The message, `None` for none.
    :returns: The message with its control characters escaped, cut to `NOTE_LIMIT` characters.
    """
    if not text:
        return ""
    text = escape_control_characters(" ".join(text.split()))
    return text if len(text) <= NOTE_LIMIT else text[: NOTE_LIMIT - 1] + "…"


def never_raises(hook: typing.Callable[..., None]) -> typing.Callable[..., None]:
    """
    Wraps a hook of the panel so that whatever it raises is logged once and goes no further: an
    observer that raises is dropped from the ensemble, and a display is not worth that.

    :param hook: The hook.
    :returns: The hook that never raises an `Exception`.
    """

    @functools.wraps(hook)
    def guarded(self: EnsemblePanelObserver, *arguments: typing.Any) -> None:
        try:
            hook(self, *arguments)
        except Exception as error:
            warn_once(
                logger,
                hook.__name__,
                "The ensemble panel failed in %s (%r) and goes on without it.",
                hook.__name__,
                error,
            )

    return guarded


@attrs.define(kw_only=True)
class MemberRow:
    """What the panel knows of one member."""

    id: str
    """Id of the member."""

    state: str = "starting"
    """`"starting"`, `"compiling"`, `"running"`, `"retrying"`, or how the member ended:
    `"finished"`, `"failed"`, `"stopped"` or `"skipped"`."""

    simulation_time: Number = 0.0
    """Days the member simulates, `0` where it is not known."""

    started: Number = 0.0
    """The panel's clock, in seconds, when the member's latest attempt started."""

    time: Number = 0.0
    """Days simulated so far."""

    step: Integer = 0
    """Accepted steps so far."""

    step_size: Number = 0.0
    """Size of the latest step, in days."""

    newton_iterations: Integer = 0
    """Newton iterations of the latest step while it runs, of the whole run once it ended."""

    newton_total: Integer = 0
    """Newton iterations of the accepted steps so far."""

    cuts: Integer = 0
    """Steps cut so far."""

    mass_balance: Number | None = None
    """The largest mass balance error of the latest step's components while it runs, the run's
    largest once it ended. `None` where not known."""

    wall_time: Number | None = None
    """Seconds the member's last attempt took, once it ended."""

    peak_memory: Integer | None = None
    """Most resident memory, in bytes, seen while the member ran, once it ended."""

    attempts: Integer = 0
    """Times the member was started."""

    note: str = ""
    """Why the member failed, was stopped or was skipped, or what failed it last when it is
    started again."""

    metrics: dict[str, Number] = attrs.field(factory=dict)
    """The latest value of each metric."""

    tolerance: Number = 0.0
    """Mass balance error the member's solver accepts, `0` where not known."""

    maximum_newton: Integer = 0
    """Most Newton iterations a step may take, `0` where not known."""

    @property
    def fraction(self) -> Number:
        """The share of the simulated time done, from 0 to 1."""
        if self.state == "finished":
            return 1.0
        if self.simulation_time <= 0.0:
            return 0.0
        return min(1.0, max(0.0, self.time / self.simulation_time))

    def seconds_left(self, *, now: Number) -> Number | None:
        """
        Estimates how long a running member has to go, from its pace so far.

        :param now: The panel's clock, in seconds.
        :returns: The seconds, `None` if the member has not progressed or has ended.
        """
        if self.state != "running" or self.fraction <= 0.0:
            return None
        return (now - self.started) * (1.0 - self.fraction) / self.fraction


class EnsemblePanelObserver(EnsembleObserver):
    """Displays a live terminal table of the members and the ensemble's totals.

    Each running member shows its progress, step, size of step, Newton iterations, cuts, mass
    balance error, time spent and time left, and its metrics. A member that ended stays for the
    last few, with its time, memory and why it failed. Above the table are the totals: members
    ended, running, failed and queued, how many members an hour the ensemble gets through, and
    when it is done.

    The panel is drawn on a timer, at most `draws_per_second` times a second, and stays visible
    afterwards. Where the output is no terminal and no notebook, a line is written for each member
    that ends, and the final panel at the end. Nothing in the panel raises: what cannot be drawn
    or saved is logged once, and the ensemble goes on. With `record` set, snapshots of the table
    are saved to a file of JSON lines, to read after the run.
    """

    def __init__(
        self,
        *,
        maximum_rows: Integer = 12,
        draws_per_second: Number = DRAWS_PER_SECOND,
        padding: tuple[Integer, Integer] = PANEL_PADDING,
        console: Console | None = None,
        record: Path | str | None = None,
        record_interval: Number = RECORD_INTERVAL,
        maximum_record_bytes: Integer = MAXIMUM_RECORD_BYTES,
        maximum_record_members: Integer = MAXIMUM_RECORD_MEMBERS,
    ) -> None:
        """
        :param maximum_rows: Members shown at once: the running ones first, then the last to end.
            At least 1.
        :param draws_per_second: The most times a second the terminal is drawn.
        :param padding: The blank space around the panel's content, as the lines above and below
            and the columns either side, `(vertical, horizontal)`.
        :param console: The `rich` console to draw to, `None` for the default one.
        :param record: File to save snapshots of the table to, as JSON lines. `None` (the
            default) saves nothing. Each line has the time, the ensemble's totals and a row for
            each member. The file is replaced as a whole, so it is complete whenever it is read.
        :param record_interval: Seconds between two saved snapshots. The end of a member and the
            end of the ensemble are saved at once.
        :param maximum_record_bytes: The size all the saved snapshots may take together, at least
            one is kept. The oldest are dropped first.
        :param maximum_record_members: Most members listed in a saved snapshot.
        :raises ValidationError: If `draws_per_second` or `record_interval` is not positive, or
            `padding` is not two whole numbers that are at least 0.
        """
        if not draws_per_second > 0:
            raise ValidationError(
                f"`draws_per_second` must be positive, not {draws_per_second!r}."
            )
        if not record_interval > 0:
            raise ValidationError(f"`record_interval` must be positive, not {record_interval!r}.")
        if len(padding) != 2 or any(int(value) != value or value < 0 for value in padding):
            raise ValidationError(
                f"`padding` must be two whole numbers that are at least 0, not {padding!r}."
            )
        self.maximum_rows = max(1, int(maximum_rows))
        self.draws_per_second = float(draws_per_second)
        """The most times a second the terminal is drawn."""
        self.padding = (int(padding[0]), int(padding[1]))
        """The blank lines above and below, and columns either side, of the panel's content."""
        self.console = console
        """The console drawn to, `None` for the default one."""
        self.record = Path(record) if record is not None else None
        """The file the snapshots are saved to, `None` for none."""
        self.record_interval = float(record_interval)
        """Seconds between two saved snapshots."""
        self.maximum_record_bytes = max(1, int(maximum_record_bytes))
        """The size the saved snapshots may take together."""
        self.maximum_record_members = max(1, int(maximum_record_members))
        """Most members listed in a saved snapshot."""
        self.live: Live | None = None
        self.info: EnsembleInfo | None = None
        self.lock = threading.RLock()
        """Held while the panel's state changes or is read: it is drawn from the thread of the
        `rich` live display, and updated from the thread that iterates over the ensemble."""
        self.started = clock.perf_counter()
        self.rows: dict[str, MemberRow] = {}
        """The members that started, in the order they started or ended: an ended member moves to
        the back."""
        self.retries: list[str] = []
        """A line for each time a member was started again, the last one shown."""
        self.is_compiling = False
        """Whether the pilot has not taken a step yet."""
        self.retry_count = 0
        """Times a member was started again after a failure."""
        self.summary: EnsembleSummary | None = None
        """The ensemble's summary, once it has ended."""
        self.error: BaseException | None = None
        """What ended the ensemble early, if anything did."""
        self.snapshots: collections.deque[bytes] = collections.deque()
        """The saved snapshots, one JSON line each, the oldest first."""
        self.snapshot_bytes = 0
        """Bytes of `snapshots`."""
        self.recorded_at: float | None = None
        """When a snapshot was last saved, `None` before the first."""
        self.is_interactive = True
        """Whether the console is a terminal or a notebook, where the panel updates in place."""

    def now(self) -> Number:
        """
        Reads the panel's clock.

        :returns: Seconds from an arbitrary start.
        """
        return clock.perf_counter()

    def on_ensemble_start(self, info: EnsembleInfo) -> None:
        """
        Starts the live display and takes the first snapshot.

        :param info: The ensemble.
        """
        from rich.live import Live

        with self.lock:
            self.info = info
            self.is_compiling = info.pilot
            self.started = self.now()
            self.rows = {}
            self.retries = []
            self.retry_count = 0
            self.summary = None
            self.error = None
            self.snapshots.clear()
            self.snapshot_bytes = 0
            self.recorded_at = None
        try:
            self.live = Live(
                console=self.console,
                get_renderable=self.render_safely,
                refresh_per_second=self.draws_per_second,
                transient=False,
            )
            self.is_interactive = bool(self.live.console.is_terminal) or bool(
                self.live.console.is_jupyter
            )
            self.live.start()
        except Exception as error:
            self.live = None
            warn_once(
                logger,
                "start",
                "The ensemble panel cannot start its display (%r) and draws nothing.",
                error,
            )
        self.save_snapshot(force=True)

    @never_raises
    def on_member_start(self, member: str, info: RunInfo) -> None:
        """
        Adds a running member, or takes one that is started again back to the start.

        :param member: Id of the member.
        :param info: What its run is about.
        """
        options = info.runspec.newton_options
        with self.lock:
            previous = self.rows.pop(member, None)
            self.rows[member] = MemberRow(
                id=member,
                state="compiling" if self.is_compiling else "starting",
                simulation_time=info.simulation_time,
                started=self.now(),
                attempts=(previous.attempts if previous is not None else 0) + 1,
                tolerance=options.mass_balance_tolerance or options.newton_tolerance,
                maximum_newton=options.maximum_newton_iterations,
                note=previous.note if previous is not None else "",
            )

    @never_raises
    def on_member_progress(self, progress: MemberProgress) -> None:
        """
        Updates a running member with its latest step.

        :param progress: The member's latest step and its cuts so far.
        """
        report = progress.report
        with self.lock:
            self.is_compiling = False
            row = self.rows.get(progress.member)
            if row is None or row.state in ENDED_STATES:
                return
            row.state = "running"
            row.time = report.time
            row.step = report.step
            row.step_size = report.step_size
            row.newton_iterations = report.newton_iterations
            row.newton_total = progress.newton_iterations
            row.cuts = progress.rejections
            row.mass_balance = max(map(float, report.mass_balance), default=None)
            row.metrics.update(report.metrics)
        self.save_snapshot()

    @never_raises
    def on_member_retry(self, member: str, attempt: Integer, failure: MemberFailure) -> None:
        """
        Marks a member that failed and starts again.

        :param member: Id of the member.
        :param attempt: Which attempt it is now.
        :param failure: What the attempt before it failed with.
        """
        with self.lock:
            row = self.rows.get(member)
            if row is not None:
                row.state = "retrying"
                row.note = cut_note(f"{failure.kind.value}: {failure.message}")
            self.retries.append(f"{member}: {failure.kind.value}, attempt {attempt} starts")
            del self.retries[: -self.maximum_rows]
            self.retry_count += 1

    @never_raises
    def on_member_end(self, result: MemberResult) -> None:
        """
        Moves a member that ended to the ended ones and writes a line where the output is no
        terminal.

        :param result: How the member ended.
        """
        with self.lock:
            previous = self.rows.pop(result.id, None)
            row = previous if previous is not None else MemberRow(id=result.id)
            row.state = result.status.value
            row.wall_time = result.wall_time
            row.peak_memory = result.peak_memory
            row.attempts = max(row.attempts, result.attempts)
            if result.failure is not None:
                row.note = cut_note(f"{result.failure.kind.value}: {result.failure.message}")
            elif result.reason:
                row.note = cut_note(result.reason)
            reached = result.summary
            if reached is not None:
                row.step = reached.steps
                row.newton_iterations = reached.newton_iterations
                row.newton_total = reached.newton_iterations
                row.cuts = reached.rejections
                row.time = reached.time
                row.mass_balance = finite(reached.maximum_mass_balance_error)
            row.metrics.clear()
            self.rows[result.id] = row
            line = self.describe_totals()
        if not self.is_interactive:
            self.write_line(
                f"{result.id}: {row.state}{': ' + row.note if row.note else ''}; {line}"
            )
        self.save_snapshot(force=True)

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        """
        Draws the final panel, saves the last snapshot and gives the terminal back, whatever
        happened to the drawing.

        :param summary: What the members did.
        :param error: What ended the ensemble early, if anything did.
        """
        with self.lock:
            self.summary = summary
            self.error = error
            live, self.live = self.live, None
        try:
            self.save_snapshot(force=True, final=True)
        finally:
            if live is not None:
                # The last draw is the stop's own. Whatever happens to it, the thread of the
                # display ends and the terminal is given back
                try:
                    live.stop()
                except Exception as failure:
                    warn_once(logger, "stop", "The ensemble panel cannot stop (%r).", failure)

    def write_line(self, text: str) -> None:
        """
        Writes a line to the console, for output that is no terminal. A failure is logged once.

        :param text: The line.
        """
        try:
            from rich.console import Console
            from rich.text import Text

            console = self.console if self.console is not None else Console()
            console.print(Text(text), soft_wrap=True)
        except Exception as error:
            warn_once(logger, "line", "The ensemble panel cannot write a line (%r).", error)

    def counts(self) -> dict[str, Integer]:
        """
        Counts the members by where they are. The caller holds the lock.

        :returns: The count of `total`, `resumed`, `running`, `queued`, `ended`, `finished`,
            `failed`, `stopped`, `skipped`, `retried` and `attempts`. Members that an earlier run
            finished count as ended and finished.
        """
        info = self.info
        total = len(info.member_ids) if info is not None else 0
        resumed = len(info.resumed_ids) if info is not None else 0
        states = collections.Counter(row.state for row in self.rows.values())
        running = sum(states[name] for name in ACTIVE_STATES)
        ended = sum(states[name] for name in ENDED_STATES) + resumed
        return {
            "total": total,
            "resumed": resumed,
            "running": running,
            "queued": max(0, total - ended - running),
            "ended": ended,
            "finished": states["finished"] + resumed,
            "failed": states["failed"],
            "stopped": states["stopped"],
            "skipped": states["skipped"],
            "retried": self.retry_count,
        }

    def estimate(self) -> tuple[Number | None, Number | None]:
        """
        Estimates how fast the ensemble goes and how long it has to go. The caller holds the lock.

        A running member counts for the share of its time it has done, so the first member's
        progress is not lost until it ends.

        :returns: Members an hour and seconds left, each `None` while it cannot be told.
        """
        counts = self.counts()
        now = self.now()
        elapsed = now - self.started
        done = counts["ended"] - counts["resumed"]
        done += sum(row.fraction for row in self.rows.values() if row.state in ACTIVE_STATES)
        if elapsed <= 0.0 or done <= 0.0:
            return None, None
        rate = done / elapsed
        left = (counts["total"] - counts["resumed"] - done) / rate
        return rate * 3600.0, max(0.0, left)

    def describe_totals(self) -> str:
        """
        Says in one line where the ensemble is. The caller holds the lock.

        :returns: Such as `"2 of 3 ended, 1 running, 1 failed, elapsed 12s, 4.2 members/h, left 1m"`.
        """
        counts = self.counts()
        rate, left = self.estimate()
        parts = [
            f"{counts['ended']} of {counts['total']} ended",
            f"{counts['running']} running",
            f"{counts['failed']} failed",
        ]
        if counts["queued"]:
            parts.append(f"{counts['queued']} queued")
        for name in ("stopped", "skipped"):
            if counts[name]:
                parts.append(f"{counts[name]} {name}")
        parts.append(f"elapsed {format_duration(self.now() - self.started)}")
        if rate is not None and left is not None and self.summary is None:
            parts.append(f"{rate:.1f} members/h")
            parts.append(f"left {format_duration(left)}")
        if self.is_compiling and self.summary is None:
            parts.append("compiling")
        return ", ".join(parts)

    def pick_columns(
        self,
        *,
        width: Integer,
        member_width: Integer,
        metrics: Integer,
        available: typing.Collection[str],
    ) -> list[str]:
        """
        Picks the optional columns that fit a terminal, so nothing is cut off at its edge.

        :param width: Columns of the terminal.
        :param member_width: Columns the member's id takes.
        :param metrics: Number of metric columns, which come before `LAST_COLUMNS`.
        :param available: The optional columns that have anything to show.
        :returns: The names of the optional columns kept, in the order of the table. A column is
            kept only if all before it are.
        """
        if width < MINIMUM_WIDTH:
            return []
        used = 2 * self.padding[1] + member_width + BAR_WIDTH + FIXED_COLUMNS_WIDTH
        kept: list[str] = []
        wanted = [(name, COLUMN_WIDTHS[name]) for name in OPTIONAL_COLUMNS if name in available]
        first_last = next(
            (i for i, (name, _) in enumerate(wanted) if name in LAST_COLUMNS), len(wanted)
        )
        wanted[first_last:first_last] = [
            (f"metric:{index}", METRIC_WIDTH) for index in range(metrics)
        ]
        for name, column_width in wanted:
            if used + column_width + 2 > width:
                break
            kept.append(name)
            used += column_width + 2
        return kept

    def build_row(
        self, *, row: MemberRow, now: Number, metrics: tuple[Metric, ...]
    ) -> dict[str, typing.Any]:
        """
        Builds the cells of a member, by the name of the column. The caller holds the lock.

        :param row: The member.
        :param now: The panel's clock, in seconds.
        :param metrics: The metrics shown, a column each.
        :returns: The cell of each column. A cell that cannot be built is `"?"`.
        """
        from rich.progress_bar import ProgressBar
        from rich.text import Text

        cells: dict[str, typing.Any] = {}
        is_active = row.state in ACTIVE_STATES
        if row.state == "running":
            cells["state"] = ProgressBar(
                total=float(row.simulation_time or 1.0),
                completed=float(row.time),
                width=BAR_WIDTH,
            )
        else:
            cells["state"] = Text(row.state, style=STATE_STYLES.get(row.state, ""))
        cells["day"] = f"{row.time:g}" if row.step else ""
        cells["step"] = f"{row.step}" if row.step else ""
        cells["dt (day)"] = f"{row.step_size:.3g}" if is_active and row.step else ""
        if row.step:
            cells["newton"] = Text(
                f"{row.newton_iterations}",
                style=get_load_style(
                    value=row.newton_iterations,
                    limit=row.maximum_newton,
                    warn_fraction=NEWTON_WARN_FRACTION,
                    alarm_fraction=NEWTON_ALARM_FRACTION,
                )
                if is_active
                else "",
            )
            cells["cuts"] = Text(f"{row.cuts}", style="yellow" if row.cuts else "dim")
        else:
            cells["newton"] = cells["cuts"] = ""
        if row.mass_balance is not None:
            cells["mass bal."] = Text(
                f"{row.mass_balance:.1e}",
                style=get_tolerance_style(value=row.mass_balance, tolerance=row.tolerance),
            )
        else:
            cells["mass bal."] = ""
        wall = row.wall_time if row.wall_time is not None else now - row.started
        cells["wall"] = format_duration(wall) if is_active or row.wall_time is not None else ""
        left = row.seconds_left(now=now)
        cells["left"] = format_duration(left) if left is not None else ""
        cells["memory"] = (
            f"{row.peak_memory / 2**20:,.0f} MiB" if row.peak_memory is not None else ""
        )
        cells["try"] = f"{row.attempts}" if row.attempts > 1 else ""
        for index, one in enumerate(metrics):
            try:
                cells[f"metric:{index}"] = (
                    one.render(row.metrics[one.name]) if one.name in row.metrics else "-"
                )
            except Exception:
                cells[f"metric:{index}"] = "?"
        return cells

    def render_safely(self) -> typing.Any:
        """
        Builds the panel for the live display, which draws it from its own thread.

        :returns: The `rich` renderable. If the panel cannot be built, a line says so, and the
            reason is logged once.
        """
        from rich.text import Text

        try:
            return self.render()
        except Exception as error:
            warn_once(logger, "render", "The ensemble panel cannot be drawn (%r).", error)
            try:
                with self.lock:
                    return Text(self.describe_totals())
            except Exception:
                return Text("BORES ensemble")

    def render(
        self,
        *,
        summary: EnsembleSummary | None = None,
        error: BaseException | None = None,
    ) -> typing.Any:
        """
        Builds the panel from what was heard so far.

        :param summary: The ensemble's summary, once it has ended. By default the one the panel
            was given at the end.
        :param error: What ended the ensemble early, if anything did. By default the one the
            panel was given.
        :returns: The `rich` renderable.
        """
        from rich.console import Console, Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        with self.lock:
            summary = summary if summary is not None else self.summary
            error = error if error is not None else self.error
            info = self.info
            metrics = info.metrics if info is not None else ()
            now = self.now()
            console = (
                self.live.console
                if self.live is not None
                else (self.console if self.console is not None else Console())
            )
            ended = [row for row in self.rows.values() if row.state in ENDED_STATES]
            running = [row for row in self.rows.values() if row.state in ACTIVE_STATES]
            shown = running[: self.maximum_rows]
            room = self.maximum_rows - len(shown)
            shown += ended[-room:] if room > 0 else []
            hidden = len(running) + len(ended) - len(shown)

            member_width = min(MEMBER_WIDTH_LIMIT, max([6, *(len(row.id) for row in shown)]))
            available = set(OPTIONAL_COLUMNS) - set(LAST_COLUMNS)
            if any(row.peak_memory is not None for row in shown):
                available.add("memory")
            if any(row.attempts > 1 for row in shown):
                available.add("try")
            kept = self.pick_columns(
                width=console.width,
                member_width=member_width,
                metrics=len(metrics),
                available=available,
            )
            table = Table(box=None, pad_edge=False)
            table.add_column(
                "member", style="cyan", max_width=member_width, overflow="ellipsis", no_wrap=True
            )
            table.add_column("state")
            table.add_column("day", justify="right")
            table.add_column("step", justify="right")
            for name in kept:
                if name.startswith("metric:"):
                    table.add_column(metrics[int(name.split(":")[1])].name, justify="right")
                else:
                    table.add_column(name, justify="right")
            for row in shown:
                cells = self.build_row(row=row, now=now, metrics=metrics)
                table.add_row(
                    Text(row.id),
                    cells["state"],
                    cells["day"],
                    cells["step"],
                    *(cells[name] for name in kept),
                )

            notes = [
                f"{row.id}: {row.note}"
                for row in ended
                if row.note and row.state in {"failed", "stopped", "skipped"}
            ][-NOTES_SHOWN:]
            counts = self.counts()
            parts: list[typing.Any] = [
                Text(self.describe_totals(), style="bold"),
                "",
                table,
            ]
            if hidden > 0:
                parts.append(Text(f"... and {hidden} more", style="dim"))
            if notes:
                parts += ["", *(Text(note, style="red") for note in notes)]
            if self.retries:
                parts += [
                    "",
                    Text(f"{counts['retried']} retried, last {self.retries[-1]}", style="yellow"),
                ]

            border = "cyan"
            subtitle = None
            if error is not None:
                border = "red"
                subtitle = f"failed: {type(error).__name__}"
            elif summary is not None:
                border = "yellow" if len(summary.finished) < counts["total"] else "green"
                subtitle = describe_counts(summary)
            return Panel(
                Group(*parts),
                title=f"BORES · {info.name}" if info is not None else "BORES",
                subtitle=subtitle,
                border_style=border,
                padding=self.padding,
                expand=False,
            )

    def make_snapshot(self, *, final: Boolean) -> dict[str, typing.Any]:
        """
        Describes the table as data, for the saved record. The caller holds the lock.

        :param final: Whether the ensemble has ended.
        :returns: The snapshot: the wall-clock time, the totals and a row for each member.
        """
        rate, left = self.estimate()
        now = self.now()
        rows = [row for row in self.rows.values() if row.state in ACTIVE_STATES]
        rows += [row for row in self.rows.values() if row.state in ENDED_STATES][
            -max(0, self.maximum_record_members - len(rows)) :
        ]
        info = self.info
        return {
            "time": clock.time(),
            "elapsed": finite(now - self.started),
            "final": bool(final),
            "name": info.name if info is not None else None,
            "error": cut_note(repr(self.error)) if self.error is not None else None,
            "totals": {
                **self.counts(),
                "members_per_hour": finite(rate),
                "seconds_left": finite(left),
            },
            "members": [
                {
                    "id": row.id,
                    "state": row.state,
                    "progress": finite(row.fraction),
                    "time": finite(row.time),
                    "step": row.step,
                    "step_size": finite(row.step_size),
                    "newton_iterations": row.newton_iterations,
                    "newton_total": row.newton_total,
                    "cuts": row.cuts,
                    "mass_balance": finite(row.mass_balance),
                    "wall_time": finite(
                        row.wall_time if row.wall_time is not None else now - row.started
                    ),
                    "seconds_left": finite(row.seconds_left(now=now)),
                    "peak_memory": row.peak_memory,
                    "attempts": row.attempts,
                    "note": row.note,
                    "metrics": {name: finite(value) for name, value in row.metrics.items()},
                }
                for row in rows
            ],
        }

    def save_snapshot(self, *, force: Boolean = False, final: Boolean = False) -> None:
        """
        Saves a snapshot of the table to `record`, if it is set and the interval has passed. The
        file keeps the latest snapshots within `maximum_record_bytes`. A failure to write is
        logged once, and the next snapshot tries again.

        :param force: Save even if the interval has not passed.
        :param final: Whether the ensemble has ended.
        """
        if self.record is None:
            return
        try:
            with self.lock:
                now = self.now()
                if (
                    not force
                    and self.recorded_at is not None
                    and now - self.recorded_at < self.record_interval
                ):
                    return
                self.recorded_at = now
                line = (
                    json.dumps(
                        self.make_snapshot(final=final),
                        separators=(",", ":"),
                        allow_nan=False,
                        default=str,
                    ).encode("ascii")
                    + b"\n"
                )
                self.snapshots.append(line)
                self.snapshot_bytes += len(line)
                while self.snapshot_bytes > self.maximum_record_bytes and len(self.snapshots) > 1:
                    self.snapshot_bytes -= len(self.snapshots.popleft())
                content = b"".join(self.snapshots)
            with atomic_write(self.record, mode="wb") as file:
                file.write(content)
        except Exception as error:
            warn_once(logger, "record", "The ensemble panel cannot save its record (%r).", error)
