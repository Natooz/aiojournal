"""Tests for the asynchronous batch runner."""

import asyncio
import signal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aiojournal import AsyncBatchRunner


@pytest.mark.parametrize("max_concurrency", [2, None])
async def test_map_preserves_order_and_limits_concurrency(
    max_concurrency: int | None,
) -> None:
    num_active_calls = 0
    max_num_active_calls = 0

    async def tracked_double(value: int) -> int:
        nonlocal max_num_active_calls, num_active_calls
        num_active_calls += 1
        assert runner.num_active_count == num_active_calls
        max_num_active_calls = max(max_num_active_calls, num_active_calls)
        await asyncio.sleep(0.01)
        num_active_calls -= 1
        return value * 2

    runner = AsyncBatchRunner(
        max_concurrency=max_concurrency, max_num_task_starts_per_duration=(4, 1)
    )
    results = await runner.map(
        tracked_double,
        args_list=[{"value": value} for value in range(4)],
        task_ids=[str(value) for value in range(4)],
    )

    assert results == [0, 2, 4, 6]
    assert max_num_active_calls == (max_concurrency or 4)
    assert runner.num_active_count == 0


async def test_run_one_timeout_cancels_the_call() -> None:
    runner = AsyncBatchRunner(max_concurrency=1, task_timeout=0.02)
    slow_call = asyncio.create_task(asyncio.sleep(1))

    with pytest.raises(asyncio.TimeoutError):
        await runner.run_one(lambda: slow_call, task_id="slow")

    assert slow_call.cancelled()
    assert runner.num_active_count == 0


async def test_task_timeout_excludes_queue_time_and_records_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = AsyncBatchRunner(
        max_concurrency=1,
        min_interval_between_task_starts=0.06,
        task_timeout=0.02,
        results_file_path=tmp_path / "results.csv",
    )
    # The second call waits longer than its timeout before it can start.
    results = await runner.map(
        asyncio.sleep,
        args_list=[{"delay": 1}, {"delay": 0, "result": "done"}],
        task_ids=["slow", "next"],
        progress_bar_desc="Batch",
    )

    assert isinstance(results[0], asyncio.TimeoutError)
    assert results[1] == "done"
    assert "2/2" in capsys.readouterr().err
    slow, following = runner.read_results_csv()
    assert slow["task_id"] == "slow"
    assert slow["success"] == "False"
    assert slow["result"] == ""
    assert "TimeoutError" in slow["error"]
    assert following["result"] == "done"


async def test_timeout_with_raise_on_failure_skips_queued_calls(tmp_path: Path) -> None:
    runner = AsyncBatchRunner(
        max_concurrency=1, task_timeout=0.02, results_file_path=tmp_path / "results.csv"
    )
    with pytest.raises(asyncio.TimeoutError):
        await runner.gather(
            [{"func": asyncio.sleep, "delay": 1}, {"func": asyncio.sleep, "delay": 0}],
            task_ids=["slow", "queued"],
            raise_on_failure=True,
        )

    assert [row["task_id"] for row in runner.read_results_csv()] == ["slow"]
    assert runner.num_active_count == 0


@pytest.mark.parametrize("max_concurrency", [None, 2])
@pytest.mark.parametrize(
    (
        "max_num_task_starts_per_duration",
        "min_interval_between_task_starts",
        "expected_starts",
    ),
    [
        ((2, 60), None, [0, 0, 60, 60, 120]),
        (None, 0.02, [0, 0.02, 0.04, 0.06, 0.08]),
        ((2, 60), 0.02, [0, 0.02, 60, 60.02, 120]),
        ((1, 0.01), 0.02, [0, 0.02, 0.04, 0.06, 0.08]),
    ],
)
async def test_start_limits_are_shared_between_call_and_gather(
    monkeypatch: pytest.MonkeyPatch,
    max_concurrency: int | None,
    max_num_task_starts_per_duration: tuple[int, float] | None,
    min_interval_between_task_starts: float | None,
    expected_starts: list[float],
) -> None:
    # Advance only the runner's clock so long windows have exact, fast tests.
    now = 0.0

    async def advance_time(seconds: float) -> None:
        nonlocal now
        now += seconds

    async def record_start() -> float:
        return now

    monkeypatch.setattr(
        "aiojournal.async_runner.time",
        SimpleNamespace(monotonic=lambda: now, time=lambda: now),
    )
    monkeypatch.setattr(asyncio, "sleep", advance_time)

    runner = AsyncBatchRunner(
        max_concurrency=max_concurrency,
        max_num_task_starts_per_duration=max_num_task_starts_per_duration,
        min_interval_between_task_starts=min_interval_between_task_starts,
        # Use asyncio.sleep so the fake clock controls the delays.
        finish_running_tasks_on_interrupt=False,
    )
    first_start = await runner.run_one(record_start, task_id="first")
    other_starts = await runner.gather(
        [{"func": record_start}] * 4, task_ids=list("abcd")
    )

    assert [first_start, *other_starts] == pytest.approx(expected_starts)


async def test_start_limits_allow_slow_tasks_to_overlap() -> None:
    runner = AsyncBatchRunner(
        max_concurrency=2,
        max_num_task_starts_per_duration=(1, 0.02),
        min_interval_between_task_starts=0.01,
    )
    second_started = asyncio.Event()

    async def first() -> float:
        start = asyncio.get_running_loop().time()
        await asyncio.sleep(0)
        assert runner.num_active_count == 1
        await second_started.wait()
        return start

    async def second() -> float:
        second_started.set()
        assert runner.num_active_count == 2
        return asyncio.get_running_loop().time()

    first_start, second_start = await asyncio.wait_for(
        runner.gather(
            [{"func": first}, {"func": second}],
            task_ids=["first", "second"],
            raise_on_failure=True,
        ),
        timeout=2,
    )
    assert second_start - first_start >= 0.019


@pytest.mark.parametrize(
    ("max_num_task_starts_per_duration", "min_interval_between_task_starts"),
    [((1, 60), None), (None, 60)],
)
async def test_raise_on_failure_wakes_calls_waiting_to_start(
    max_num_task_starts_per_duration: tuple[int, float] | None,
    min_interval_between_task_starts: float | None,
) -> None:
    failure_message = "failed on purpose"
    started_calls = []

    async def fail() -> None:
        started_calls.append("failure")
        await asyncio.sleep(0)
        raise ValueError(failure_message)

    async def queued() -> None:
        started_calls.append("queued")

    runner = AsyncBatchRunner(
        max_num_task_starts_per_duration=max_num_task_starts_per_duration,
        min_interval_between_task_starts=min_interval_between_task_starts,
    )
    assert runner.max_concurrency is None
    with pytest.raises(ValueError, match=failure_message):
        await asyncio.wait_for(
            runner.gather(
                [{"func": fail}, {"func": queued}, {"func": queued}],
                task_ids=["failure", "queued", "also-queued"],
                raise_on_failure=True,
            ),
            timeout=2,
        )

    assert started_calls == ["failure"]
    assert runner.num_active_count == 0


@pytest.mark.parametrize("progress_bar_desc", [None, "Batch"])
async def test_gather_returns_exceptions_and_records_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], progress_bar_desc: str | None
) -> None:
    failure_message = "failed on purpose"

    async def succeed(value: int) -> int:
        return value

    async def fail() -> None:
        raise ValueError(failure_message)

    runner = AsyncBatchRunner(
        max_concurrency=2, results_file_path=tmp_path / "nested" / "results.csv"
    )
    results = await runner.gather(
        [{"func": succeed, "value": 3}, {"func": fail}],
        task_ids=["success", "failure"],
        progress_bar_desc=progress_bar_desc,
    )
    recorded_results_by_task_id = {
        result["task_id"]: result for result in runner.read_results_csv()
    }

    assert results[0] == 3
    assert isinstance(results[1], ValueError)
    progress_output = capsys.readouterr().err
    assert ("2/2" in progress_output) == (progress_bar_desc is not None)
    assert "Finishing running tasks" not in progress_output
    assert recorded_results_by_task_id["success"]["success"] == "True"
    assert recorded_results_by_task_id["success"]["result"] == "3"
    assert recorded_results_by_task_id["failure"]["success"] == "False"
    assert recorded_results_by_task_id["failure"]["error"] == failure_message


@pytest.mark.parametrize("progress_bar_desc", [None, "test batch"])
async def test_raise_on_failure_finishes_active_calls_and_skips_queued(
    progress_bar_desc: str | None,
) -> None:
    failure_message = "failed on purpose"
    active_call_started = asyncio.Event()
    failure_triggered = asyncio.Event()
    started_task_names = []
    completed_task_names = []

    async def execute(task_name: str) -> str:
        started_task_names.append(task_name)

        if task_name == "failure":
            await active_call_started.wait()
            failure_triggered.set()
            raise ValueError(failure_message)

        if task_name == "active":
            active_call_started.set()
            await failure_triggered.wait()
            completed_task_names.append(task_name)

        return task_name

    task_names = ["failure", "active", "queued"]
    runner = AsyncBatchRunner(max_concurrency=2)

    with pytest.raises(ValueError, match=failure_message):
        await runner.map(
            execute,
            args_list=[{"task_name": task_name} for task_name in task_names],
            task_ids=task_names,
            progress_bar_desc=progress_bar_desc,
            raise_on_failure=True,
        )

    assert started_task_names == ["failure", "active"]
    assert completed_task_names == ["active"]


@pytest.mark.parametrize(
    ("min_interval", "progress_bar_desc", "raise_on_failure"),
    [(None, None, False), (60, None, False), (60, "test batch", True)],
)
def test_graceful_shutdown_finishes_and_journals_only_active_calls(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    min_interval: float | None,
    progress_bar_desc: str | None,
    raise_on_failure: bool,
) -> None:
    previous_handler = signal.getsignal(signal.SIGINT)
    runner = AsyncBatchRunner(
        max_concurrency=2,
        min_interval_between_task_starts=min_interval,
        results_file_path=tmp_path / "results.csv",
        finish_running_tasks_on_interrupt=True,
    )
    started_task_ids = []

    async def execute(name: str) -> str:
        started_task_ids.append(name)
        if name == "first":
            # Let the other calls reach the semaphore or the rate limiter.
            await asyncio.sleep(0)
            assert signal.getsignal(signal.SIGINT) is not previous_handler
            signal.raise_signal(signal.SIGINT)
        await asyncio.sleep(0)
        return name

    task_ids = ["first", "second", "third"]
    batch = runner.map(
        execute,
        args_list=[{"name": name} for name in task_ids],
        task_ids=task_ids,
        progress_bar_desc=progress_bar_desc,
        raise_on_failure=raise_on_failure,
    )
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(asyncio.wait_for(batch, timeout=2))

    expected_task_ids = ["first", "second"] if min_interval is None else ["first"]
    assert started_task_ids == expected_task_ids
    expected_count = "2 running tasks" if min_interval is None else "1 running task"
    assert len(caplog.messages) == 1
    assert caplog.messages[0].splitlines() == [
        f"SIGINT received. Waiting for {expected_count} to finish before stopping.",
        "Press Ctrl+C again to interrupt immediately. Unsaved results may be lost.",
    ]
    progress_output = capsys.readouterr().err
    if progress_bar_desc is None:
        assert "Finishing running tasks" not in progress_output
    else:
        assert "0/3" in progress_output
        assert "3/3" not in progress_output
        assert "Finishing running tasks" in progress_output
        assert "1/1" in progress_output
    assert {row["task_id"]: row["result"] for row in runner.read_results_csv()} == {
        name: name for name in expected_task_ids
    }
    assert runner.num_active_count == 0
    assert signal.getsignal(signal.SIGINT) is previous_handler


def test_shutdown_progress_counts_only_calls_running_at_sigint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = AsyncBatchRunner(
        max_concurrency=2, results_file_path=tmp_path / "tasks.csv"
    )
    sibling_started = asyncio.Event()
    interrupted = asyncio.Event()

    async def work(name: str) -> str:
        if name == "interrupt":
            await sibling_started.wait()
            signal.raise_signal(signal.SIGINT)
            # Finish before the event loop can display the shutdown bar.
            interrupted.set()
        elif name == "sibling":
            sibling_started.set()
            await interrupted.wait()
        return name

    task_ids = ["done", "interrupt", "sibling", "queued"]
    batch = runner.map(
        work, [{"name": name} for name in task_ids], task_ids, progress_bar_desc="Batch"
    )
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(asyncio.wait_for(batch, timeout=2))

    batch_output, shutdown_output = capsys.readouterr().err.split(
        "Finishing running tasks", 1
    )
    assert "1/4" in batch_output
    assert "4/4" not in batch_output
    assert "1/2" in shutdown_output
    assert "2/2" in shutdown_output
    assert [row["task_id"] for row in runner.read_results_csv()] == task_ids[:3]


@pytest.mark.parametrize("queue_batch", [False, True])
@pytest.mark.parametrize("interrupt_before_yield", [False, True])
def test_overlapping_runs_wait_for_active_calls(
    queue_batch: bool, interrupt_before_yield: bool
) -> None:
    previous_handler = signal.getsignal(signal.SIGINT)
    runner = AsyncBatchRunner(
        min_interval_between_task_starts=60, finish_running_tasks_on_interrupt=True
    )
    completed_task_names = []

    async def execute(name: str) -> None:
        if name == "active":
            if interrupt_before_yield:
                signal.raise_signal(signal.SIGINT)
            else:
                asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
                await asyncio.sleep(0.01)
        completed_task_names.append(name)

    async def main() -> None:
        queued = (
            runner.gather(
                [{"func": execute, "name": "queued"}], ["b"], raise_on_failure=True
            )
            if queue_batch
            else runner.run_one(execute, task_id="b", name="queued")
        )
        await asyncio.gather(
            runner.run_one(execute, task_id="a", name="active"),
            queued,
        )

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(asyncio.wait_for(main(), timeout=2))
    assert completed_task_names == ["active"]
    assert signal.getsignal(signal.SIGINT) is previous_handler


def test_nested_calls_forward_sigint_once_after_the_outer_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner = AsyncBatchRunner(max_concurrency=2)
    inner_runner = AsyncBatchRunner(max_concurrency=1)
    events = []

    def handle_interrupt(_signum: int, _frame: object) -> None:
        events.append("interrupt")

    async def inner() -> None:
        signal.raise_signal(signal.SIGINT)
        events.append("inner")

    async def outer() -> None:
        await inner_runner.run_one(inner, task_id="inner")
        events.append("outer")

    previous_handler = signal.signal(signal.SIGINT, handle_interrupt)
    try:
        asyncio.run(asyncio.wait_for(runner.run_one(outer, task_id="outer"), timeout=2))
        assert signal.getsignal(signal.SIGINT) is handle_interrupt
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    assert events == ["inner", "outer", "interrupt"]
    assert len(caplog.messages) == 1
    assert "2 running tasks" in caplog.messages[0]


def test_second_interrupt_does_not_wait_for_active_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner = AsyncBatchRunner(max_concurrency=1, finish_running_tasks_on_interrupt=True)
    previous_handler = signal.getsignal(signal.SIGINT)
    first_interrupt_deferred = False

    async def interrupt_twice() -> None:
        nonlocal first_interrupt_deferred
        signal.raise_signal(signal.SIGINT)
        await asyncio.sleep(0)
        first_interrupt_deferred = True
        signal.raise_signal(signal.SIGINT)
        pytest.fail("The second interrupt should stop the call immediately")

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(runner.run_one(interrupt_twice, task_id="interrupted"))
    assert first_interrupt_deferred
    assert len(caplog.messages) == 1
    assert signal.getsignal(signal.SIGINT) is previous_handler
    asyncio.run(runner.run_one(asyncio.sleep, task_id="next", delay=0))
    assert signal.getsignal(signal.SIGINT) is previous_handler


def test_interrupt_between_tasks_reports_no_running_tasks(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = AsyncBatchRunner(min_interval_between_task_starts=60)

    async def main() -> None:
        await runner.run_one(asyncio.sleep, task_id="done", delay=0)
        asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
        await runner.gather(
            [{"func": asyncio.sleep, "delay": 0}], ["queued"], progress_bar_desc="Batch"
        )

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(asyncio.wait_for(main(), timeout=2))
    assert caplog.messages == ["SIGINT received. No tasks are running. Stopping now."]
    assert "Finishing running tasks" not in capsys.readouterr().err


@pytest.mark.parametrize("finish_running_tasks_on_interrupt", [False, True])
async def test_sigint_handling_is_scoped_to_the_run(
    finish_running_tasks_on_interrupt: bool,
) -> None:
    previous_handler = signal.getsignal(signal.SIGINT)
    runner = AsyncBatchRunner(
        max_concurrency=1,
        finish_running_tasks_on_interrupt=finish_running_tasks_on_interrupt,
    )
    failure_message = "failed on purpose"

    async def fail() -> None:
        handler_changed = signal.getsignal(signal.SIGINT) is not previous_handler
        assert handler_changed == finish_running_tasks_on_interrupt
        raise RuntimeError(failure_message)

    with pytest.raises(RuntimeError, match=failure_message):
        await runner.gather([{"func": fail}], ["failure"], raise_on_failure=True)
    assert signal.getsignal(signal.SIGINT) is previous_handler


async def test_dictionary_results_infer_columns_after_persisted_failures(
    tmp_path: Path,
) -> None:
    failure_message = "failed before schema inference"
    results_file_path = tmp_path / "results.csv"

    async def fail() -> None:
        raise RuntimeError(failure_message)

    runner = AsyncBatchRunner(
        max_concurrency=1,
        results_file_path=results_file_path,
    )
    await runner.gather([{"func": fail}], task_ids=["failure"])

    # Reopening a file containing only failures must leave its schema unresolved.
    runner = AsyncBatchRunner(
        max_concurrency=1,
        results_file_path=results_file_path,
    )

    async def build_result(value: int) -> dict[str, int | str]:
        result = {"result": value * 2, "category": f"value-{value}"}
        if value == 1:
            result["optional_score"] = 10
        return result

    await runner.map(
        build_result,
        args_list=[{"value": 1}, {"value": 2}],
        task_ids=["first", "second"],
    )
    recorded_results_by_task_id = {
        result["task_id"]: result for result in runner.read_results_csv()
    }

    assert list(recorded_results_by_task_id["first"]) == [
        "task_id",
        "start_time",
        "end_time",
        "duration_seconds",
        "success",
        "error",
        "result",
        "category",
        "optional_score",
    ]
    assert recorded_results_by_task_id["failure"]["category"] == ""
    assert recorded_results_by_task_id["failure"]["optional_score"] == ""
    assert recorded_results_by_task_id["first"]["result"] == "2"
    assert recorded_results_by_task_id["first"]["category"] == "value-1"
    assert recorded_results_by_task_id["first"]["optional_score"] == "10"
    assert recorded_results_by_task_id["second"]["result"] == "4"
    assert recorded_results_by_task_id["second"]["optional_score"] == ""


async def test_results_file_enforces_inferred_return_format(tmp_path: Path) -> None:
    async def scalar_result() -> str:
        return "scalar"

    async def dictionary_result() -> dict[str, str]:
        return {"result": "primary"}

    scalar_runner = AsyncBatchRunner(
        max_concurrency=1, results_file_path=tmp_path / "scalar.csv"
    )
    await scalar_runner.run_one(scalar_result, task_id="scalar")
    with pytest.raises(TypeError, match="Expected a scalar result"):
        await scalar_runner.run_one(dictionary_result, task_id="dictionary")

    dictionary_results_file_path = tmp_path / "dictionary.csv"
    dictionary_runner = AsyncBatchRunner(
        max_concurrency=1, results_file_path=dictionary_results_file_path
    )
    await dictionary_runner.run_one(dictionary_result, task_id="dictionary")

    # The custom schema must also be enforced after reopening the results file.
    dictionary_runner = AsyncBatchRunner(
        max_concurrency=1, results_file_path=dictionary_results_file_path
    )
    with pytest.raises(TypeError, match="Expected a dictionary result"):
        await dictionary_runner.run_one(scalar_result, task_id="scalar")

    async def dictionary_result_with_extra_column() -> dict[str, str]:
        return {"result": "primary", "extra": "unexpected"}

    with pytest.raises(ValueError, match="unexpected columns: extra"):
        await dictionary_runner.run_one(
            dictionary_result_with_extra_column,
            task_id="extra-column",
        )


async def test_failed_attempt_cleanup_keeps_successes_and_unresolved_failures(
    tmp_path: Path,
) -> None:
    failure_message = "temporary failure"

    async def fail() -> None:
        raise RuntimeError(failure_message)

    async def succeed() -> str:
        return "done"

    runner = AsyncBatchRunner(
        max_concurrency=3, results_file_path=tmp_path / "results.csv"
    )
    await runner.gather(
        [{"func": fail}, {"func": succeed}, {"func": fail}],
        task_ids=["retried", "retried", "unresolved"],
    )

    runner.remove_tasks_failed_from_res_file()
    remaining_results_by_task_id = {
        result["task_id"]: result for result in runner.read_results_csv()
    }

    assert set(remaining_results_by_task_id) == {"retried", "unresolved"}
    assert remaining_results_by_task_id["retried"]["success"] == "True"
    assert remaining_results_by_task_id["unresolved"]["success"] == "False"
    assert remaining_results_by_task_id["unresolved"]["error"] == failure_message


def test_requires_at_least_one_limit() -> None:
    with pytest.raises(ValueError, match="At least one"):
        AsyncBatchRunner()

    with pytest.raises(ValueError, match="At least one"):
        AsyncBatchRunner(
            max_concurrency=None,
            max_num_task_starts_per_duration=None,
            min_interval_between_task_starts=None,
            task_timeout=30,
        )


@pytest.mark.parametrize(
    ("parameter_name", "invalid_value"),
    [
        ("max_concurrency", 0),
        ("max_concurrency", 1.5),
        ("max_num_task_starts_per_duration", 10),
        ("max_num_task_starts_per_duration", (1,)),
        ("max_num_task_starts_per_duration", (0, 60)),
        ("max_num_task_starts_per_duration", (1, 0)),
        ("max_num_task_starts_per_duration", (1, float("inf"))),
        ("min_interval_between_task_starts", 0),
        ("min_interval_between_task_starts", -0.01),
        ("min_interval_between_task_starts", float("nan")),
        ("task_timeout", 0),
        ("task_timeout", -0.01),
        ("task_timeout", float("nan")),
        ("task_timeout", float("inf")),
        ("task_timeout", True),
        ("task_timeout", "1"),
    ],
)
def test_rejects_invalid_limit(parameter_name: str, invalid_value: object) -> None:
    arguments: dict[str, Any] = {"max_concurrency": 1, parameter_name: invalid_value}
    with pytest.raises(ValueError, match=parameter_name):
        AsyncBatchRunner(**arguments)


async def test_rejects_invalid_batch_configuration() -> None:
    runner = AsyncBatchRunner(max_concurrency=1)
    assert list(runner.read_results_csv()) == []

    with pytest.raises(ValueError, match="Length of task_ids"):
        await runner.gather([{"func": asyncio.sleep}], task_ids=[])
