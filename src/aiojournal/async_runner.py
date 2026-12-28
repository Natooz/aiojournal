"""Pool of function calls."""

from __future__ import annotations

import asyncio
import csv
import logging
import signal
import time
from collections import deque
from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timezone
from math import inf
from threading import current_thread, main_thread
from typing import TYPE_CHECKING, Any, TypeVar, cast
from weakref import WeakSet

from tqdm.asyncio import tqdm_asyncio

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
    from pathlib import Path
    from types import FrameType

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Type definitions
T = TypeVar("T")  # Return type for the callable

# Scalar and dictionary files deliberately place ``error`` differently. The header
# order determines the return format
RESULTS_FILE_COMMON_COLUMNS = (
    "task_id",
    "start_time",
    "end_time",
    "duration_seconds",
    "success",
)
RESULTS_FILE_SCALAR_COLUMNS = (
    *RESULTS_FILE_COMMON_COLUMNS,
    "result",
    "error",
)
RESULTS_FILE_DICTIONARY_METADATA_COLUMNS = (*RESULTS_FILE_COMMON_COLUMNS, "error")
RESULTS_FILE_RESERVED_DICTIONARY_KEYS = frozenset(
    RESULTS_FILE_DICTIONARY_METADATA_COLUMNS
)


class _InterruptHandler:
    """Share one SIGINT handler across overlapping calls on the main event loop."""

    def __init__(self) -> None:
        self.num_active_runs = 0
        self.num_interrupts = 0
        self.runners: WeakSet[AsyncBatchRunner] = WeakSet()
        self.batch_bars: set[tqdm_asyncio] = set()
        self.shutdown_bar: tqdm_asyncio | None = None
        self.interrupt_future: asyncio.Future[None] = (
            asyncio.get_running_loop().create_future()
        )
        self.shutdown_complete = asyncio.Event()
        self.previous_handler = signal.signal(signal.SIGINT, self)

    @property
    def num_running_tasks(self) -> int:
        """Count active calls across all runners sharing this handler."""
        return sum(runner.num_active_count for runner in self.runners)

    def __call__(self, _signum: int, _frame: FrameType | None) -> None:
        """Stop new calls immediately and wake the loop even during a long rate wait."""
        self.num_interrupts += 1
        if self.num_interrupts > 1:
            raise KeyboardInterrupt

        # Capture the count now and leave logging to the event loop.
        loop = self.interrupt_future.get_loop()
        loop.call_soon_threadsafe(self._notify_interrupt, self.num_running_tasks)

    def _notify_interrupt(self, num_running_tasks: int) -> None:
        """Freeze batch progress and show only the work running at the first SIGINT."""
        self.interrupt_future.set_result(None)
        for bar in self.batch_bars:
            bar.close()

        with tqdm_asyncio.external_write_mode():
            if not num_running_tasks:
                logger.warning("SIGINT received. No tasks are running. Stopping now.")
                return
            logger.warning(
                "SIGINT received. Waiting for %d running %s to finish before stopping."
                "\nPress Ctrl+C again to interrupt immediately. "
                "Unsaved results may be lost.",
                num_running_tasks,
                "task" if num_running_tasks == 1 else "tasks",
            )

        if self.batch_bars and self.num_interrupts == 1:
            # Some calls may have finished between SIGINT and this callback.
            self.shutdown_bar = tqdm_asyncio(
                desc="Finishing running tasks",
                total=num_running_tasks,
                initial=num_running_tasks - self.num_running_tasks,
            )

    def restore(self) -> None:
        """Restore the previous handler once, after all overlapping runs finish."""
        if self.num_active_runs or self.shutdown_complete.is_set():
            return
        if self.shutdown_bar is not None:
            self.shutdown_bar.close()
        signal.signal(signal.SIGINT, self.previous_handler)
        try:
            if self.num_interrupts == 1:
                signal.raise_signal(signal.SIGINT)
        finally:
            self.shutdown_complete.set()


_active_handler: ContextVar[_InterruptHandler | None] = ContextVar(
    "aiojournal_interrupt_handler", default=None
)


class AsyncBatchRunner:
    """An async runner with concurrency and optional call rate limits."""

    # TODO retries
    def __init__(
        self,
        max_concurrency: int | None = None,
        max_num_task_starts_per_duration: tuple[int, float] | None = None,
        min_interval_between_task_starts: float | None = None,
        results_file_path: Path | None = None,
        finish_running_tasks_on_interrupt: bool = True,
        task_timeout: float | None = None,
    ) -> None:
        """
        Initialize the runner and its limits.

        Set at least one concurrency or rate limit.

        :param max_concurrency: Maximum number of concurrent calls.
        :param max_num_task_starts_per_duration: Pair of ``(max_starts, seconds)``
            limiting task starts in any rolling window of that duration. Essentially a
            rate limit.
        :param min_interval_between_task_starts: Minimum number of seconds between
            consecutive task starts.
        :param results_file_path: File where task results are appended, or ``None`` to
            disable journaling. (default: ``None``)
        :param finish_running_tasks_on_interrupt: On the main thread, defer the first
            SIGINT until running tasks finish and save their results. Skip queued calls
            and the remaining running task count.
            A second SIGINT interrupts immediately. (default: ``True``)
        :param task_timeout: Positive, finite timeout in seconds for each call.
            The timer starts after queueing and rate limits. Defaults to ``None``
            (no timeout).
        :raises ValueError: If no limit is set, a limit is invalid, or an existing
            results file has an incompatible header.
        """
        if all(
            limit is None
            for limit in (
                max_concurrency,
                max_num_task_starts_per_duration,
                min_interval_between_task_starts,
            )
        ):
            message = (
                "At least one of max_concurrency, max_num_task_starts_per_duration, "
                "or min_interval_between_task_starts must be set"
            )
            raise ValueError(message)

        if max_concurrency is not None and (
            type(max_concurrency) is not int or max_concurrency < 1
        ):
            raise ValueError(_ := "max_concurrency must be a positive integer")

        # A rolling window needs only the last N starts. Spacing alone needs one.
        if max_num_task_starts_per_duration is None:
            max_num_task_starts, duration_seconds = 1, 0.0
        else:
            if (
                not isinstance(max_num_task_starts_per_duration, tuple)
                or len(max_num_task_starts_per_duration) != 2
            ):
                message = (
                    "max_num_task_starts_per_duration must be (max_starts, seconds)"
                )
                raise ValueError(message)
            max_num_task_starts, duration_seconds = max_num_task_starts_per_duration
            if type(max_num_task_starts) is not int or max_num_task_starts < 1:
                message = (
                    "max_num_task_starts_per_duration requires a positive integer count"
                )
                raise ValueError(message)
            if (
                type(duration_seconds) not in (int, float)
                or not 0 < duration_seconds < inf
            ):
                message = (
                    "max_num_task_starts_per_duration requires positive finite seconds"
                )
                raise ValueError(message)

        for parameter_name, seconds in (
            ("min_interval_between_task_starts", min_interval_between_task_starts),
            ("task_timeout", task_timeout),
        ):
            if seconds is not None and (
                type(seconds) not in (int, float) or not 0 < seconds < inf
            ):
                message = f"{parameter_name} must be positive and finite"
                raise ValueError(message)

        self.task_timeout = task_timeout
        self.finish_running_tasks_on_interrupt = finish_running_tasks_on_interrupt
        self.max_concurrency = max_concurrency
        self.semaphore = (
            asyncio.Semaphore(max_concurrency)
            if max_concurrency is not None
            else nullcontext()
        )
        self._num_active_calls = 0

        self._start_lock = asyncio.Lock()
        self._min_start_interval = min_interval_between_task_starts or 0.0
        self._window_seconds = duration_seconds
        self._task_start_times: deque[float] = deque(maxlen=max_num_task_starts)

        self.results_file_path = results_file_path
        self.csv_lock = asyncio.Lock()  # Lock to prevent concurrent writes to CSV
        self._returns_dictionary_results: bool | None = None
        self._dictionary_result_columns: tuple[str, ...] = ()

        # Restore the return format fixed by an existing results file. A file containing
        # only failed rows has not established its return format yet.
        if (
            results_file_path is not None
            and results_file_path.is_file()
            and results_file_path.stat().st_size > 0
        ):
            with results_file_path.open(newline="") as results_file:
                reader = csv.DictReader(results_file)
                if reader.fieldnames is not None:
                    # Scalar and dictionary files use different column ordering so a
                    # dictionary containing only "result" remains distinguishable.
                    if reader.fieldnames == list(RESULTS_FILE_SCALAR_COLUMNS):
                        # Adding success condition here as previous run might only have
                        # save failed tasks, which use the scalar format. In that case
                        # the returned format is still not determined.
                        if any(row["success"] == "True" for row in reader):
                            self._returns_dictionary_results = False
                    elif reader.fieldnames[
                        : len(RESULTS_FILE_DICTIONARY_METADATA_COLUMNS)
                    ] == list(RESULTS_FILE_DICTIONARY_METADATA_COLUMNS):
                        self._returns_dictionary_results = True
                        self._dictionary_result_columns = tuple(
                            reader.fieldnames[
                                len(RESULTS_FILE_DICTIONARY_METADATA_COLUMNS) :
                            ]
                        )
                    else:
                        message = "Existing results file has an incompatible CSV header"
                        raise ValueError(message)

    def _create_csv_headers(self) -> None:
        """Create the CSV file with headers."""
        if self.results_file_path is None:
            return
        if not self.results_file_path.parent.is_dir():
            self.results_file_path.parent.mkdir(parents=True)
        with self.results_file_path.open("w") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                [
                    *RESULTS_FILE_DICTIONARY_METADATA_COLUMNS,
                    *self._dictionary_result_columns,
                ]
                if self._returns_dictionary_results
                else RESULTS_FILE_SCALAR_COLUMNS
            )

    def _expand_results_file_headers(self) -> None:
        """Add inferred dictionary columns while preserving previous failed rows."""
        if self.results_file_path is None:
            return
        temporary_results_file_path = self.results_file_path.with_suffix(
            f"{self.results_file_path.suffix}.tmp"
        )

        with self.results_file_path.open(newline="") as results_file:
            reader = csv.DictReader(results_file)
            with temporary_results_file_path.open("w", newline="") as temporary_file:
                writer = csv.DictWriter(
                    temporary_file,
                    fieldnames=[
                        *RESULTS_FILE_DICTIONARY_METADATA_COLUMNS,
                        *self._dictionary_result_columns,
                    ],
                )
                writer.writeheader()

                # Existing rows are failures written before the return format was known.
                # Copy their shared metadata and leave inferred result columns empty.
                for row in reader:
                    writer.writerow(
                        {
                            column_name: row.get(column_name, "")
                            for column_name in writer.fieldnames
                        }
                    )

        temporary_results_file_path.replace(self.results_file_path)

    async def _save_to_csv(
        self,
        task_id: str,
        start_time: float,
        end_time: float,
        success: bool,
        result: Any,  # noqa:ANN401
        error: str | None = None,
    ) -> None:
        """
        Append a function-call result to the CSV journal.

        :param task_id: Identifier of the task.
        :param start_time: Unix timestamp recorded when the task started.
        :param end_time: Unix timestamp recorded when the task ended.
        :param success: Whether the task completed successfully.
        :param result: Scalar task result or dictionary of result-column values.
        :param error: Error message when the task failed.
        :raises TypeError: If a successful result does not match the established return
            format or contains a non-string dictionary key.
        :raises ValueError: If a dictionary cannot establish or does not match the
            inferred column schema.
        """
        if self.results_file_path is None:
            return

        # Format timestamps
        start_time_str = datetime.fromtimestamp(start_time, tz=timezone.utc).isoformat()
        end_time_str = datetime.fromtimestamp(end_time, tz=timezone.utc).isoformat()
        duration = end_time - start_time

        # Ensure only one task writes to the CSV at a time
        async with self.csv_lock:
            result_is_dictionary = isinstance(result, dict)

            # Check every successful result. The first fixes the scalar or dictionary
            # format; later results must keep that type and cannot add columns.
            if success and result_is_dictionary:
                # Validate column names
                if not all(isinstance(column_name, str) for column_name in result):
                    message = "Dictionary results must only use string keys"
                    raise TypeError(message)
                dictionary_result = cast("dict[str, Any]", result)
                reserved_column_names_in_result = (
                    set(dictionary_result) & RESULTS_FILE_RESERVED_DICTIONARY_KEYS
                )
                if reserved_column_names_in_result:
                    names = ", ".join(sorted(reserved_column_names_in_result))
                    message = f"Dictionary result uses reserved columns: {names}"
                    raise ValueError(message)

                # Infer every result column from the first successful dictionary.
                returned_dictionary_result_columns = tuple(dictionary_result)
                if self._returns_dictionary_results is None:
                    # This is the first successful return, so its key order permanently
                    # defines the dictionary columns for this results file.
                    self._returns_dictionary_results = True
                    self._dictionary_result_columns = returned_dictionary_result_columns
                    # If result file already existed, because of previous failed tasks,
                    # rewrite it with the now determined columns names
                    if (
                        self.results_file_path.is_file()
                        and self.results_file_path.stat().st_size > 0
                    ):
                        self._expand_results_file_headers()
                elif not self._returns_dictionary_results:
                    message = "Expected a scalar result, received a dictionary"
                    raise TypeError(message)

                # Once inferred, later dictionaries may omit columns but cannot add any.
                unexpected_result_columns = set(
                    returned_dictionary_result_columns
                ) - set(self._dictionary_result_columns)
                if unexpected_result_columns:
                    names = ", ".join(sorted(unexpected_result_columns))
                    message = f"Dictionary result contains unexpected columns: {names}"
                    raise ValueError(message)

            # Scalar result format
            elif success:
                if self._returns_dictionary_results:
                    message = "Expected a dictionary result, received a scalar"
                    raise TypeError(message)
                self._returns_dictionary_results = False

            # Create the file after a successful result has had a chance to infer its
            # columns. Failed tasks create the unresolved scalar-style header.
            if (
                not self.results_file_path.is_file()
                or self.results_file_path.stat().st_size == 0
            ):
                self._create_csv_headers()

            # Project dictionary values onto the inferred columns. Missing keys and
            # failed-task dictionary values become empty CSV cells.
            dictionary_result_values = (
                [
                    result.get(column_name, "")
                    for column_name in self._dictionary_result_columns
                ]
                if result_is_dictionary
                else [""] * len(self._dictionary_result_columns)
            )

            # Append one complete task record using the established column order.
            with self.results_file_path.open("a", newline="") as csvfile:
                writer = csv.writer(csvfile)
                task_metadata = [
                    task_id,
                    start_time_str,
                    end_time_str,
                    f"{duration:.4f}",
                    success,
                ]
                if self._returns_dictionary_results:
                    # Dictionary files store error metadata first, followed by values in
                    # the exact order established by the first dictionary result.
                    writer.writerow(
                        [*task_metadata, error or "", *dictionary_result_values]
                    )
                else:
                    # Scalar and unresolved failure rows keep the standard result column
                    # immediately before the error column.
                    writer.writerow(
                        [
                            *task_metadata,
                            str(result) if result is not None else "",
                            error or "",
                        ]
                    )

    @asynccontextmanager
    async def _handle_sigint(self) -> AsyncGenerator[_InterruptHandler | None, None]:
        """Defer SIGINT until all opted-in runs on the main loop have finished."""
        if (
            not self.finish_running_tasks_on_interrupt
            or current_thread() is not main_thread()
        ):
            yield None
            return

        handler = signal.getsignal(signal.SIGINT)
        if not isinstance(handler, _InterruptHandler):
            handler = _InterruptHandler()
        handler.runners.add(self)
        if _active_handler.get() is handler:
            # A nested call must not wait for its own parent to finish.
            yield handler
            return

        token = _active_handler.set(handler)
        handler.num_active_runs += 1
        try:
            yield handler
        finally:
            _active_handler.reset(token)
            handler.num_active_runs -= 1
            if handler.num_interrupts == 1:
                # Keep queued calls stopped until SIGINT reaches the original
                # handler outside any child task.
                if not handler.num_active_runs:
                    asyncio.get_running_loop().call_soon(handler.restore)
                await handler.shutdown_complete.wait()
            else:
                handler.restore()

    async def _wait_for_start(
        self,
        first_task_exception_future: asyncio.Future[Exception] | None,
        interrupt: _InterruptHandler | None,
    ) -> None:
        """
        Wait for both time limits and record the actual start before yielding.

        :raises asyncio.CancelledError: If the batch fails or is interrupted while
            this call is queued.
        """
        # Only the next caller needs a timer. Release the lock before running it.
        async with self._start_lock:
            start_times = self._task_start_times
            earliest_start = None
            if start_times:
                earliest_start = start_times[-1] + self._min_start_interval
                if len(start_times) == start_times.maxlen:
                    earliest_start = max(
                        earliest_start, start_times[0] + self._window_seconds
                    )

            while True:
                if (
                    first_task_exception_future is not None
                    and first_task_exception_future.done()
                ) or (interrupt is not None and interrupt.num_interrupts):
                    raise asyncio.CancelledError
                now = time.monotonic()
                if earliest_start is None or now >= earliest_start:
                    start_times.append(now)
                    return

                wait_seconds = earliest_start - now
                if first_task_exception_future is None and interrupt is None:
                    await asyncio.sleep(wait_seconds)
                else:
                    # Wake promptly on either a task failure or Ctrl+C.
                    stop_signals = []
                    if first_task_exception_future is not None:
                        stop_signals.append(first_task_exception_future)
                    if interrupt is not None:
                        stop_signals.append(interrupt.interrupt_future)
                    await asyncio.wait(
                        stop_signals,
                        timeout=wait_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )

    async def run_one(
        self,
        func: Callable[..., Awaitable[T]],
        task_id: str,
        **kwargs,
    ) -> T:
        """
        Execute an async callable within the configured concurrency and rate limits.

        When a results file is configured, the attempt is appended to its CSV journal.

        :param func: Async callable to execute.
        :param task_id: Identifier written to the CSV journal.
        :param kwargs: Keyword arguments passed to ``func``.
        :return: The callable's result.
        :raises asyncio.TimeoutError: If the call exceeds ``task_timeout``.
        :raises Exception: Any exception raised by ``func``.
        """
        async with self._handle_sigint() as interrupt:
            return await self._run_one(func, task_id, kwargs, None, interrupt)

    async def _run_one(
        self,
        func: Callable[..., Awaitable[T]],
        task_id: str,
        kwargs: dict[str, Any],
        first_task_exception_future: asyncio.Future[Exception] | None,
        interrupt: _InterruptHandler | None,
        progress_bar: tqdm_asyncio | None = None,
    ) -> T:
        """Run and journal one call unless it was stopped while queued."""
        async with self.semaphore:
            if self._window_seconds or self._min_start_interval:
                await self._wait_for_start(first_task_exception_future, interrupt)
            elif (
                first_task_exception_future is not None
                and first_task_exception_future.done()
            ) or (interrupt is not None and interrupt.num_interrupts):
                raise asyncio.CancelledError

            # Exclude queue time from the journal and active count.
            error_msg = None
            result = None
            success = False
            start_time = time.time()
            self._num_active_calls += 1

            try:
                if self.task_timeout is None:
                    result = await func(**kwargs)
                else:
                    result = await asyncio.wait_for(func(**kwargs), self.task_timeout)
                success = True
                return result

            except Exception as exception:
                if (
                    first_task_exception_future is not None
                    and not first_task_exception_future.done()
                ):
                    first_task_exception_future.set_result(exception)
                # asyncio.wait_for raises TimeoutError without a message.
                error_msg = str(exception) or type(exception).__name__
                with tqdm_asyncio.external_write_mode():
                    logger.info(
                        "%s - Task failed: %s",
                        task_id,
                        error_msg,
                        extra={"task_id": task_id, "error": error_msg},
                        exc_info=True,
                    )
                raise

            finally:
                # Signal journal failures before releasing the semaphore.
                try:
                    if self.results_file_path is not None:
                        await self._save_to_csv(
                            task_id=task_id,
                            start_time=start_time,
                            end_time=time.time(),
                            success=success,
                            result=result,
                            error=error_msg,
                        )
                except Exception as exception:
                    if (
                        first_task_exception_future is not None
                        and not first_task_exception_future.done()
                    ):
                        first_task_exception_future.set_result(exception)
                    raise
                finally:
                    # Only started calls reach this point, after their journal write.
                    self._num_active_calls -= 1
                    if interrupt is not None and interrupt.num_interrupts:
                        progress_bar = (
                            interrupt.shutdown_bar
                            if interrupt.num_interrupts == 1
                            else None
                        )
                    if progress_bar is not None:
                        progress_bar.update()

    async def gather(
        self,
        funcs_with_args: list[dict[str, Any]],
        task_ids: list[str],
        progress_bar_desc: str | None = None,
        *,
        raise_on_failure: bool = False,
    ) -> list[Any]:
        """
        Execute multiple functions concurrently.

        :param funcs_with_args: Call specifications containing a ``func`` entry and
            keyword arguments for that callable.
        :param task_ids: Task identifiers corresponding to ``funcs_with_args``.
        :param progress_bar_desc: Batch progress description. During graceful shutdown
            a separate bar tracks active calls. Use ``None`` to disable progress bars.
        :param raise_on_failure: Stop queued calls after the first task exception, wait
            for active calls to finish, and then raise that exception.
        :return: Results or exceptions in the same order as ``funcs_with_args``.
        :raises ValueError: If the number of task IDs does not match the number of call
            specifications.
        """
        if not funcs_with_args:
            return []

        if len(task_ids) != len(funcs_with_args):
            raise ValueError(
                _ := "Length of task_ids must match length of funcs_with_args"
            )

        first_task_exception_future: asyncio.Future[Exception] | None = (
            asyncio.get_running_loop().create_future() if raise_on_failure else None
        )

        async with self._handle_sigint() as interrupt:
            progress_bar = None
            if progress_bar_desc is not None:
                progress_bar = tqdm_asyncio(
                    total=len(funcs_with_args), desc=progress_bar_desc
                )
                if interrupt is not None:
                    interrupt.batch_bars.add(progress_bar)

            try:
                tasks = []
                for item, task_id in zip(funcs_with_args, task_ids, strict=True):
                    kwargs = item.copy()
                    func = kwargs.pop("func")
                    call = self._run_one(
                        func,
                        task_id,
                        kwargs,
                        first_task_exception_future,
                        interrupt,
                        progress_bar,
                    )
                    tasks.append(asyncio.create_task(call))
                results = await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                if progress_bar is not None:
                    progress_bar.close()
                    if interrupt is not None:
                        interrupt.batch_bars.discard(progress_bar)

        if first_task_exception_future is not None:
            if first_task_exception_future.done():
                raise first_task_exception_future.result()
            for task in tasks:
                if task_exception := task.exception():
                    raise task_exception

        return results

    @staticmethod
    async def tqdm_gather(
        *fs: Awaitable[T],
        return_exceptions: bool = False,
        **kwargs,
    ) -> list[T | BaseException]:
        """
        Gather awaitables with progress and optional exception results.

        :param fs: Awaitables to execute.
        :param return_exceptions: Return exceptions alongside successful results when
            ``True``.
        :param kwargs: Keyword arguments passed to ``tqdm_asyncio.gather``.
        :return: Results in the same order as ``fs``.
        """
        if not return_exceptions:
            return await tqdm_asyncio.gather(*fs, **kwargs)

        async def wrap(f: Awaitable[T]) -> T | BaseException:
            try:
                return await f
            except (Exception, asyncio.CancelledError) as exception:  # noqa: BLE001
                return exception

        return await tqdm_asyncio.gather(*map(wrap, fs), **kwargs)

    async def map(
        self,
        func: Callable[..., Awaitable[T]],
        args_list: list[dict[str, Any]],
        task_ids: list[str],
        progress_bar_desc: str | None = None,
        *,
        raise_on_failure: bool = False,
    ) -> list[T | BaseException]:
        """
        Apply one async callable to multiple argument sets concurrently.

        :param func: Async callable to execute.
        :param args_list: Keyword-argument dictionaries passed to ``func``.
        :param task_ids: Task identifiers corresponding to ``args_list``.
        :param progress_bar_desc: Batch progress description. During graceful shutdown
            a separate bar tracks active calls. Use ``None`` to disable progress bars.
        :param raise_on_failure: Stop queued calls after the first task exception, wait
            for active calls to finish, and then raise that exception.
        :return: Results or exceptions in the same order as ``args_list``.
        :raises ValueError: If the number of task IDs does not match the number of
            argument sets.
        """
        funcs_with_args = [{"func": func, **args} for args in args_list]
        return await self.gather(
            funcs_with_args,
            task_ids,
            progress_bar_desc,
            raise_on_failure=raise_on_failure,
        )

    @property
    def num_active_count(self) -> int:
        """Return the number of calls that have started and are still running."""
        return self._num_active_calls

    def read_results_csv(
        self, csv_path: Path | None = None
    ) -> Generator[dict[str, str]]:
        """
        Read the results CSV file, yielding one row at a time.

        :param csv_path: CSV file to read, or ``None`` to use the configured journal.
        :return: Rows from the CSV journal.
        """
        if csv_path is None:
            csv_path = self.results_file_path

        if csv_path is None or not csv_path.is_file():
            return

        with csv_path.open() as csvfile:
            reader = csv.DictReader(csvfile)
            yield from reader

    def remove_tasks_failed_from_res_file(
        self, remove_only_those_succeeded: bool = True
    ) -> None:
        """
        Remove rows marked as failed from the pool's results file.

        This streams the CSV to a temporary file and replaces the original to avoid
        loading the entire file in memory.

        :param remove_only_those_succeeded: If ``True``, only remove rows that failed
            for which another row with the same task_id is succeeded. This allows to
            clean multi-attempt failures while keeping failures with no success.
        """
        if self.results_file_path is None or not self.results_file_path.is_file():
            return

        csv_path = self.results_file_path
        temp_path = csv_path.with_suffix(f"{csv_path.suffix}.tmp")

        # First get ids of tasks succeeded
        seen_success_ids: set[str] = set()
        if remove_only_those_succeeded:
            with csv_path.open() as csvfile:
                reader = csv.DictReader(csvfile)
                if reader.fieldnames is None:
                    return
                for row in reader:
                    if row["success"] == "True":
                        seen_success_ids.add(row["task_id"])

        # Write rows with success or failed without success
        with csv_path.open() as csvfile:
            reader = csv.DictReader(csvfile)
            if (fieldnames := reader.fieldnames) is None:
                return
            with temp_path.open("w") as tmp_file:
                writer = csv.DictWriter(tmp_file, fieldnames=fieldnames)
                writer.writeheader()
                for row in reader:
                    # Write success rows and failed one with no success (same task_id)
                    # if requested
                    if row["success"] == "True" or (
                        remove_only_those_succeeded
                        and row["task_id"] not in seen_success_ids
                    ):
                        writer.writerow(row)

        temp_path.replace(csv_path)
