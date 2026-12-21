# aiojournal

[![PyPI version fury.io](https://badge.fury.io/py/aiojournal.svg)](https://pypi.python.org/pypi/aiojournal/)
[![Python 3.10+](https://img.shields.io/badge/python-≥3.10-blue.svg)](https://www.python.org/downloads/)
[![GitHub CI](https://github.com/Natooz/aiojournal/actions/workflows/tests.yml/badge.svg)](https://github.com/Natooz/aiojournal/actions/workflows/tests.yml)
[![GitHub license](https://img.shields.io/github/license/Natooz/aiojournal.svg)](https://github.com/Natooz/aiojournal/blob/main/LICENSE)
[![Downloads](https://static.pepy.tech/badge/aiojournal)](https://pepy.tech/project/aiojournal)

An asynchronous coroutine execution runner with concurrency control and results persistence and resumability.

Especially useful when making concurrent API calls while directly saving each request's result, for example when benchmarking LLMs through API or inference engines.
It is minimal and lightweight, only dependency is [tqdm](https://github.com/tqdm/tqdm).

```bash
pip install aiojournal
```

## Task limits

Enable at least one limit (time unit is second). All can be combined.

| Parameter | Default | Example                                                              |
| --- | --- |----------------------------------------------------------------------|
| `max_concurrency` | `None` | `40` allows up to 40 calls to run at simultaneously.                 |
| `max_num_task_starts_per_duration` | `None` | `(100, 60)` at most 100 task starts in any rolling 60-second window. |
| `min_interval_between_task_starts` | `None` | `0.02` spaces consecutive starts at least 20 ms apart.               |

## Graceful shutdown

Set `graceful_shutdown=True` to let active calls finish when you press Ctrl+C
or click Stop once in PyCharm. This option defaults to `False`.

```python
from pathlib import Path

from aiojournal import AsyncBatchRunner

runner = AsyncBatchRunner(
    max_concurrency=10, results_file_path=Path("tasks.csv"),
    finish_running_tasks_on_interrupt=True
)
```

On the first `SIGINT`, the runner skips queued calls, finishes active calls and
saves their results if a CSV journal is configured. Skipped calls leave no rows.
The runner then passes the interrupt to the original signal handler, so
`asyncio.run()` normally raises `KeyboardInterrupt`.

Press Ctrl+C again to interrupt immediately. Forcing the process to quit can
lose pending results. Signal handling applies to `map()`, `gather()`, and
`run_one()` on the main thread. Overlapping runs with this option enabled share
one handler.

## Example

```python
import asyncio
from pathlib import Path

from aiojournal import AsyncBatchRunner


# Coroutine to run, dict maps csv column names to their content
async def describe(value: int) -> dict[str, int | str]:
    await asyncio.sleep(0.1)
    return {
        "result": value * 2,
        "input": value,
        "parity": "even" if value % 2 == 0 else "odd",
    }


# Allow two calls to overlap and space their starts by at least 20 ms.
async def main() -> None:
    runner = AsyncBatchRunner(
        max_concurrency=2,
        results_file_path=Path("tasks.csv"),
        max_num_task_starts_per_duration=(2, 1),
        min_interval_between_task_starts=0.02,
    )
    results = await runner.map(
        describe,
        args_list=[{"value": 1}, {"value": 2}, {"value": 3}],
        task_ids=["one", "two", "three"],
    )
    # {"result": 2, "input": 1, "parity": "odd"}
    # {"result": 4, "input": 2, "parity": "even"}
    # {"result": 6, "input": 3, "parity": "odd"}


asyncio.run(main())
```

Each task appends a row to the `tasks.csv` output file, which can be read without loading the whole file:

```python
for result in runner.read_results_csv():  # generator
    print(result["task_id"], result["success"], result["result"])
```

And will look like this (with different timestamps and durations):

```csv
task_id,start_time,end_time,duration_seconds,success,error,result,input,parity
one,2026-08-23T16:00:00+00:00,2026-08-23T16:00:00.100000+00:00,0.1000,True,,2,1,odd
two,2026-08-23T16:00:00.020000+00:00,2026-08-23T16:00:00.120000+00:00,0.1000,True,,4,2,even
three,2026-08-23T16:00:01+00:00,2026-08-23T16:00:01.100000+00:00,0.1000,True,,6,3,odd
```

Columns names are inferred from the dictionary returned by the function provided to the
`map` method. The function may also return plain text, which in this case will be
written in a  `result` column.

By default, if a task fails, `map` and `gather` returns/saves it's exception while
running the rest of the batch. 
