"""Progress display: rich bars in a terminal, periodic lines otherwise."""

from __future__ import annotations

import sys
import time


class Progress:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.tty = enabled and sys.stderr.isatty()
        self._rich = None
        self._plain: dict[int, list] = {}
        self._n = 0
        if self.tty:
            try:
                from rich.progress import (
                    BarColumn,
                    MofNCompleteColumn,
                    TextColumn,
                    TimeElapsedColumn,
                    TimeRemainingColumn,
                )
                from rich.progress import Progress as RichProgress

                self._rich = RichProgress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(),
                                          TimeElapsedColumn(), TimeRemainingColumn(), transient=False)
                self._rich.start()
            except Exception:  # noqa: BLE001
                self._rich = None

    def add(self, label: str, total: int) -> int:
        if self._rich is not None:
            return self._rich.add_task(label, total=total)
        self._n += 1
        self._plain[self._n] = [label, total, 0, time.monotonic(), 0.0]
        return self._n

    def advance(self, bar: int) -> None:
        if self._rich is not None:
            self._rich.advance(bar)
            return
        if bar not in self._plain:
            return
        st = self._plain[bar]
        st[2] += 1
        now = time.monotonic()
        if self.enabled and (st[2] == st[1] or now - st[4] > 15):
            st[4] = now
            print(f"  {st[0]}: {st[2]}/{st[1]} ({now - st[3]:.0f}s)", file=sys.stderr, flush=True)

    def done(self, bar: int) -> None:
        pass

    def stop(self) -> None:
        if self._rich is not None:
            self._rich.stop()
            self._rich = None
