"""A graph run in the background, read as a stream of events (Design §17.1).

The dashboard has to draw the metrics (seconds in) while investigations and
commentary are still running, and give up at the whole-run budget even when
an LLM call is still in flight. `start_run` runs the graph in a daemon thread
with ``stream_mode=["updates", "values"]`` and puts every node completion and
every LLM-stage progress event (`nodes.Progress`) on a queue. The caller
(the Streamlit script thread, which is the only one that may draw) reads them
with `RunHandle.events`, which stops at ``until``.

``view`` is the state so far: every update merged in as it arrives, with the
list reducers (``anomalies``, ``investigations``, ``errors``) appended, so a
renderer can draw from it mid-run. When the run finishes it is replaced by
the graph's own final state. ``timeline`` records when each node finished,
in seconds from the start, for the per-stage timings the dashboard shows and
the stored run keeps.

Giving up at ``until`` does not stop the thread: it runs on to its next
budget check (`nodes.budget_spent`), which starts no further LLM call, and
then ends. Nothing it does after that reaches the page.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from riskpilot.adapters.config_loader import RiskPilotConfig
from riskpilot.graph import nodes
from riskpilot.graph.build import build_graph, initial_state
from riskpilot.graph.subgraph import LLM

__all__ = ["Event", "RunHandle", "start_run", "REDUCED_KEYS"]

logger = logging.getLogger(__name__)

# State keys with the operator.add reducer (graph/state.py): updates append.
REDUCED_KEYS = frozenset({"anomalies", "investigations", "errors"})


@dataclass(frozen=True)
class Event:
    kind: str  # "node" (a node finished) | "progress" | "error" | "done"
    node: str | None  # the node, for "node"; the stage, for "progress"
    data: Any  # the node's update, the progress event, or the exception
    elapsed_s: float  # seconds since the run started


@dataclass
class RunHandle:
    clock: Callable[[], float]
    started: float
    run_deadline: float | None
    view: dict = field(default_factory=dict)
    timeline: list[tuple[float, str]] = field(default_factory=list)
    finished: bool = False
    error: BaseException | None = None
    _queue: queue.Queue = field(default_factory=queue.Queue)

    def elapsed(self) -> float:
        return self.clock() - self.started

    def _put(self, kind: str, node: str | None, data: Any) -> None:
        self._queue.put(Event(kind, node, data, self.elapsed()))

    def _merge(self, update: dict | None) -> None:
        for key, value in (update or {}).items():
            if key in REDUCED_KEYS:
                self.view[key] = [*(self.view.get(key) or []), *(value or [])]
            else:
                self.view[key] = value

    def deterministic_done(self) -> bool:
        """The no-LLM half has finished: ``select_escalations`` ran (or the run ended)."""
        return self.finished or any(node in ("select_escalations", "abort_run") for _, node in self.timeline)

    def events(self, until: float | None = None, poll: float = 0.25) -> Iterator[Event]:
        """Events as they arrive, applied to ``view``, until the run ends or
        the clock passes ``until`` (then `finished` stays False).

        ``until`` only applies once the deterministic half is done: the
        metrics have no LLM in them and always render (§17)."""
        while True:
            if until is not None and self.clock() >= until and self.deterministic_done():
                return
            try:
                event = self._queue.get(timeout=poll)
            except queue.Empty:
                continue
            if event.kind == "node":
                self._merge(event.data)
                self.timeline.append((event.elapsed_s, event.node))
            elif event.kind == "error":
                self.error = event.data
            elif event.kind == "done":
                if event.data is not None:
                    self.view = dict(event.data)
                self.finished = True
            yield event
            if event.kind == "done":
                return


def start_run(
    cfg: RiskPilotConfig,
    *,
    as_of=None,
    fetch: nodes.Fetch = nodes.default_fetch,
    llm: LLM | None = None,
    investigation_log: nodes.InvestigationLogger | None = None,
    review_log: nodes.ReviewLogger | None = None,
    budget: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> RunHandle:
    """Start the graph in a daemon thread; read it with `RunHandle.events`.

    ``budget`` seconds (normally `build.budget_seconds`) sets ``run_deadline``
    from now, so the nodes stop starting LLM stages there; pass the handle's
    ``run_deadline`` as ``events(until=...)`` to stop waiting there too.
    """
    started = clock()
    deadline = None if budget is None else started + budget
    handle = RunHandle(clock=clock, started=started, run_deadline=deadline)
    graph = build_graph(
        cfg,
        fetch=fetch,
        llm=llm,
        investigation_log=investigation_log,
        review_log=review_log,
        clock=clock,
        progress=lambda event: handle._put("progress", event.get("stage"), event),
    )
    state0 = initial_state(cfg, as_of, run_deadline=deadline)

    def work() -> None:
        final = None
        try:
            for mode, chunk in graph.stream(state0, stream_mode=["updates", "values"]):
                if mode == "values":
                    final = chunk
                    continue
                for node, update in chunk.items():
                    handle._put("node", node, update)
        except BaseException as e:  # reported to the reader; the page still draws
            logger.exception("graph run failed")
            handle._put("error", None, e)
        finally:
            handle._put("done", None, final)

    threading.Thread(target=work, name="riskpilot-run", daemon=True).start()
    return handle
