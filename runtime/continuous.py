"""Event-loop continuous input and interruptible output, fixed-weight backends.

Protocol correctness, not language understanding. Backend yields atomic output units
(tokens/chars by its own definition). Cancellation is cooperative; revision fences
also reject output from a backend that ignores cancellation. No GPU preemption.
"""
import asyncio
import copy
from collections import deque
from dataclasses import dataclass
from itertools import islice
import time


class JournalCursorExpired(ValueError):
    def __init__(self, cursor, oldest_cursor):
        super().__init__(f'journal cursor {cursor} expired; oldest retained cursor is {oldest_cursor}')
        self.oldest_cursor = oldest_cursor


@dataclass(frozen=True)
class GenerationRequest:
    revision: int
    inputs: tuple
    committed_prefix: str
    started_at: float
    committed_prefix_offset: int = 0
    context: object = None


class ContinuousRunner:
    def __init__(self, backend, *, history_limit=64, max_committed_chars=100000,
                 max_generation_tasks=4, rolling_output=False, journal_limit=None):
        if type(max_generation_tasks) is not int or max_generation_tasks<1:
            raise ValueError('positive generation task bound required')
        self.max_generation_tasks=max_generation_tasks
        if type(history_limit) is not int or history_limit < 1:
            raise ValueError('positive history limit required')
        if type(max_committed_chars) is not int or max_committed_chars < 1:
            raise ValueError('positive output budget required')
        if type(rolling_output) is not bool:
            raise ValueError('explicit boolean rolling output policy required')
        if journal_limit is not None and (type(journal_limit) is not int or journal_limit < 1):
            raise ValueError('positive journal limit required')
        self.backend = backend
        self.inputs = deque(maxlen=history_limit)
        self.max_committed_chars = max_committed_chars
        self._rolling_output = rolling_output
        self._committed_chars = 0
        self._committed_prefix_offset = 0
        self.revision = 0
        self._generation_revision = None
        self._committed = deque()
        self._journal = deque(maxlen=journal_limit)
        self._journal_start = 0
        self.state = 'listening'
        self.closed = False
        self._shutdown_complete = False
        self._active = None
        self._pending_revision = None
        self._response_inputs = ()
        self._response_context = None
        self._tasks = set()
        self._changed = asyncio.Event()
        self._started = time.perf_counter()

    @property
    def output(self):
        """Return the retained committed text in arrival order."""
        return ''.join(x['unit'] for x in self._committed)

    @property
    def committed(self):
        return list(self._committed)

    @property
    def journal(self):
        return list(self._journal)

    @property
    def oldest_event_cursor(self):
        return self._journal_start

    @property
    def event_cursor(self):
        return self._journal_start + len(self._journal)

    @property
    def started_at(self):
        """Monotonic origin of the relative times in the runtime journal."""
        return self._started

    @property
    def committed_end_offset(self):
        return self._committed_prefix_offset + self._committed_chars

    def _record(self, kind, **details):
        if len(self._journal) == self._journal.maxlen:
            self._journal_start += 1
        self._journal.append({'kind': kind, 'at': time.perf_counter()-self._started,
                              'revision': self.revision, **details})
        self._changed.set()

    def _retain_commit(self, item):
        size = len(item['unit'])
        if size > self.max_committed_chars or (
            not self._rolling_output and self._committed_chars + size > self.max_committed_chars
        ):
            raise ValueError('committed output budget exceeded')
        while self._committed_chars + size > self.max_committed_chars:
            removed = len(self._committed.popleft()['unit'])
            self._committed_chars -= removed
            self._committed_prefix_offset += removed
        self._committed.append(item)
        self._committed_chars += size

    def _invalidate(self, reason):
        if self._active is not None and not self._active.done():
            self._active.cancel()
            self._record('cancel_requested', reason=reason)
        self._active = None
        self._generation_revision = None
        self._pending_revision = None

    def _task_done(self,task):
        self._tasks.discard(task)
        if not task.cancelled():task.exception()
        if self._pending_revision==self.revision and not self.closed:
            self._schedule_response()
        self._changed.set()

    def _schedule_response(self):
        if sum(not task.done() for task in self._tasks)>=self.max_generation_tasks:
            self._pending_revision=self.revision
            self._record('response_deferred',reason='generation_task_capacity')
            return
        self._pending_revision=None
        self._generation_revision=self.revision
        request=GenerationRequest(self.revision,self._response_inputs,self.output,
                                  time.perf_counter()-self._started,
                                  self._committed_prefix_offset,self._response_context)
        task=asyncio.create_task(self._consume(request))
        self._active=task;self._tasks.add(task)
        task.add_done_callback(self._task_done)

    async def observe(self, text, *, should_respond=True, context=None):
        """Append event atomically before awaiting anything; never wait for inference."""
        if self.closed:
            raise RuntimeError('runner is closed')
        if not isinstance(text,str) or not text:
            raise ValueError('nonempty input text required')
        if type(should_respond) is not bool:
            raise ValueError('explicit boolean response policy required')
        # Optional synchronous queue submission: must not perform inference or await.
        # Queue rejection happens before revision/history changes, so callers can retry.
        if hasattr(self.backend,'submit_input'):
            self.backend.submit_input(self.revision+1,text)
        self.revision += 1
        self._invalidate('new_input')
        self.inputs.append((self.revision,text))
        self._record('input_received', text=text, should_respond=should_respond)
        self.state='listening'
        if should_respond:
            self._response_inputs=tuple(self.inputs)
            self._response_context=context
            self._schedule_response()
        return self.revision

    async def observe_background(self,text,*,relevance_assertion):
        """Caller explicitly asserts no effect on current speech; not model judgement.

        Backend ingest still runs if supported. Current generation uses its original
        snapshot and does not magically consume this new event. Misclassification
        may permit stale semantic assertions despite a valid scheduling fence.
        """
        if self.closed:raise RuntimeError('runner is closed')
        if not isinstance(text,str) or not text:raise ValueError('nonempty input text required')
        if not isinstance(relevance_assertion,str) or not relevance_assertion.strip():
            raise ValueError('explicit nonempty caller relevance justification required')
        if hasattr(self.backend,'submit_input'):
            self.backend.submit_input(self.revision+1,text)
        self.revision+=1
        self.inputs.append((self.revision,text))
        if self._pending_revision is not None:self._pending_revision=self.revision
        self._record('background_input_received',text=text,should_respond=False,
                     relevance_assertion=relevance_assertion,
                     output_fence_revision=self._generation_revision)
        return self.revision

    async def interrupt(self, reason='external_interrupt'):
        if self.closed: raise RuntimeError('runner is closed')
        self.revision += 1
        self._invalidate(reason)
        self.state='listening'
        self._record('interrupted',reason=reason)

    async def resume(self, *, context=None):
        """Replan without inventing another input event or evicting real history."""
        if self.closed or not self.inputs:raise RuntimeError('open runner with input required')
        self.revision+=1
        self._invalidate('resume_replan')
        self._record('resume_requested')
        self._response_inputs=tuple(self.inputs)
        self._response_context=context
        self._schedule_response()
        return self.revision

    async def _consume(self, request):
        self._record('generation_started', generation_revision=request.revision)
        stream=None
        try:
            stream=self.backend.generate(request)
            async for unit in stream:
                # No await between revision check and append: this is the commit fence.
                if self.closed or request.revision != self._generation_revision:
                    self._record('stale_unit_dropped',generation_revision=request.revision)
                    break
                if not isinstance(unit,str) or not unit:
                    raise ValueError('backend output unit must be nonempty text')
                item={'unit':unit,'revision':request.revision,
                      'at':time.perf_counter()-self._started}
                self._retain_commit(item)
                self.state='speaking'
                self._record('output_committed',unit=unit,generation_revision=request.revision,
                             output_fence_revision=self._generation_revision,
                             latest_observation_revision=self.revision)
            if request.revision==self._generation_revision and not self.closed:
                self.state='listening';self._record('generation_finished',generation_revision=request.revision)
        except asyncio.CancelledError:
            self._record('generation_cancelled',generation_revision=request.revision)
            raise
        except Exception as exc:
            self._record('generation_failed',generation_revision=request.revision,
                         error=type(exc).__name__+': '+str(exc))
            if request.revision==self._generation_revision:self.state='listening'
        finally:
            if stream is not None and hasattr(stream,'aclose'):
                try:
                    await stream.aclose()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._record('stream_cleanup_failed',generation_revision=request.revision,
                                 error=type(exc).__name__+': '+str(exc))

    async def wait_event(self, predicate, *, timeout=5):
        """Wait for a matching retained event, including events already recorded."""
        async def wait():
            while True:
                self._changed.clear()
                for event in self._journal:
                    if predicate(event):return event
                await self._changed.wait()
        return await asyncio.wait_for(wait(),timeout)

    async def read_events(self,cursor=0,*,timeout=5):
        """Read copied events using an absolute cursor; report any retention gap."""
        if type(cursor) is not int or cursor < 0 or cursor > self.event_cursor:
            raise ValueError('journal cursor outside recorded range')
        async def wait():
            while True:
                self._changed.clear()
                start = cursor - self.oldest_event_cursor
                if start < 0:
                    raise JournalCursorExpired(cursor, self.oldest_event_cursor)
                if cursor < self.event_cursor:
                    return self.event_cursor,copy.deepcopy(list(islice(self._journal, start, None)))
                if self._shutdown_complete:return cursor,[]
                await self._changed.wait()
        return await asyncio.wait_for(wait(),timeout)

    async def wait_idle(self, *, timeout=5):
        """Wait for scheduled and deferred generation to finish."""
        async def wait():
            while self._tasks or self._pending_revision is not None:
                self._changed.clear()
                await self._changed.wait()
        await asyncio.wait_for(wait(), timeout)

    async def close(self, *, timeout=5):
        if self._shutdown_complete:
            return
        if not self.closed:
            self.closed=True;self.revision+=1;self._invalidate('close');self.state='closed'
        for task in list(self._tasks):task.cancel()
        if self._tasks:
            done,pending=await asyncio.wait(list(self._tasks),timeout=timeout)
            for task in done:
                if not task.cancelled():task.exception()
            if pending:
                self._record('shutdown_timeout',pending_tasks=len(pending))
                raise TimeoutError('backend tasks ignored shutdown; not a hard realtime backend')
        if not self._shutdown_complete:
            self._shutdown_complete = True
            self._record('closed')
