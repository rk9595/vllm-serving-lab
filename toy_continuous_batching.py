#!/usr/bin/env python3
"""
toy_continuous_batching.py — The continuous-batching idea in ~50 lines.

This is a TEACHING toy, not a real engine. There's no GPU, no attention, no KV
cache — a "model step" just appends one character to each active sequence. The
ONLY thing this demonstrates is the scheduler insight that makes vLLM fast:

    Schedule at the ITERATION level, not the REQUEST level.

After every single step we (1) retire any sequence that just finished and
(2) immediately admit a waiting request into the freed slot — so the GPU
(here, the step loop) is never idle waiting for the slowest sequence in a
batch to drain. Contrast with static batching, where a batch is fixed until
its longest member finishes (head-of-line blocking = fat tail latency).

Run it:  python toy_continuous_batching.py
"""
from collections import deque
from dataclasses import dataclass, field
from itertools import count


@dataclass
class Request:
    rid: int
    gen_len: int                      # how many tokens this request will emit
    produced: int = 0                 # tokens emitted so far
    arrival_step: int = 0
    start_step: int = -1              # step it first entered the running batch
    finish_step: int = -1
    out: str = field(default="")

    @property
    def done(self):
        return self.produced >= self.gen_len


def continuous_batching(requests, max_batch):
    waiting = deque(requests)         # FIFO admission queue
    running = []                      # the live batch (composition changes each step)
    finished = []

    for step in count():
        # 1) ADMIT: fill free slots from the waiting queue (iteration-level scheduling)
        while waiting and len(running) < max_batch:
            req = waiting.popleft()
            req.start_step = step
            running.append(req)

        if not running:
            break                     # nothing running and nothing waiting -> done

        # 2) STEP: one "model forward pass" advances every running sequence by 1 token
        for req in running:
            req.out += chr(ord("a") + (req.produced % 26))
            req.produced += 1

        # 3) RETIRE: evict finished sequences NOW, freeing slots for the next step
        still_running = []
        for req in running:
            if req.done:
                req.finish_step = step
                finished.append(req)
            else:
                still_running.append(req)
        running = still_running

    return sorted(finished, key=lambda r: r.rid)


if __name__ == "__main__":
    # Heterogeneous lengths: this is where continuous batching shines. A static
    # batch would block short requests behind the 30-token one; here a finished
    # short request is replaced immediately.
    ids = count()
    reqs = [Request(rid=next(ids), gen_len=n) for n in (3, 30, 4, 5, 2, 8, 3, 6)]
    done = continuous_batching(reqs, max_batch=3)

    print(f"{'req':>4}{'len':>5}{'start':>7}{'finish':>8}{'latency(steps)':>16}")
    for r in done:
        print(f"{r.rid:>4}{r.gen_len:>5}{r.start_step:>7}{r.finish_step:>8}"
              f"{r.finish_step - r.start_step + 1:>16}")
    total_steps = max(r.finish_step for r in done) + 1
    print(f"\nfinished {len(done)} requests in {total_steps} steps "
          f"(max_batch=3). Notice short requests retire early and don't wait "
          f"on the 30-token one — that's the tail-latency win.")
