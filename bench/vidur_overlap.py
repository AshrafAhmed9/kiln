"""Run inside Vidur's environment and working directory, once per chunk size."""

import json
import sys

from vidur.config import SimulationConfig
from vidur.entities import Request
from vidur.events import RequestArrivalEvent
from vidur.simulator import Simulator
from vidur.utils.random import set_seeds


class Pair(Simulator):
    def _init_event_queue(self):
        self.short = Request(arrived_at=0.0, num_prefill_tokens=7, num_decode_tokens=80)
        self.long = None
        self.times = [[], []]
        self._add_event(RequestArrivalEvent(0.0, self.short))

    def _add_events(self, events):
        super()._add_events(events)
        # Observe Vidur's simulated token completions after each event.
        for request, stamps in zip((self.short, self.long), self.times):
            if request and request.num_processed_decode_tokens > len(stamps):
                stamps.append(self._time)
                assert len(stamps) == request.num_processed_decode_tokens
        if len(self.times[0]) == 16 and self.long is None and chunk:
            self.long = Request(
                arrived_at=self._time, num_prefill_tokens=512, num_decode_tokens=8
            )
            self._add_event(RequestArrivalEvent(self._time, self.long))


if __name__ == "__main__":
    chunk = int(sys.argv.pop(1))
    # Sarathi counts the one ongoing decode token against its total budget.
    sys.argv.extend(["--sarathi_scheduler_config_chunk_size", str((chunk or 512) + 1)])
    config = SimulationConfig.create_from_cli_args()
    set_seeds(config.seed)
    sim = Pair(config)
    sim.run()
    short, long = [[round(t * 1000, 5) for t in row] for row in sim.times]
    assert len(short) == 80 and len(long) == (8 if chunk else 0)
    print(
        json.dumps(
            dict(
                chunk=chunk,
                short_ms=short,
                long_ms=long,
                max_gap_ms=max(b - a for a, b in zip(short[15:], short[16:])),
                first_ms=long[0] - short[15] if long else None,
                remaining_ms=short[-1] - short[15],
            )
        )
    )
