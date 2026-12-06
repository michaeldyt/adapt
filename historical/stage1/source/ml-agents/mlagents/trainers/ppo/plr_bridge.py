"""Local Editor PLR bridge. Inert unless WALKER_PLR_DIR is set."""
import json
import os
from pathlib import Path
import numpy as np

class Bridge:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.indices = {}
        self.partial = {}
        self.scores = np.zeros(64)
        self.updates = 0

    def record(self, agent, advantages, done, interrupted=False):
        if not agent.startswith('agent_0-'):
            raise RuntimeError('Walker PLR supports one local Unity Editor (worker 0) only')
        protocol_id = agent[len('agent_0-'):]
        path = self.directory / ('agent-' + protocol_id + '.csv')
        lines = path.read_text().splitlines()
        index = self.indices.get(agent, 0)
        if index >= len(lines):
            raise RuntimeError('PLR episode mapping missing; stop rather than score the wrong terrain')
        draw, level = map(int, lines[index].split(','))
        if not 0 <= level < 64:
            raise RuntimeError('Invalid PLR level')
        values = np.abs(np.asarray(advantages, dtype=float))
        if not np.isfinite(values).all():
            raise RuntimeError('Non-finite PLR advantages')
        total, count, prior_draw = self.partial.get(agent, (0., 0, draw))
        if prior_draw != draw:
            raise RuntimeError('PLR episode changed within a trajectory')
        total += float(values.sum()); count += len(values)
        self.partial[agent] = total, count, draw
        if done:
            self.indices[agent] = index + 1
            del self.partial[agent]
            if interrupted or not count:
                return
            self.scores[level] = total / count
            self.updates += 1
            # Atomic replacement: Unity reads a complete snapshot or the previous one.
            target = self.directory/'scores.json'
            temporary = self.directory/'scores.tmp'
            temporary.write_text(json.dumps(dict(updates=self.updates, scores=self.scores.tolist())))
            os.replace(temporary, target)
            with (self.directory/'score-audit.csv').open('a') as f:
                f.write(f'{self.updates},{agent},{draw},{level},{count},{total/count}\n')

_bridge = None
def record(agent, advantages, done, interrupted=False):
    global _bridge
    directory = os.environ.get('WALKER_PLR_DIR')
    if not directory:
        return
    if _bridge is None:
        _bridge = Bridge(directory)
    _bridge.record(agent, advantages, done, interrupted)
