"""One weight per cluster, KM1 on projected tiles. Separate from 2026 multi-constraint work."""
import argparse
import time
from pathlib import Path
import mtkahypar as m

p = argparse.ArgumentParser()
p.add_argument('graph', type=Path)
p.add_argument('out', type=Path)
p.add_argument('--threads', type=int, default=4)
p.add_argument('--seed', type=int, default=11)
a = p.parse_args()
t = time.monotonic()
runtime = m.initialize(a.threads)
ctx = runtime.context_from_preset(m.PresetType.DETERMINISTIC)
ctx.set_partitioning_parameters(4, 0.05, m.Objective.KM1)
m.set_seed(a.seed)
graph = runtime.hypergraph_from_file(str(a.graph), ctx)
part = graph.partition(ctx)
with a.graph.open() as f:
    count = int(f.readline().split()[1])
owner = [part.block_id(i) for i in range(count)]
if set(owner) != set(range(4)):
    raise RuntimeError("empty partition or invalid block ID")
weights = [part.block_weight(i) for i in range(4)]
print('KM1', part.km1(), 'triangle_count', weights, 'partition_seconds', time.monotonic()-t)
a.out.write_text(''.join(f'{v}\n' for v in owner))
