"""One loopback TCP stream per logical tenant. Run with run.sh on the four-GPU host."""
import argparse
import ctypes as c
import csv
import hashlib
import queue
import socket
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

TENANTS, FRAMES, HOLD = 8, 224, 32
PIXELS = 1920 * 1080
REQUEST = struct.Struct("!III")
CLOCK = time.perf_counter_ns


def api(path):
    lib = c.CDLL(str(path.resolve()))
    for name, result, params in [
        ("build", None, []), ("setup", c.c_size_t, [c.c_int]*2),
        ("upload", None, [c.c_int]*3), ("release", None, [c.c_int]),
        ("render", c.c_void_p, [c.c_int]*4+[c.POINTER(c.c_float)]),
        ("readKeys", None, [c.c_int, c.c_void_p]),
    ]:
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = params, result
    return lib


def request(t, f, mode):
    # Alternate projects. Each tenant explores seven fault blocks in its own project.
    region = 0 if mode == 'hot' else f // HOLD
    return f, t % 2 * 28 + 4 * region + t // 2, (f + 3*t) % 16


def connect(stack):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        client = stack.enter_context(socket.create_connection(listener.getsockname(), timeout=30))
        server = stack.enter_context(listener.accept()[0])
        server.settimeout(30)
        for sock in (client, server):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return client, server


def receive(sock, target):
    view = memoryview(target)
    while view:
        count = sock.recv_into(view)
        if not count:
            raise ConnectionError('short read')
        view = view[count:]


class Worker:
    def __init__(self, lib, gpu, n):
        self.lib, self.gpu = lib, gpu
        self.tenants = list(range(gpu, TENANTS, n))
        self.owned = [request(t, r*HOLD, 'wide')[1]
                      for r in range(7) for t in self.tenants]
        self.slots = min(23, len(self.owned))
        remaining = lib.setup(gpu, self.slots)
        print(f'gpus={n} gpu={gpu} slots={self.slots} free_B={remaining}', flush=True)
        self.available = queue.Queue()
        for i in range(3):
            self.available.put(i)

    def reset(self):
        self.lru = {}
        for i, block in enumerate(self.owned[:self.slots]):
            self.lib.upload(self.gpu, i, block)
            self.lru[block] = i
        for state in range(16):
            self.lib.render(self.gpu, 0, state, 0, c.byref(c.c_float()))

    def check(self):
        # Outside timing. Change slot and GPU between runs, compare keys and RGBA.
        keys = c.create_string_buffer(8*PIXELS)
        for block in self.owned:
            slot = block % self.slots
            self.lib.upload(self.gpu, slot, block)
            out = self.lib.render(self.gpu, slot, block % 16, 0, c.byref(c.c_float()))
            self.lib.readKeys(self.gpu, keys)
            h = hashlib.sha256(keys)
            h.update((c.c_ubyte * (4*PIXELS)).from_address(out))
            yield block, self.gpu, h.hexdigest()

    def serve(self, incoming, outgoing):
        # One FIFO across equal-rate, bounded tenants. No cross-project reads.
        for _ in range(FRAMES*len(self.tenants)):
            t, block, state, row = incoming.get(timeout=30)
            if t not in self.tenants or block not in self.owned or block // 28 != t % 2:
                raise ValueError('invalid project or shard')
            buf = self.available.get(timeout=30)
            start = CLOCK()
            slot = self.lru.pop(block, None)
            miss = slot is None
            if miss:
                slot = self.lru.pop(next(iter(self.lru)))
                self.lib.upload(self.gpu, slot, block)
            self.lru[block] = slot
            loaded = CLOCK()
            gpu_ms = c.c_float()
            ptr = self.lib.render(self.gpu, slot, state, buf, c.byref(gpu_ms))
            done = CLOCK()
            row.update(start=start, miss=int(miss), loaded=loaded, gpu_ms=round(gpu_ms.value, 6),
                       ready=done)
            outgoing[t].put((buf, ptr))


def replay(workers, mode, hz, rep, writer):
    n = len(workers)
    incoming = [queue.Queue() for _ in workers]
    outgoing = [queue.Queue() for _ in range(TENANTS)]
    records = [[dict(mode=mode, hz=hz, gpus=n, rep=rep, tenant=t, frame=f, gpu=t%n)
                for f in range(FRAMES)] for t in range(TENANTS)]

    def send_requests(t, client):
        for f, row in enumerate(records[t]):
            due = origin + round((f + t/TENANTS) * 1e9/hz)
            time.sleep(max(0, (due-CLOCK())/1e9))
            row.update(due=due, sent=CLOCK())
            client.sendall(REQUEST.pack(*request(t, f, mode)))

    def enqueue(t, server):
        msg = bytearray(REQUEST.size)
        for f, row in enumerate(records[t]):
            receive(server, msg)
            arrived = CLOCK()
            seq, block, state = REQUEST.unpack(msg)
            if (seq, block, state) != request(t, f, mode):
                raise ValueError('request mismatch')
            row.update(block=block, state=state, arrived=arrived)
            incoming[t%n].put((t, block, state, row))

    def respond(t, server):
        for _ in range(FRAMES):
            buf, ptr = outgoing[t].get(timeout=30)
            server.sendall((c.c_ubyte * (4*PIXELS)).from_address(ptr))
            workers[t%n].available.put(buf)

    def collect(t, client):
        frame = bytearray(4*PIXELS)
        for row in records[t]:
            receive(client, frame)
            row.update(received=CLOCK())

    with ExitStack() as stack:
        sockets = [connect(stack) for _ in range(TENANTS)]
        with ThreadPoolExecutor(4*TENANTS+n) as pool:
            jobs = [pool.submit(w.serve, incoming[w.gpu], outgoing) for w in workers]
            origin = CLOCK() + 300_000_000
            for t, (client, server) in enumerate(sockets):
                jobs.extend([pool.submit(send_requests, t, client), pool.submit(enqueue, t, server),
                             pool.submit(respond, t, server), pool.submit(collect, t, client)])
            for job in jobs:
                job.result()
    for rows in records:
        for row in rows:
            for field in ('due', 'sent', 'arrived', 'start', 'loaded', 'ready', 'received'):
                row[field] -= origin
            writer.writerow(row)
    print(mode, hz, n, rep, 'complete', flush=True)


def main(out, three):
    lib = api(out/'blocks.so')
    lib.build()
    with (out/'requests.csv').open('x') as raw, (out/'checks.csv').open('x') as digest:
        fields = 'mode hz gpus rep tenant frame gpu block state due sent arrived start loaded gpu_ms ready received miss'
        writer = csv.DictWriter(raw, fieldnames=fields.split())
        writer.writeheader()
        checks = csv.writer(digest)
        checks.writerow(['gpus', 'block', 'gpu', 'sha256'])
        for rep in range(1, 4):
            order = [2, 4] if rep % 2 else [4, 2]
            for n in ([3] if three else order):
                with ThreadPoolExecutor(n) as pool:
                    workers = [Worker(lib, g, n) for g in range(n)]
                    if rep == 1:
                        for w in workers:
                            for result in w.check():
                                checks.writerow((n, *result))
                    for mode, hz in [('hot', 30), ('hot', 60), ('wide', 60)]:
                        if hz == 30 and rep > 1:
                            continue
                        list(pool.map(Worker.reset, workers))
                        replay(workers, mode, hz, rep, writer)
                        raw.flush()
                    for w in workers:
                        lib.release(w.gpu)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--three', action='store_true', help='run the separate three-card control')
    args = parser.parse_args()
    main(args.out, args.three)
