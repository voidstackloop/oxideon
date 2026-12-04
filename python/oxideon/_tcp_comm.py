"""A small TCP transport for `oxideon.distributed`: real collectives between processes.

Rank 0 listens on `MASTER_ADDR:MASTER_PORT`, every other rank connects to it (a star). Each collective is one round:
every rank sends its contribution to rank 0, which combines them in rank order (so results are deterministic and
identical on every rank) and sends each rank its part. Messages are length-prefixed pickles of NumPy arrays and plain
Python values; peers are the processes of one job, started by `launch_workers` or a torchrun-style launcher.

ponytail: star topology through rank 0 (O(world) traffic at the root per collective); a ring or tree when jobs grow past a
handful of processes.
"""

import hmac
import io
import os
import pickle
import socket
import struct
import time
from typing import Any, Callable, List

import numpy as np

_HEADER = struct.Struct("!Q")


def _send(sock: socket.socket, obj: Any) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(_HEADER.pack(len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("oxideon.distributed: a peer closed the connection")
        got += k
    return bytes(buf)


# What a message may contain: NumPy arrays and dtypes, and plain containers / scalars. Anything else (a class with a
# `__reduce__` that runs code) is refused, so a process that connects to the port cannot execute code in this one.
_SAFE_GLOBALS = frozenset({
    ("builtins", "list"), ("builtins", "tuple"), ("builtins", "dict"), ("builtins", "set"), ("builtins", "frozenset"),
    ("builtins", "int"), ("builtins", "float"), ("builtins", "complex"), ("builtins", "str"), ("builtins", "bytes"),
    ("builtins", "bytearray"), ("builtins", "bool"),
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer"),
})

#: Upper bound of one message (a corrupt or hostile length prefix must not make this process allocate without limit).
MAX_MESSAGE_BYTES = 1 << 34


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _SAFE_GLOBALS:
            raise pickle.UnpicklingError(f"oxideon.distributed: refused '{module}.{name}' in a message")
        return super().find_class(module, name)


def _recv(sock: socket.socket) -> Any:
    (n,) = _HEADER.unpack(_recv_exact(sock, _HEADER.size))
    if n > MAX_MESSAGE_BYTES:
        raise ConnectionError(f"oxideon.distributed: a message of {n} bytes is above the limit")
    return _SafeUnpickler(io.BytesIO(_recv_exact(sock, n))).load()


def job_token() -> str:
    """The job's shared secret (`OXIDEON_DIST_TOKEN`, set by the launchers): ranks prove they belong to the job with it."""
    return os.environ.get("OXIDEON_DIST_TOKEN", "")


def reduce_arrays(arrays: List[np.ndarray], op: str) -> np.ndarray:
    """Combines the ranks' arrays (in rank order) with a collective reduction op."""
    if op in ("sum", "add"):
        out = arrays[0].copy()
        for a in arrays[1:]:
            out = out + a
        return out.astype(arrays[0].dtype, copy=False)
    if op in ("avg", "mean"):
        out = arrays[0].astype(np.float64)
        for a in arrays[1:]:
            out = out + a
        return (out / len(arrays)).astype(arrays[0].dtype)
    table = {"max": np.maximum, "min": np.minimum, "product": np.multiply, "band": np.bitwise_and,
             "bor": np.bitwise_or, "bxor": np.bitwise_xor}
    fn = table[op]
    out = arrays[0].copy()
    for a in arrays[1:]:
        out = fn(out, a)
    return out


class TcpGroup:
    """The connections of one process to the job's other processes."""

    def __init__(self, rank: int, world_size: int, host: str, port: int, timeout: float = 120.0):
        self.rank, self.world_size = int(rank), int(world_size)
        self._peers: List[socket.socket] = []
        self._root: Any = None
        deadline = time.monotonic() + timeout
        if self.rank == 0:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((host, port))
            server.listen(self.world_size)
            server.settimeout(timeout)
            peers = {}
            try:
                while len(peers) < self.world_size - 1:
                    conn, _ = server.accept()
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    conn.settimeout(None)
                    try:
                        hello = _recv(conn)
                    except (ConnectionError, pickle.UnpicklingError, EOFError, ValueError):
                        conn.close()  # not one of the job's ranks: ignore it and keep waiting
                        continue
                    r, token = hello if isinstance(hello, tuple) and len(hello) == 2 else (None, None)
                    if not isinstance(token, str) or not hmac.compare_digest(token, job_token()):
                        conn.close()  # a process without the job's token
                        continue
                    if not isinstance(r, int) or not 0 < r < self.world_size or r in peers:
                        conn.close()
                        raise RuntimeError(f"oxideon.distributed: unexpected rank {r!r} connected")
                    peers[r] = conn
            except socket.timeout as e:
                raise RuntimeError(f"oxideon.distributed: only {len(peers) + 1} of {self.world_size} ranks joined "
                                   f"within {timeout:.0f} s") from e
            finally:
                server.close()
            self._peers = [peers[r] for r in range(1, self.world_size)]
        else:
            while True:
                try:
                    sock = socket.create_connection((host, port), timeout=5.0)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"oxideon.distributed: rank {self.rank} could not reach rank 0 at "
                                           f"{host}:{port} within {timeout:.0f} s") from None
                    time.sleep(0.1)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(None)
            _send(sock, (self.rank, job_token()))
            self._root = sock
        self._timeout = timeout
        self._p2p_out: dict = {}
        self._p2p_in: dict = {}
        self._p2p_pending: list = []
        # point-to-point: every rank listens on an ephemeral port of the interface it reaches rank 0 through, and the
        # addresses are shared once; pairs connect on first use (one connection per direction)
        if self.world_size > 1:
            local_ip = (self._root or self._peers[0]).getsockname()[0]
            self._p2p_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._p2p_server.bind((local_ip, 0))
            self._p2p_server.listen(self.world_size)
            mine = (local_ip, self._p2p_server.getsockname()[1])
            self._p2p_addrs = self.exchange(mine, lambda items: [items] * len(items))
        else:
            self._p2p_server = None
            self._p2p_addrs = []

    def exchange(self, obj: Any, combine: Callable[[List[Any]], List[Any]]) -> Any:
        """One collective round: rank 0 gathers every rank's `obj` (in rank order), `combine` maps that list to one
        result per rank, and each rank gets its own. `combine` runs on rank 0 only."""
        if self.world_size == 1:
            return combine([obj])[0]
        if self.rank == 0:
            items = [obj] + [_recv(p) for p in self._peers]
            results = combine(items)
            for r, p in enumerate(self._peers, start=1):
                _send(p, results[r])
            return results[0]
        _send(self._root, obj)
        return _recv(self._root)

    def send_to(self, obj: Any, dst: int) -> None:
        """Point-to-point: sends `obj` to rank `dst` (which must call `recv_from(self.rank)`)."""
        if not 0 <= dst < self.world_size or dst == self.rank:
            raise ValueError(f"oxideon.distributed.send: invalid destination rank {dst}")
        conn = self._p2p_out.get(dst)
        if conn is None:
            conn = socket.create_connection(tuple(self._p2p_addrs[dst]), timeout=self._timeout)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(None)
            _send(conn, (self.rank, job_token()))
            self._p2p_out[dst] = conn
        _send(conn, obj)

    def recv_from(self, src: int) -> Any:
        """Point-to-point: receives the next object rank `src` sent with `send_to`."""
        if not 0 <= src < self.world_size or src == self.rank:
            raise ValueError(f"oxideon.distributed.recv: invalid source rank {src}")
        self._p2p_server.settimeout(self._timeout)
        while src not in self._p2p_in:
            try:
                conn, _ = self._p2p_server.accept()
            except socket.timeout as e:
                raise RuntimeError(f"oxideon.distributed.recv: rank {src} did not connect within {self._timeout:.0f} s") from e
            conn.settimeout(None)
            try:
                hello = _recv(conn)
            except (ConnectionError, pickle.UnpicklingError, EOFError, ValueError):
                conn.close()
                continue
            r, token = hello if isinstance(hello, tuple) and len(hello) == 2 else (None, None)
            if not isinstance(token, str) or not hmac.compare_digest(token, job_token()) or not isinstance(r, int) \
                    or not 0 <= r < self.world_size or r in self._p2p_in:
                conn.close()
                continue
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._p2p_in[r] = conn
        return _recv(self._p2p_in[src])

    def close(self) -> None:
        for s in list(self._p2p_out.values()) + list(self._p2p_in.values()) + ([self._p2p_server] if getattr(self, "_p2p_server", None) else []):
            try:
                s.close()
            except OSError:
                pass
        self._p2p_out, self._p2p_in = {}, {}
        for s in self._peers + ([self._root] if self._root is not None else []):
            try:
                s.close()
            except OSError:
                pass
        self._peers, self._root = [], None
