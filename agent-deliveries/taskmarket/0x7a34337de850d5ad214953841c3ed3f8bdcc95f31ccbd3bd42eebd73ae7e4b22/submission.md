# A restartable Python RPC layer for EVM logs

Scan a contract on BSC or Ethereum using a small pool of independent, permitted public RPC providers. A slice is a fixed run of consecutive blocks. Its events and next-block cursor become durable together. A failed slice leaves the previous checkpoint intact.

## Run offline

Use Python 3.11+ with the standard `sqlite3` and `ssl` modules. No packages to install, accounts to create or configuration to fetch. The tests and demo use synthetic logs, temporary SQLite databases, a virtual clock and HTTP servers on `127.0.0.1` with OS-assigned ports. Allow local loopback sockets. Internet access is unnecessary.

Save this document as `submission.md`. In the same directory, save the following helper as `unpack.py`. It copies only six named blocks into a new folder and refuses to overwrite an existing folder. You can also save each named block manually.

```python
from pathlib import Path

doc = Path("submission.md").read_text(encoding="utf-8-sig")
out = Path("rpc_demo")
out.mkdir()
fence = chr(96) * 3
for name in ("rpc.py", "scanner.py", "mock_rpc.py", "example.json", "demo.py", "test_scanner.py"):
    lang = "json" if name.endswith(".json") else "python"
    marker = f"### `{name}`\n\n{fence}{lang}\n"
    if doc.count(marker) != 1:
        raise ValueError(name)
    body, end, _ = doc.split(marker)[1].partition(f"\n{fence}\n")
    if not end:
        raise ValueError(name)
    (out / name).write_bytes((body + "\n").encode("utf-8"))
```

```text
python -B -S unpack.py
cd rpc_demo
python -B -S -m unittest -v
python -B -S demo.py
```

The suite runs 29 tests. Start with `demo.py` to see how the pieces connect. The included run uses the BSC chain ID and an invented contract, topic and event stream. Change `chain` to `1` for the same simulation with the Ethereum chain ID.

## Reproduce a rate limit and a range cap

### `example.json`

```json
{
  "chain": 56,
  "start": 100,
  "target": 111,
  "slice_blocks": 8,
  "initial_width": 8,
  "retry_after": 15,
  "backup_limit": 3,
  "event_blocks": [101, 103, 107, 110]
}
```

### Expected output

```text
{"status": "more", "cursor": 108, "committed": 8, "remaining": 4, "blocks_per_sec": 0.889, "eta_seconds": 4.5, "retry_in": null}
{"status": "done", "cursor": 112, "committed": 4, "remaining": 0, "blocks_per_sec": 1.0, "eta_seconds": 0.0, "retry_in": null}
{"primary": [[100, 107]], "backup": [[100, 107], [100, 103], [100, 101], [102, 104], [105, 107], [108, 110], [111, 111]], "stored_blocks": [101, 103, 107, 110]}
```

The final line traces every attempted log range, including failures. The primary returns HTTP 429 for 100–107. The backup rejects sizes 8 and 4, accepts 2 and then grows to 3. The first committed ranges are 100–101, 102–104 and 105–107. The second slice finishes at 111, so the next unseen block is 112.

The first slice takes 9 virtual seconds, including health checks, rejected requests and pacing. Its rate is 8/9 blocks per second. Four blocks remain, giving an ETA of 4 ÷ (8/9) = 4.5 seconds. Only the display rounds the rate. These numbers illustrate the math and make no prediction about a live provider.

## Integrate the layer

`rpc.py` and `scanner.py` are the library. Pass one or more trusted bare HTTPS origins for the **same** chain. Use independent providers that explicitly permit your traffic and set spacing to comply with their limits. Keep one worker, one pool and one scanner alive. The following function makes a bounded pass when called by your application. Nothing here runs in the demo.

```python
from contextlib import closing
import sqlite3

from rpc import Cooldowns, Pool
from scanner import Scanner


def catch_up(origins, chain_id, first, safe_target, contract, topic0=None):
    reports = []
    with closing(sqlite3.connect("limits.db")) as limits:
        pool = Pool(origins, chain_id, spacing=2.0, cooldowns=Cooldowns(limits))
        with closing(Scanner(pool, "events.db", first, contract, topic0)) as scan:
            for _ in range(4):
                report = scan.step(safe_target, max_blocks=256, max_rounds=48, wait_budget=8)
                reports.append(report)
                if report.status not in ("more", "budget"):
                    break
    return reports
```

Use chain ID `56` for BSC or `1` for Ethereum. Supply a 20-byte hex address, an optional 32-byte topic zero and a conservative inclusive target selected by your application. Keep `first` fixed when reopening. Each chain, initial block and filter combination needs its own events database. Use `scan.events(first=...)` while the scanner is open to stream committed JSON objects in block and numeric log-index order. Use a separate downstream checkpoint for alerts.

| Status | What to do |
| --- | --- |
| `more` | One full slice committed. Schedule another if the work budget permits. |
| `done` | The cursor is past the target. Repeating that target needs no RPC calls. |
| `held` | No commit. Check `pool.nodes` for reasons. Wait at least `retry_in` seconds before retrying. A null delay means there is no scheduled recovery. |
| `budget` | No commit. The round or buffered-payload bound was reached. The same scanner reduces the next plan where possible. |
| `oversize` | A single-block slice exceeded the payload bound. Review the filter, storage budget or provider. Never skip that block. |

### Why retries are safe

- On first use per slice, each eligible node must pass `eth_chainId` and `eth_blockNumber`. A lagging head, transport problem, exhausted quota, bad envelope or invalid log causes failover at the same position. A healthy backup stays active. Cooling nodes receive no probes.
- A range error, HTTP 413 or oversized response shrinks the actual attempted span. Growth doubles on success until a limit is found, then searches between known sizes within the slice. Ambiguous `-32005` errors both cool and shrink. Explicit rate limits take priority. A rejected one-block request moves to another provider or holds.
- Request starts are spaced across the whole pool, by default one second apart. Strike `n` starts at 1. The base in seconds is `min(300, 2**n)`. The wait is `max(base, Retry-After) + uniform(0, base/4)`. HTTP dates and delay seconds are supported. Only validated log success resets strikes. Wrong chains and hard quota failures without a retry time are parked for operator review.
- `Cooldowns` optionally saves hashed origins, restart deadlines, reasons and strike counts in a dedicated SQLite database. In-process deadlines use monotonic time. Restarts need a reliable wall clock. Retain the database between runs. Without it, waits live only in the pool. Do not restart, rotate aliases or use another provider to evade a shared quota or an access restriction.
- Every request uses inclusive bounds. The next request starts at the last successful upper bound plus one. A validated empty list covers the requested blocks. The scanner checks response IDs, ranges, event identity, hashes, address, topics and removal state. It rejects duplicate keys, extra success-envelope fields, explicit partial results and inconsistent logs. The final SQLite transaction checks the old cursor, writes the new cursor and inserts the entire slice. An insert failure rolls back both. After an interruption, even a shorter retry fetches its prefix again.

### Bounds and estimates

`step` defaults to at most 512 blocks and 64 rounds. A round attempts one interval, at most once per endpoint, with up to two health calls per endpoint. The default transport caps each response at 4,000,000 bytes and uses a 6-second socket timeout. The default slice cap is 16,000,000 bytes of serialized event payload. Python objects and buffers add overhead. The default cooldown wait budget is zero. A positive budget allows limited waiting when all nodes are unavailable. Pacing, DNS, I/O and database time are separate. These bounds do not impose a hard wall-clock deadline.

Throughput is committed blocks divided by elapsed time for the current slice, including waits inside it. Remaining blocks equal `max(0, target - cursor + 1)`. ETA divides that count by the unrounded rate. Failure or zero elapsed time gives an unknown rate and, while work remains, an unknown ETA. A finished scan has zero ETA. The estimate excludes time between calls and future head growth.

## Limits of free RPC and production use

Free nodes can restrict history, block spans, log counts, bytes, bursts or daily volume. Providers use different error messages. This conservative client may reject harmless response extensions. No client can infer completeness from a plausible, silently shortened list alone. Health probes cannot prove canonical history. This example performs no cross-provider consensus, reorg rollback, whale classification or alert delivery.

For production, choose a chain-specific finality policy, retain block hashes for reorg detection and replay, reconcile critical results against independent history, and make downstream writes idempotent. Monitor lag, held slices, response sizes and quota usage. Coordinate quotas across workers. Use reliable historical infrastructure for sustained backfills. Stop on storage errors and inspect the durable state before resuming. Keep targets below `2**63 - 1` to leave space for the next cursor.

Only read-only JSON-RPC methods are used. The built-in HTTP transport has no sign-in, redirect following or credential handling. Use public origins with no secrets anywhere, including hostnames. Paths other than `/`, URL user information, queries and fragments are rejected. Plain HTTP is reserved for the IPv4 loopback fixture. No live endpoint was contacted in the offline demonstration.

## License

If this submission wins, the work is released under the MIT License.

Copyright (c) 2026 EVM Log Scanner contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Source and tests

### `rpc.py`

```python
"""Read-only JSON-RPC transport and a single-consumer endpoint pool."""

from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import http.client
import json
import math
import random
import re
import time
from urllib.parse import urlsplit


class Fault(Exception):
    """A provider failure. Only the category is exposed to the caller."""

    def __init__(self, kind, retry_after=0.0):
        super().__init__(kind)
        self.kind = kind
        self.retry_after = retry_after


class Unavailable(Exception):
    def __init__(self, retry_in):
        super().__init__("no eligible endpoint")
        self.retry_in = retry_in


def retry_seconds(header, wall=time.time):
    if not header:
        return 0.0
    header = header.strip()
    if re.fullmatch(r"[0-9]+", header):
        return float(header)
    try:
        when = parsedate_to_datetime(header)
        if not when.tzinfo:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, when.timestamp() - wall())
    except (ValueError, TypeError, OverflowError, OSError):
        pass
    return 0.0


def unique(pairs):
    """Duplicate JSON keys could hide errors or an incomplete result."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise Fault("malformed")
    return obj


def reject_constant(value):
    raise Fault("malformed")


def quantity(value):
    if not isinstance(value, str) or not re.fullmatch(r"0x(?:0|[1-9a-fA-F][0-9a-fA-F]{0,63})", value):
        raise Fault("malformed")
    return int(value, 16)


def classify(error):
    if not isinstance(error, dict) or type(error.get("code")) is not int:
        return "malformed"
    code, msg = error["code"], error.get("message")
    if not isinstance(msg, str):
        return "malformed"
    msg = msg.lower()
    if any(s in msg for s in ("quota", "credits exhausted", "payment required", "daily limit")):
        return "quota"
    if code in (429, -32016) or any(s in msg for s in (
        "rate limit", "rate-limit", "too many requests", "requests per second", "throttl",
        "request rate", "compute units per second"
    )):
        return "rate"
    if any(s in msg for s in (
        "block range", "too many results", "query returned more", "response size",
        "too many logs", "reduce the range", "range too large", "range limit",
        "range exceeds", "result set too large", "too many blocks", "log limit"
    )):
        return "range"
    # An ambiguous limit could also be a rate cap. Cool down AND shrink.
    return "limit" if code == -32005 else "rpc"


def origin(url):
    """Allow only bare HTTPS origins or the IPv4 loopback fixture."""
    if not isinstance(url, str) or not re.fullmatch(
        r"https?://[A-Za-z0-9.-]+(?::[0-9]{1,5})?/?", url
    ):
        raise ValueError("use a bare, credential-free RPC origin")
    u = urlsplit(url)
    if u.scheme == "http" and u.hostname != "127.0.0.1":
        raise ValueError("use HTTPS outside the loopback fixture")
    port = u.port if u.port is not None else (443 if u.scheme == "https" else 80)
    if not port or u.hostname.endswith("."):
        raise ValueError("invalid origin")
    return f"{u.scheme}://{u.hostname}:{port}"


class HTTP:
    def __init__(self, timeout=6.0, max_bytes=4_000_000):
        if (not math.isfinite(timeout) or timeout <= 0
                or type(max_bytes) is not int or not 0 < max_bytes < 2**31):
            raise ValueError("invalid HTTP limits")
        self.timeout, self.max_bytes = timeout, max_bytes
        self.serial = 0

    def __call__(self, url, method, params):
        if method not in ("eth_chainId", "eth_blockNumber", "eth_getLogs"):
            raise ValueError("unsupported method")
        u = urlsplit(origin(url))
        factory = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        conn = factory(u.hostname, u.port, timeout=self.timeout)
        self.serial += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self.serial, "method": method, "params": params})
        delay = 0.0
        try:
            conn.request("POST", "/", body, {"Content-Type": "application/json"})
            r = conn.getresponse()
            hints = r.headers.get_all("Retry-After", [])
            delay = max((retry_seconds(h) for h in hints), default=0.0)
            if r.status not in (200, 400):
                kind = {429: "rate", 402: "quota", 403: "quota", 413: "range"}.get(r.status, "http")
                raise Fault(kind, delay)
            if r.getheader("Content-Range") is not None:
                raise Fault("truncated", delay)
            expected = r.length
            raw = r.read(self.max_bytes + 1)
            if len(raw) > self.max_bytes:
                raise Fault("range", delay)
            if expected is not None and len(raw) != expected:
                raise Fault("truncated", delay)
            obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                             parse_constant=reject_constant, parse_float=reject_constant)
        except Fault as error:
            raise Fault(error.kind, delay) from None
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            raise Fault("transport", delay) from None
        finally:
            conn.close()
        if (not isinstance(obj, dict) or obj.get("jsonrpc") != "2.0"
                or type(obj.get("id")) is not int or obj["id"] != self.serial):
            raise Fault("envelope", delay)
        if "error" in obj:
            raise Fault(classify(obj["error"]), delay)
        # Reject extensions such as partial, truncated, or a continuation key.
        if r.status != 200 or set(obj) != {"id", "jsonrpc", "result"}:
            raise Fault("envelope", delay)
        return obj["result"]


@dataclass
class Node:
    url: str
    ready: float = 0.0
    strikes: int = 0
    head: int | None = None
    reason: str = ""


class Cooldowns:
    """Optional dedicated SQLite connection for restarts of a single worker."""

    def __init__(self, db, wall=time.time):
        self.db, self.wall = db, wall
        db.execute("""CREATE TABLE IF NOT EXISTS cooldowns
                      (origin_hash TEXT PRIMARY KEY, until_utc REAL, strikes INTEGER, reason TEXT)""")

    def load(self, node, clock):
        key = sha256(node.url.encode()).hexdigest()
        row = self.db.execute(
            "SELECT until_utc, strikes, reason FROM cooldowns WHERE origin_hash=?", (key,)
        ).fetchone()
        if row:
            until, node.strikes, node.reason = row
            remaining = max(0.0, until - self.wall())
            node.ready = clock() + remaining

    def save(self, node, now):
        key = sha256(node.url.encode()).hexdigest()
        with self.db:
            if node.strikes:
                until = self.wall() + max(0.0, node.ready - now)
                self.db.execute("INSERT OR REPLACE INTO cooldowns VALUES (?,?,?,?)",
                                (key, until, node.strikes, node.reason))
            else:
                self.db.execute("DELETE FROM cooldowns WHERE origin_hash=?", (key,))


class Pool:
    """Keep one pool alive across slices so cooldowns survive retries."""

    def __init__(self, urls, chain, *, request=None, clock=time.monotonic,
                 sleep=time.sleep, jitter=random.random, spacing=1.0, cooldowns=None):
        self.nodes = [Node(u) for u in dict.fromkeys(map(origin, urls))]
        if not self.nodes or type(chain) is not int or chain < 1:
            raise ValueError("need endpoints and a positive chain ID")
        if (not math.isfinite(spacing) or spacing < 0
                or (not spacing and any(n.url.startswith("https:") for n in self.nodes))):
            raise ValueError("invalid request spacing")
        self.chain, self.request = chain, request or HTTP()
        self.clock, self.sleep, self.jitter = clock, sleep, jitter
        self.spacing, self.next_call = spacing, clock()
        self.active = 0
        self.cooldowns = cooldowns
        if cooldowns is not None:
            for n in self.nodes:
                cooldowns.load(n, clock)

    def begin(self):
        for n in self.nodes:
            n.head = None

    def call(self, n, method, params):
        wait = self.next_call - self.clock()
        if wait > 0:
            self.sleep(wait)
        self.next_call = self.clock() + self.spacing
        return self.request(n.url, method, params)

    def pause(self, n, fault):
        n.head, n.reason = None, fault.kind
        n.strikes = min(n.strikes + 1, 9)
        base = min(300, 2 ** n.strikes)
        # Keep jitter even when Retry-After is longer than our local backoff.
        delay = max(fault.retry_after, base) + 0.25 * base * self.jitter()
        if fault.kind == "chain" or (fault.kind == "quota" and not fault.retry_after):
            delay = math.inf
        n.ready = self.clock() + delay
        if self.cooldowns is not None:
            self.cooldowns.save(n, self.clock())

    def fetch(self, first, last, query, validate):
        """Try each provider at most once for this exact interval."""
        count = len(self.nodes)
        for offset in range(count):
            i = (self.active + offset) % count
            n = self.nodes[i]
            if n.ready > self.clock():
                continue
            try:
                if n.head is None:
                    if quantity(self.call(n, "eth_chainId", [])) != self.chain:
                        raise Fault("chain")
                    n.head = quantity(self.call(n, "eth_blockNumber", []))
                if n.head < last:
                    raise Fault("lag")
                params = [dict(query, fromBlock=hex(first), toBlock=hex(last))]
                result = self.call(n, "eth_getLogs", params)
                validate(result, first, last, query)
            except Fault as f:
                if f.kind in ("range", "limit") and n.head is not None and first < last:
                    self.active = i
                    if f.retry_after or f.kind == "limit":
                        self.pause(n, f)
                    raise Fault("range") from None
                self.pause(n, f)
                continue
            self.active = i
            recovered = n.strikes > 0
            n.strikes, n.reason = 0, ""
            if recovered and self.cooldowns is not None:
                self.cooldowns.save(n, self.clock())
            return result
        raise Unavailable(max(0.0, min(n.ready for n in self.nodes) - self.clock()))
```

### `scanner.py`

```python
"""Scan one inclusive slice. Persist the logs and next block together."""

from dataclasses import dataclass
import json
import math
import re
import sqlite3

from rpc import Fault, Unavailable, quantity


def data(value, size=None):
    if not isinstance(value, str) or not re.fullmatch(r"0x(?:[a-fA-F0-9]{2})*", value):
        raise Fault("malformed")
    if size is not None and len(value) != 2 + 2 * size:
        raise Fault("malformed")
    return value.lower()


def validate(logs, first, last, query):
    if not isinstance(logs, list):
        raise Fault("malformed")
    seen, hashes = set(), {}
    for row in logs:
        if (not isinstance(row, dict) or row.get("removed") is not False
                or any(k in row for k in ("partial", "truncated", "error", "nextPage"))):
            raise Fault("malformed")
        block = quantity(row.get("blockNumber"))
        key = (block, quantity(row.get("logIndex")))
        block_hash = data(row.get("blockHash"), 32)
        if not first <= block <= last or key in seen or hashes.setdefault(block, block_hash) != block_hash:
            raise Fault("inconsistent")
        seen.add(key)
        quantity(row.get("transactionIndex"))
        data(row.get("transactionHash"), 32)
        data(row.get("data"))
        if data(row.get("address"), 20) != query["address"]:
            raise Fault("address")
        topics = row.get("topics")
        if not isinstance(topics, list) or len(topics) > 4:
            raise Fault("topics")
        normalized = [data(topic, 32) for topic in topics]
        if "topics" in query and normalized[:1] != query["topics"]:
            raise Fault("topics")


def integer(value, minimum=0):
    if type(value) is not int or not minimum <= value < 2**63:
        raise ValueError(f"expected an integer in [{minimum}, 2**63)")
    return value


@dataclass(frozen=True)
class Progress:
    status: str
    cursor: int
    committed: int
    remaining: int
    blocks_per_sec: float | None
    eta_seconds: float | None
    retry_in: float | None = None


class Scanner:
    """One database per chain, filter and start block. Cursor = first unseen block."""

    def __init__(self, pool, path, start, address, topic0=None, *, initial=64, maximum=1024):
        self.pool = pool
        self.width = integer(initial, 1)
        self.maximum = integer(maximum, self.width)
        self.slice_cap = None
        self.query = {"address": data(address, 20)}
        if topic0 is not None:
            self.query["topics"] = [data(topic0, 32)]
        scope = json.dumps([pool.chain, integer(start), self.query], sort_keys=True)
        self.db = sqlite3.connect(path)
        try:
            with self.db:
                self.db.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, scope TEXT, cursor INTEGER)")
                self.db.execute("CREATE TABLE IF NOT EXISTS logs (block INTEGER, idx TEXT, payload TEXT, PRIMARY KEY(block, idx))")
                self.db.execute("INSERT OR IGNORE INTO state VALUES (1, ?, ?)", (scope, start))
                if self.db.execute("SELECT scope FROM state WHERE id=1").fetchone()[0] != scope:
                    raise ValueError("different scan scope: use a separate database")
        except BaseException:
            self.db.close()
            raise

    @property
    def cursor(self):
        return self.db.execute("SELECT cursor FROM state WHERE id=1").fetchone()[0]

    def close(self):
        self.db.close()

    def events(self, first=0):
        """Stream stored logs in block and numeric log-index order."""
        sql = "SELECT payload FROM logs WHERE block >= ? ORDER BY block, idx"
        for (payload,) in self.db.execute(sql, (integer(first),)):
            yield json.loads(payload)

    def _commit(self, start, end, rows):
        """All RPC work is finished. Keep the SQLite write transaction short."""
        with self.db:
            changed = self.db.execute(
                "UPDATE state SET cursor=? WHERE id=1 AND cursor=?", (end, start)
            )
            if changed.rowcount != 1:
                raise RuntimeError("cursor changed while scanning")
            self.db.executemany("INSERT INTO logs VALUES (?, ?, ?)", rows)

    def step(self, target, *, max_blocks=512, max_rounds=64, wait_budget=0.0,
             max_payload_bytes=16_000_000):
        """Return after at most one slice. Retry a held slice with this same pool."""
        integer(target)
        if target == 2**63 - 1:
            raise ValueError("next cursor would overflow")
        integer(max_blocks, 1)
        integer(max_rounds, 1)
        integer(max_payload_bytes, 1)
        if not math.isfinite(wait_budget) or wait_budget < 0:
            raise ValueError("invalid wait budget")
        start = self.cursor
        if start > target:
            return Progress("done", start, 0, 0, None, 0.0)
        # The plan is fixed before I/O. Only a *later* step may lower its cap.
        size = min(max_blocks, self.slice_cap or max_blocks)
        end = min(target + 1, start + size)
        began = self.pool.clock()
        self.pool.begin()
        pos, rows, buffered = start, [], 0
        best, ceiling = 0, self.maximum
        for turn in range(1, max_rounds + 1):
            last = min(end, pos + self.width) - 1
            try:
                logs = self.pool.fetch(pos, last, self.query, validate)
            except Fault as f:
                if f.kind != "range":
                    raise
                # Do not repeat a known oversized request in this slice.
                failed = last - pos + 1
                ceiling = min(ceiling, failed - 1)
                if best >= failed:  # A denser region can invalidate an old success.
                    best = 0
                self.width = max(1, best, failed // 2)
                continue
            except Unavailable as exc:
                if exc.retry_in > wait_budget or turn == max_rounds:
                    if pos > start:
                        # A smaller future slice can fit a tight provider quota.
                        # Its prefix must be fetched again before any commit.
                        self.slice_cap = pos - start
                    retry = exc.retry_in if math.isfinite(exc.retry_in) else None
                    return Progress("held", start, 0, target + 1 - start, None, None, retry)
                self.pool.sleep(exc.retry_in)
                wait_budget -= exc.retry_in
                continue
            for log in logs:
                payload = json.dumps(log, ensure_ascii=True, allow_nan=False)
                buffered += len(payload)
                if buffered > max_payload_bytes:
                    if end - start == 1:
                        return Progress("oversize", start, 0, target + 1 - start, None, None)
                    break
                # Fixed-width hex keeps the SQLite text order numeric.
                idx = f"{quantity(log['logIndex']):064x}"
                rows.append((quantity(log["blockNumber"]), idx, payload))
            if buffered > max_payload_bytes:
                break
            best = max(best, last - pos + 1)
            pos = last + 1
            # Double until limited, then search between good and bad sizes.
            if ceiling == self.maximum:
                self.width = min(ceiling, self.width * 2)
            else:
                self.width = (best + ceiling + 1) // 2
            if pos == end:
                self._commit(start, end, rows)
                if self.slice_cap and turn * 3 <= max_rounds:
                    self.slice_cap = min(max_blocks, 2 * self.slice_cap)
                elapsed = self.pool.clock() - began
                rate = (end - start) / elapsed if elapsed > 0 else None
                left = target + 1 - end
                eta = 0.0 if not left else (left / rate if rate else None)
                return Progress("done" if not left else "more", end, end - start, left, rate, eta)
        # Keep the cursor and retry with a smaller plan where possible.
        self.slice_cap = max(1, (end - start) // 2)
        return Progress("budget", start, 0, target + 1 - start, None, None)
```

### `mock_rpc.py`

```python
"""Offline JSON-RPC fixture. Every server binds only to 127.0.0.1."""

from collections import defaultdict, deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
import json
from socketserver import TCPServer
from threading import Thread


ADDRESS = "0x" + "ab" * 20
TOPIC = "0x" + "31" * 32


def event(block):
    return {
        "address": ADDRESS, "topics": [TOPIC], "data": "0x01",
        "blockNumber": hex(block), "transactionIndex": "0x0",
        "blockHash": f"0x{block:064x}", "transactionHash": f"0x{block + 1:064x}",
        "logIndex": "0x0", "removed": False,
    }


class Clock:
    """Monotonic virtual seconds for deterministic schedules."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Fixture:
    def __init__(self, chain=56, head=1000, limit=1000, blocks=()):
        self.chain, self.head, self.limit = chain, head, limit
        self.rows = [event(b) for b in blocks]
        self.script = defaultdict(deque)
        self.calls, self.ranges = [], []

    def reply(self, req):
        method = req["method"]
        self.calls.append(method)
        if method == "eth_getLogs":
            filt = req["params"][0]
            lo, hi = int(filt["fromBlock"], 16), int(filt["toBlock"], 16)
            self.ranges.append((lo, hi))
        envelope = {"jsonrpc": "2.0", "id": req["id"]}
        if self.script[method]:
            code, headers, fields = self.script[method].popleft()
            return code, headers, fields if isinstance(fields, bytes) else envelope | fields
        if method == "eth_chainId":
            envelope["result"] = hex(self.chain)
        elif method == "eth_blockNumber":
            envelope["result"] = hex(self.head)
        elif method == "eth_getLogs":
            if hi - lo + 1 > self.limit:
                envelope["error"] = {"code": -32005, "message": "block range too large"}
            else:
                envelope["result"] = [
                    r for r in self.rows if lo <= int(r["blockNumber"], 16) <= hi
                    and r["address"] == filt["address"]
                    and r["topics"][:1] == filt.get("topics", r["topics"][:1])
                ]
        else:
            envelope["error"] = {"code": -32601, "message": "unknown method"}
        return 200, {}, envelope


@contextmanager
def serve(fixture):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            code, headers, obj = fixture.reply(req)
            raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            if "Content-Length" not in headers:
                self.send_header("Content-Length", str(len(raw)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            try:
                self.wfile.write(raw)
            except ConnectionError:
                pass  # A client may close immediately on an HTTP error.

    with TCPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            thread.join()
```

### `demo.py`

```python
"""Run two real loopback servers and replay a deterministic backlog."""

from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path

from mock_rpc import ADDRESS, TOPIC, Clock, Fixture, serve
from rpc import Pool
from scanner import Scanner


def run(cfg):
    t = Clock()
    a = Fixture(chain=cfg["chain"], head=cfg["target"], blocks=cfg["event_blocks"])
    b = Fixture(chain=cfg["chain"], head=cfg["target"], limit=cfg["backup_limit"],
                blocks=cfg["event_blocks"])
    a.script["eth_getLogs"].append((429, {"Retry-After": str(cfg["retry_after"])}, {}))
    with serve(a) as primary, serve(b) as backup:
        pool = Pool([primary, backup], cfg["chain"], clock=t, sleep=t.sleep, jitter=lambda: 0.5)
        with closing(Scanner(pool, ":memory:", cfg["start"], ADDRESS, TOPIC,
                             initial=cfg["initial_width"])) as scan:
            for _ in range(10):  # Cap even the demo driver.
                p = scan.step(cfg["target"], max_blocks=cfg["slice_blocks"])
                report = asdict(p)
                if p.blocks_per_sec is not None:
                    report["blocks_per_sec"] = round(p.blocks_per_sec, 3)
                print(json.dumps(report, allow_nan=False))
                if p.status != "more":
                    break
            hits = [r[0] for r in scan.db.execute("SELECT block FROM logs ORDER BY block")]
            print(json.dumps({"primary": a.ranges, "backup": b.ranges, "stored_blocks": hits}))


if __name__ == "__main__":
    run(json.loads(Path(__file__).with_name("example.json").read_text(encoding="utf-8")))
```

### `test_scanner.py`

```python
"""Regression tests. Sockets use IPv4 loopback only. No real waits for quotas."""

from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mock_rpc import ADDRESS, TOPIC, Clock, Fixture, event, serve
from rpc import Cooldowns, HTTP, Pool, origin, retry_seconds
from scanner import Scanner


GET = "eth_getLogs"
BUSY = (429, {}, {})
RANGE = {"error": {"code": -32005, "message": "block range too large"}}


class Offline(unittest.TestCase):
    def setUp(self):
        self.t = Clock()

    def start(self, fixture):
        return self.enterContext(serve(fixture))

    def pool(self, *urls, spacing=0, **options):
        return Pool(urls, 56, clock=self.t, sleep=self.t.sleep, jitter=lambda: 0.5,
                    spacing=spacing, **options)

    def scan(self, *fixtures, start=0, width=8, spacing=0, **options):
        pool = self.pool(*(self.start(f) for f in fixtures), spacing=spacing, **options)
        return self.enterContext(closing(Scanner(pool, ":memory:", start, ADDRESS, TOPIC,
                                                 initial=width)))

    def blocks(self, s):
        return [r[0] for r in s.db.execute("SELECT block FROM logs ORDER BY block")]


class Providers(Offline):
    def test_429_replays_same_range_then_stays_on_backup(self):
        a, b = Fixture(), Fixture(blocks=range(98, 110))
        a.script[GET].append((429, {"Retry-After": "17"}, {}))
        s = self.scan(a, b, start=98, width=2)
        self.assertEqual(s.step(109, max_blocks=10).cursor, 108)
        self.assertEqual(s.step(109).cursor, 110)
        self.assertEqual(a.calls, ["eth_chainId", "eth_blockNumber", GET])
        self.assertEqual(a.ranges, [(98, 99)])
        self.assertEqual(s.pool.nodes[0].ready, 17.25)
        covered = [i for lo, hi in b.ranges for i in range(lo, hi + 1)]
        self.assertEqual(covered, list(range(98, 110)))
        self.assertEqual(self.blocks(s), covered)

    def test_backoff_jitter_survives_healthy_probes_then_resets(self):
        a = Fixture()
        a.script[GET].extend([BUSY, BUSY, BUSY, (200, {}, {"result": []}), BUSY])
        s = self.scan(a)
        for wait in (2.25, 4.5, 9.0):
            self.assertEqual(s.step(0).retry_in, wait)
            before = list(a.calls)
            self.t.sleep(wait - 0.25)
            self.assertEqual(s.step(0).retry_in, 0.25)
            self.assertEqual(a.calls, before)
            self.t.sleep(0.25)
        self.assertEqual(s.step(0).status, "done")
        self.assertEqual(s.step(1).retry_in, 2.25)

    def test_health_request_can_also_be_throttled(self):
        a, b = Fixture(), Fixture()
        a.script["eth_chainId"].append((429, {"Retry-After": "600"}, {}))
        s = self.scan(a, b)
        self.assertEqual(s.step(3).cursor, 4)
        self.assertEqual(a.calls, ["eth_chainId"])
        self.assertEqual(s.pool.nodes[0].ready, 600.25)
        self.assertEqual(b.ranges, [(0, 3)])

    def test_no_more_attempts_means_no_pointless_sleep(self):
        a = Fixture()
        a.script[GET].append(BUSY)
        s = self.scan(a)
        self.assertEqual(s.step(0, max_rounds=1, wait_budget=9).retry_in, 2.25)
        self.assertEqual(self.t(), 0)
        self.assertEqual(s.step(0, wait_budget=2).status, "held")
        self.assertEqual(self.t(), 0)
        self.assertEqual(s.step(0, wait_budget=2.25).status, "done")
        self.assertEqual(self.t(), 2.25)

    def test_retry_after_date_and_invalid_values(self):
        date = "Thu, 01 Jan 1970 00:01:00 GMT"
        self.assertEqual(retry_seconds(date, wall=lambda: 12), 48)
        self.assertEqual(retry_seconds(date, wall=lambda: 70), 0)
        for raw in ("-2", "bad date", "", None):
            self.assertEqual(retry_seconds(raw), 0)

    def test_cooldown_survives_reopening_two_connections(self):
        folder = Path(self.enterContext(TemporaryDirectory(dir=".")))
        a = Fixture()
        url = self.start(a)
        a.script[GET].extend([(429, {"Retry-After": "17"}, {}), BUSY])
        for delay, expected, calls in [(0, 17.25, 3), (10, 7.25, 3), (7.25, 4.5, 6), (4.5, None, 9)]:
            self.t.sleep(delay)
            with closing(sqlite3.connect(folder / "limits.db")) as db:
                p = self.pool(url, cooldowns=Cooldowns(db, wall=self.t))
                with closing(Scanner(p, folder / "logs.db", 1, ADDRESS)) as s:
                    self.assertEqual(s.step(1).retry_in, expected)
                    self.assertEqual(len(a.calls), calls)
        self.assertEqual(s.pool.nodes[0].strikes, 0)

    def test_wrong_network_stale_head_and_quota(self):
        wrong, stale, empty, good = Fixture(chain=1), Fixture(head=3), Fixture(), Fixture()
        empty.script[GET].append((200, {}, {"error": {"code": -32005, "message": "quota exceeded"}}))
        s = self.scan(wrong, stale, empty, good)
        self.assertEqual(s.step(4).cursor, 5)
        self.assertEqual(wrong.calls, ["eth_chainId"])
        self.assertFalse(stale.ranges)
        self.assertEqual(empty.ranges, good.ranges)
        self.assertEqual([n.reason for n in s.pool.nodes], ["chain", "lag", "quota", ""])

    def test_no_eligible_provider_serializes_without_infinity(self):
        s = self.scan(Fixture(chain=1))
        result = s.step(0)
        self.assertEqual((result.status, result.cursor, result.retry_in), ("held", 0, None))
        json.dumps(asdict(result), allow_nan=False)

    def test_health_is_refreshed_each_slice(self):
        a = Fixture(head=2)
        s = self.scan(a)
        self.assertEqual(s.step(2).cursor, 3)
        self.assertEqual(s.step(3).status, "held")
        a.head = 3
        self.assertEqual(s.step(3, wait_budget=3).cursor, 4)
        self.assertEqual(a.calls.count("eth_blockNumber"), 3)

    def test_timeout_switches_provider(self):
        good = Fixture()
        s = self.scan(Fixture(), good)
        real = s.pool.request

        def timeout_first(url, method, params):
            if url == s.pool.nodes[0].url:
                with patch("http.client.HTTPConnection.request", side_effect=TimeoutError):
                    return real(url, method, params)
            return real(url, method, params)

        s.pool.request = timeout_first
        self.assertEqual(s.step(0).cursor, 1)
        self.assertEqual(s.pool.nodes[0].reason, "transport")
        self.assertEqual(good.ranges, [(0, 0)])

    def test_origin_policy_and_alias_deduplication(self):
        for value in ("http://rpc.example", "https://rpc.example/path", "https://rpc.example?q",
                      "https://rpc.example#f", "https://x@localhost", "https://rpc.example:0"):
            with self.assertRaises(ValueError):
                origin(value)
        with self.assertRaises(ValueError):
            self.pool("https://rpc.example")
        aliases = self.pool("https://RPC.example/", "https://rpc.example:443", spacing=1)
        self.assertEqual(len(aliases.nodes), 1)


class Adaptation(Offline):
    def test_shrink_at_same_start_and_grow_after_success(self):
        a = Fixture(limit=3, blocks=range(12))
        s = self.scan(a)
        self.assertEqual(s.step(11).cursor, 12)
        self.assertEqual(a.ranges[:4], [(0, 7), (0, 3), (0, 1), (2, 4)])
        self.assertEqual(self.blocks(s), list(range(12)))

    def test_413_shrinks_and_respects_retry_after(self):
        a = Fixture()
        a.script[GET].append((413, {"Retry-After": "5"}, {}))
        s = self.scan(a)
        self.assertEqual(s.step(7, wait_budget=5.25).cursor, 8)
        self.assertEqual(self.t(), 5.25)
        self.assertEqual(a.ranges[:2], [(0, 7), (0, 3)])

    def test_ambiguous_limit_pauses_and_shrinks(self):
        a = Fixture()
        a.script[GET].append((200, {}, {"error": {"code": -32005, "message": "limit exceeded"}}))
        s = self.scan(a)
        self.assertEqual(s.step(7).retry_in, 2.25)
        self.assertEqual(s.step(7, wait_budget=3).cursor, 8)
        self.assertEqual(a.ranges[:2], [(0, 7), (0, 3)])

    def test_400_rpc_limit_vs_rate(self):
        a, b = Fixture(), Fixture()
        a.script[GET].extend([(400, {}, RANGE), (400, {}, {"error": {
            "code": -32005, "message": "rate limit exceeded"}})])
        s = self.scan(a, b)
        self.assertEqual(s.step(7).cursor, 8)
        self.assertEqual(a.ranges, [(0, 7), (0, 3)])
        self.assertEqual(b.ranges[0], (0, 3))
        self.assertEqual(s.pool.nodes[0].reason, "rate")

    def test_single_block_limit_switches_or_holds(self):
        a, b = Fixture(limit=0), Fixture(blocks=[0])
        s = self.scan(a, b)
        self.assertEqual(s.step(0).cursor, 1)
        self.assertEqual(a.ranges, b.ranges)
        self.assertEqual(self.blocks(s), [0])
        s = self.scan(Fixture(limit=0))
        self.assertEqual(s.step(0).status, "held")
        self.assertEqual(s.cursor, 0)

    def test_local_body_cap_cannot_commit_oversized_log(self):
        s = self.scan(Fixture(blocks=[0]), request=HTTP(max_bytes=100))
        self.assertEqual(s.step(0).cursor, 0)
        self.assertFalse(self.blocks(s))

    def test_round_budget_halves_next_plan_never_commits_a_prefix(self):
        a = Fixture(limit=8, blocks=[0, 255, 256, 511])
        s = self.scan(a, width=64)
        p = s.step(511)
        self.assertEqual((p.status, p.committed, p.cursor), ("budget", 0, 0))
        self.assertEqual(len(a.ranges), 64)
        self.assertEqual(self.blocks(s), [])
        self.assertEqual(s.step(511).cursor, 256)
        self.assertEqual(s.step(511).status, "done")
        self.assertEqual(self.blocks(s), [0, 255, 256, 511])


class Durability(Offline):
    def test_after_a_late_429_the_smaller_slice_must_refetch_its_prefix(self):
        a = Fixture(blocks=[1, 2])
        a.script[GET].extend([(200, {}, {"result": [event(0)]}), BUSY])
        s = self.scan(a, width=2)
        self.assertEqual(s.step(5).cursor, 0)
        self.assertEqual(self.blocks(s), [])
        self.assertEqual(s.step(5, wait_budget=3).cursor, 2)
        self.assertEqual(a.ranges, [(0, 1), (2, 5), (0, 1)])
        self.assertEqual(self.blocks(s), [1])

    def test_payload_budget_never_saves_a_partial_slice(self):
        s = self.scan(Fixture(blocks=[0, 1]))
        one = len(json.dumps(event(0)))
        self.assertEqual(s.step(1, max_payload_bytes=one).status, "budget")
        self.assertEqual((s.cursor, list(s.events())), (0, []))
        self.assertEqual(s.step(1, max_payload_bytes=one).cursor, 1)
        self.assertEqual(s.step(1, max_payload_bytes=one - 1).status, "oversize")
        self.assertEqual((s.cursor, list(s.events())), (1, [event(0)]))

    def test_event_order_and_first_block_filter(self):
        a = Fixture()
        a.rows = [event(1) | {"logIndex": index} for index in ("0x10", "0x2")] + [event(0)]
        s = self.scan(a)
        self.assertEqual(s.step(1).status, "done")
        self.assertEqual([r["logIndex"] for r in s.events(1)], ["0x2", "0x10"])

    def test_incomplete_slice_does_not_survive_reopen_but_last_commit_does(self):
        path = Path(self.enterContext(TemporaryDirectory(dir="."))) / "logs.db"
        a = Fixture(blocks=range(6))
        pool = self.pool(self.start(a))
        with closing(Scanner(pool, path, 0, ADDRESS, initial=2, maximum=2)) as s:
            self.assertEqual(s.step(5, max_blocks=2).cursor, 2)
            a.script[GET].extend([(200, {}, {"result": [event(2), event(3)]}), BUSY])
            p = s.step(5)
            self.assertEqual((p.status, p.cursor, p.committed, p.remaining), ("held", 2, 0, 4))
            self.assertIsNone(p.blocks_per_sec)
            self.assertIsNone(p.eta_seconds)
        with closing(Scanner(pool, path, 0, ADDRESS)) as s:
            self.assertEqual(s.cursor, 2)
            self.assertEqual(self.blocks(s), [0, 1])
            self.assertEqual(s.step(5, wait_budget=3).cursor, 6)
            self.assertEqual(self.blocks(s), list(range(6)))
        for start, topic in ((1, None), (0, TOPIC)):
            with self.assertRaises(ValueError):
                Scanner(pool, path, start, ADDRESS, topic)

    def test_database_insert_failure_rolls_back_rows_and_cursor(self):
        s = self.scan(Fixture(blocks=range(3)))
        s.db.execute("""CREATE TRIGGER stop BEFORE INSERT ON logs WHEN new.block=1
                        BEGIN SELECT RAISE(ABORT, 'test abort'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            s.step(2)
        self.assertEqual((s.cursor, self.blocks(s)), (0, []))

    def test_stale_writer_cannot_rewind_a_completed_slice(self):
        s = self.scan(Fixture())
        s.step(4)
        with self.assertRaises(RuntimeError):
            s._commit(0, 1, [])
        self.assertEqual(s.cursor, 5)

    def test_malformed_or_incomplete_responses_never_advance(self):
        responses = [
            (200, {}, {"result": [], "partial": True}),
            (200, {}, {"result": [], "truncated": True}),
            (200, {}, {"result": [], "nextPage": 3}),
            (200, {}, {"result": [], "error": None}),
            (200, {}, {"result": [], "id": 9}),
            (200, {}, {"result": [], "jsonrpc": "1.0"}),
            (200, {}, {"result": None}),
            (200, {}, b'{"id":3,"jsonrpc":"2.0","result":null,"result":[]}'),
            (200, {}, b'{"id":3,"jsonrpc":"2.0","result":['),
            (200, {"Content-Length": "200"}, {"result": []}),
            (200, {"Content-Range": "bytes 0-2/8"}, {"result": []}),
            (206, {}, {"result": []}), (503, {}, {}), (302, {}, {}),
        ]
        a = Fixture()
        url = self.start(a)
        for reply in responses:
            with self.subTest(response=reply):
                a.script[GET].append(reply)
                with closing(Scanner(self.pool(url), ":memory:", 0, ADDRESS)) as s:
                    self.assertEqual(s.step(0).status, "held")
                    self.assertEqual((s.cursor, self.blocks(s)), (0, []))

    def test_bad_log_discards_entire_reply_and_replays_identical_bounds(self):
        row = event(0)
        bad = [[event(2)], [row, row], [None], [row, row | {
            "blockHash": "0x" + "ff" * 32, "logIndex": "0x1"}]]
        for changes in ({"removed": True}, {"blockNumber": "0x00"}, {"logIndex": None},
                        {"address": "0x" + "cd" * 20}, {"topics": []}, {"data": "0x0"},
                        {"transactionHash": "0x12"}, {"transactionIndex": True}):
            bad.append([row | changes])
        for rows in bad:
            with self.subTest(rows=rows):
                a, b = Fixture(), Fixture(blocks=[1])
                a.script[GET].append((200, {}, {"result": rows}))
                s = self.scan(a, b)
                self.assertEqual(s.step(1).cursor, 2)
                self.assertEqual(a.ranges, b.ranges)
                self.assertEqual(self.blocks(s), [1])


class ProgressMath(Offline):
    def test_bounded_slices_and_inclusive_eta_even_for_empty_logs(self):
        a = Fixture()
        s = self.scan(a, width=2, spacing=1)
        p = s.step(9, max_blocks=4)
        self.assertEqual(a.ranges, [(0, 1), (2, 3)])
        self.assertEqual((p.status, p.cursor, p.committed, p.remaining), ("more", 4, 4, 6))
        self.assertAlmostEqual(p.blocks_per_sec, 4 / 3)
        self.assertAlmostEqual(p.eta_seconds, 4.5)
        self.assertEqual(s.step(9, max_blocks=4).cursor, 8)
        p = s.step(9, max_blocks=4)
        self.assertEqual((p.status, p.cursor, p.committed, p.eta_seconds), ("done", 10, 2, 0))
        before = list(a.calls)
        self.assertEqual(s.step(9).committed, 0)
        self.assertEqual(a.calls, before)

    def test_cooldown_time_counts_but_failed_work_does_not(self):
        a = Fixture()
        a.script[GET].append((429, {"Retry-After": "10"}, {}))
        s = self.scan(a)
        p = s.step(11, max_blocks=4, wait_budget=11)
        self.assertAlmostEqual(p.blocks_per_sec, 4 / 10.25)
        self.assertAlmostEqual(p.eta_seconds, 20.5)

    def test_zero_elapsed_and_invalid_bounds(self):
        s = self.scan(Fixture())
        p = s.step(1, max_blocks=1)
        self.assertIsNone(p.blocks_per_sec)
        self.assertIsNone(p.eta_seconds)
        for target in (-1, 1.5, True, 2**63 - 1):
            with self.assertRaises(ValueError):
                s.step(target)
        for kw in ({"max_blocks": 0}, {"max_rounds": -1}, {"wait_budget": float("nan")}):
            with self.assertRaises(ValueError):
                s.step(2, **kw)


if __name__ == "__main__":
    unittest.main()
```
