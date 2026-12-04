"""Exercise navigation ownership and all-or-nothing writes in memory, never on a device.

Only an actual NavigationRun can supply intents. There is no SDK import, endpoint,
user-supplied write callback, or means of converting this lab into a live transport.
A successfully recorded neutral is not evidence of physical standstill.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
import math
from threading import RLock

from go2_navigation_run import NavigationRun
from motion_authority import MotionAuthority, MotionTicket


_OWNER = "navigation_lab"
_ZERO = (0.0, 0.0, 0.0)


def _name(value):
    return type(value) is str and bool(value.strip()) and len(value) <= 256 and value.isprintable()


@dataclass(frozen=True, eq=False)
class _RecordedConnection:
    robot_id: str
    session: str
    epoch: int


class _BatchDenied(Exception):
    pass


class RecordedMotionTransport:
    """Opaque per-connection identities and a synchronous, atomic local receipt log."""
    def __init__(self, bindings):
        if type(bindings) is not dict or not 1 <= len(bindings) <= 16:
            raise ValueError("Expected bindings for the simulated group")
        self._lock = RLock()
        self._connections = {}
        self._latest = {}
        self._journal = []
        self._attached = False
        self.reject_next = False
        for rid, value in bindings.items():
            if not _name(rid) or type(value) not in (tuple, list) or len(value) != 2:
                raise ValueError("Invalid simulated binding")
            self.replace(rid, *value)

    def connection_for(self, rid):
        with self._lock:
            return self._connections.get(rid)

    def disconnect(self, rid):
        with self._lock:
            if rid not in self._latest:
                raise KeyError(rid)
            self._connections.pop(rid, None)

    def replace(self, rid, session=None, epoch=None):
        """Re-use labels on request, but never re-use the connection identity."""
        with self._lock:
            previous = self._latest.get(rid)
            if previous is not None:
                session = previous.session if session is None else session
                epoch = previous.epoch if epoch is None else epoch
            if not _name(rid) or not _name(session) or type(epoch) is not int or epoch < 0:
                raise ValueError("Invalid simulated robot/session/epoch")
            conn = _RecordedConnection(rid, session, epoch)
            self._latest[rid] = self._connections[rid] = conn
            return conn

    def _commit(self, kind, at_ns, tickets, commands):
        """All checks precede the single append, including the last identity check."""
        with self._lock:
            if not tickets or tickets.keys() != commands.keys():
                raise _BatchDenied("incomplete_batch")
            if any(self._connections.get(rid) is not ticket.connection for rid,ticket in tickets.items()):
                raise _BatchDenied("transport_changed")
            if self.reject_next:
                self.reject_next = False
                raise _BatchDenied("mock_write_rejected")
            if any(type(v) not in (tuple, list) or len(v) != 3 or
                   not all(isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n)
                           for n in v) or (kind == "neutral" and any(v)) for v in commands.values()):
                raise _BatchDenied("invalid_commands")
            batch = {
                "at_ns": at_ns, "kind": kind,
                "commands": {rid: tuple(map(float, v)) for rid,v in commands.items()},
                "generations": {rid: ticket.generation for rid,ticket in tickets.items()},
            }
            self._journal.append(batch)
            return batch

    def _attach(self, tickets):
        # A second lab/ledger must never write through this same local sink.
        # Even a closed archive has a sealed history; a new trial needs a new sink.
        with self._lock:
            if self._attached:
                raise ValueError("Simulated transport already belongs to a lab")
            if self._latest.keys() != tickets.keys() or any(
                    self._connections.get(rid) is not t.connection for rid,t in tickets.items()):
                raise ValueError("Simulated connections changed during lab setup")
            self._attached = True


class NavigationDispatchLab:
    def __init__(self, run, transport, *, authority=None):
        if type(run) is not NavigationRun or type(transport) is not RecordedMotionTransport:
            raise TypeError("Expected NavigationRun and in-memory RecordedMotionTransport only")
        if authority is not None and type(authority) is not MotionAuthority:
            raise TypeError("Expected MotionAuthority")
        if run.phase != "planned" or set(run.sessions) != set(transport._latest):
            raise ValueError("Need a fresh plan bound to precisely this simulated fleet")
        self._run, self._transport = run, transport
        self._authority = MotionAuthority() if authority is None else authority
        self._lock = RLock()
        self._expected = {}
        for rid, session in run.sessions.items():
            conn = transport.connection_for(rid)
            if conn is None or conn.session != session:
                raise ValueError("Simulated session does not match the plan")
            # capture() may retire a binding on transport mismatch. Opening a
            # lab must NOT mutate an existing manual/emergency owner.
            self._expected[rid] = MotionTicket(rid, self._authority.status(rid).generation, conn)
        self._tickets = {}
        self._attempted = self._closed = False
        self._stamp = -1
        self._clock_offset_ns = self._previous_now = None
        self._anchor_error_ns = 0
        self._batches = []
        self._failures = []
        self._late_stops = []
        transport._attach(self._expected)

    def _accept_stamp(self, at_ns, *, terminal=None):
        if type(at_ns) is not int or not 0 <= at_ns < (1 << 63):
            raise ValueError("Expected a nonnegative integer reference timestamp")
        if self._closed:
            return False
        if terminal is not None and at_ns < self._stamp:
            # An active instance's stop is safety-relevant even if its UI
            # event sat in a queue. Never insert an older timestamp in history.
            self._late_stops.append({"kind":terminal,"requested_at_ns":at_ns,"at_ns":self._stamp})
            return True
        if terminal is None and at_ns <= self._stamp:
            return False
        self._stamp = at_ns
        return True

    def _coherent_time(self, now, at_ns):
        # Archive supervision may use times relative to a small private base.
        # Bind that offset once. Strictly advancing nanoseconds alone must
        # not allow callers to replay an old valid supervisor time/sample.
        if type(now) not in (float, int) or not 0 <= now <= (1 << 63) / 1e9:
            return False
        value = Fraction(now) * 1_000_000_000
        rounding = Fraction(math.ulp(now)) * 500_000_000 if type(now) is float else 0
        if self._clock_offset_ns is None:
            self._clock_offset_ns = at_ns - value
            self._anchor_error_ns = rounding
        elif (now <= self._previous_now or
              abs(value + self._clock_offset_ns - at_ns) > max(1, rounding + self._anchor_error_ns)):
            return False
        self._previous_now = now
        return True

    def _veto(self, at_ns, reason):
        self._failures.append({"at_ns":at_ns, "kind":"supervision", "reason":reason})
        step = self._run.stop(self._run.token, reason)
        self._retire(step.reason, at_ns)
        return step

    def _supervise(self, method, now, samples, current_map_key, at_ns):
        try:
            step = method(self._run.token, now, samples, current_map_key)
            return self._release_step(step, at_ns)
        except Exception:
            # A malformed adapter or unexpected supervisor exception must
            # never leave the preceding moving generation armed for a retry.
            self._veto(at_ns, "supervisor_error")
            raise

    def _submit(self, tickets, kind, commands, at_ns):
        owner = "stopping" if kind == "neutral" else _OWNER

        def record():
            # dispatch() holds the authority lock through this local append.
            if any(self._authority.status(rid).owner != owner for rid in tickets):
                raise _BatchDenied("owner_changed")
            self._batches.append(self._transport._commit(kind, at_ns, tickets, commands))

        try:
            accepted = self._authority.dispatch(tickets.values(), self._transport.connection_for,
                                                record, stopping=(kind == "neutral"))
            if not accepted:
                raise _BatchDenied("dispatch_fence_changed")
        except _BatchDenied as exc:
            self._failures.append({"at_ns":at_ns, "kind":kind, "reason":str(exc)})
            return False
        return True

    def _retire(self, reason, at_ns):
        tickets, self._tickets = self._tickets, {}
        if not tickets:
            return
        stops = self._authority.retire_owned(tickets, self._transport.connection_for, _OWNER, reason)
        if stops:
            try:
                pending = stops
                while pending:
                    if self._submit(pending, "neutral", dict.fromkeys(pending, _ZERO), at_ns):
                        break
                    # These gates failed before any local append. Only retry
                    # a strictly smaller set of still-owned ORIGINAL links.
                    # Never retry a rejected sink write or infer delivery.
                    if self._failures[-1]["reason"] not in {
                            "dispatch_fence_changed", "owner_changed", "transport_changed"}:
                        break
                    survivors = {rid:t for rid,t in pending.items()
                                 if self._authority.status(rid).owner == "stopping"
                                 and self._authority.matches(t, self._transport.connection_for(rid),
                                                             allow_stopping=True)}
                    if len(survivors) >= len(pending):
                        break
                    pending = survivors
            finally:
                for rid,ticket in stops.items():
                    # Release only the old generation even if the transport
                    # disappeared before neutral could be submitted.
                    self._authority.finish(ticket, ticket.connection, reason)

    def _release_step(self, step, at_ns):
        if step.phase == "running" and self._tickets:
            if self._submit(self._tickets, "motion", step.twists, at_ns):
                return step
            step = self._run.stop(self._run.token, self._failures[-1]["reason"])
        if step.phase != "running":
            self._retire(step.reason, at_ns)
        return step

    def confirm(self, now, samples, current_map_key, *, at_ns):
        with self._lock:
            if self._attempted or not self._accept_stamp(at_ns):
                return self._run._result()
            self._attempted = True
            if not self._coherent_time(now, at_ns):
                return self._veto(at_ns, "dispatch_clock_mismatch")
            if type(samples) is not dict:
                return self._veto(at_ns, "invalid_observations")
            for rid,ticket in self._expected.items():
                sample = samples.get(rid)
                if sample is not None and getattr(sample, "connection_epoch", None) != ticket.connection.epoch:
                    self._failures.append({"at_ns":at_ns, "kind":"claim", "reason":"session_changed", "robot":rid})
                    return self._run.stop(self._run.token, "session_changed")
            claimed = self._authority.claim(self._expected, self._transport.connection_for, _OWNER,
                                            allowed_owners={"idle"})
            if claimed is None:
                self._failures.append({"at_ns":at_ns, "kind":"claim", "reason":"claim_rejected"})
                return self._run.stop(self._run.token, "claim_rejected")
            self._tickets = claimed
            return self._supervise(self._run.confirm, now, samples, current_map_key, at_ns)

    def tick(self, now, samples, current_map_key, *, at_ns):
        with self._lock:
            if not self._attempted or not self._accept_stamp(at_ns):
                return self._run._result()
            if not self._coherent_time(now, at_ns):
                return self._veto(at_ns, "dispatch_clock_mismatch")
            if type(samples) is not dict:
                return self._veto(at_ns, "invalid_observations")
            return self._supervise(self._run.tick, now, samples, current_map_key, at_ns)

    def cancel(self, reason, *, at_ns):
        if not _name(reason):
            raise ValueError("Expected a stop reason")
        with self._lock:
            if not self._accept_stamp(at_ns, terminal="cancel"):
                return self._run._result()
            self._attempted = True
            step = self._run.stop(self._run.token, reason)
            self._retire(step.reason, self._stamp)
            return step

    def close(self, *, at_ns):
        with self._lock:
            if not self._accept_stamp(at_ns, terminal="close"):
                return
            self._attempted = self._closed = True
            step = self._run.stop(self._run.token, "archive_closed")
            self._retire(step.reason, self._stamp)

    def report(self):
        with self._lock:
            return {"mode":"dispatch_lab", "hardware_gate":"hard_disabled", "device_rpc_calls":0,
                    "physical_stop":"unconfirmed", "closed":self._closed,
                    "batches":deepcopy(self._batches), "failures":deepcopy(self._failures),
                    "late_stops":deepcopy(self._late_stops)}
