"""Local dispatch fences. A token identifies an episode AND the exact transport.

These are software ownership checks, not acknowledgements of physical standstill.
No method in this module communicates with hardware.
"""
from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class MotionStatus:
    generation: int = 0
    owner: str = "idle"
    reason: str = ""


@dataclass(frozen=True, eq=False)
class MotionTicket:
    robot_id: str
    generation: int
    connection: object
    input_sequence: int | None = None


class MotionAuthority:
    def __init__(self):
        self._lock = RLock()
        self._states = {}
        self._sequences = {}
        self._intents = {}
        self._bindings = {}

    def status(self, rid):
        with self._lock:
            return self._states.get(rid, MotionStatus())

    def capture(self, rid, connection, *, joystick=False):
        with self._lock:
            state = self.status_for(rid, connection)
            seq = None
            if joystick:
                seq = self._sequences.get(rid, 0) + 1
                self._sequences[rid] = seq
            return MotionTicket(rid, state.generation, connection, seq)

    def sample(self, rid, connection, context):
        """Stamp a timer sample only under the original physical input's authority."""
        with self._lock:
            if context is not None and (rid not in context or not self.matches(context[rid], connection)):
                return None
            return self.capture(rid, connection, joystick=True)

    def status_for(self, rid, connection):
        with self._lock:
            if rid in self._bindings and self._bindings[rid] is not connection:
                self.transition(rid, connection, "idle", "连接已变化")
            return self.status(rid)

    def transition(self, rid, connection, owner, reason):
        with self._lock:
            state = MotionStatus(self.status(rid).generation + 1, owner, reason)
            self._states[rid] = state
            if owner != "idle":
                self._bindings[rid] = connection
            else:
                self._bindings.pop(rid, None)
            return MotionTicket(rid, state.generation, connection)

    def matches(self, ticket, connection, *, allow_stopping=False):
        with self._lock:
            state = self.status(ticket.robot_id)
            return (ticket.connection is not None and ticket.connection is connection
                    and ticket.generation == state.generation
                    and (allow_stopping or state.owner != "stopping")
                    and (ticket.input_sequence is None
                         or self._sequences.get(ticket.robot_id) == ticket.input_sequence))

    def note(self, ticket, connection, owner, reason):
        with self._lock:
            if self.matches(ticket, connection):
                self._states[ticket.robot_id] = MotionStatus(ticket.generation, owner, reason)
                if owner != "idle":
                    self._bindings[ticket.robot_id] = connection
                else:
                    self._bindings.pop(ticket.robot_id, None)

    def claim(self, expected, connection_for, owner, reason="", *, allowed_owners=None):
        """Claim the entire set or none; a concurrent stop wins over an older start."""
        with self._lock:
            if not expected or not all(self.matches(t, connection_for(rid)) for rid, t in expected.items()):
                return None
            if allowed_owners is not None and any(self.status(rid).owner not in allowed_owners for rid in expected):
                return None
            return {rid: self.transition(rid, t.connection, owner, reason)
                    for rid, t in expected.items()}

    def retire_owned(self, tickets, connection_for, owner, reason) -> dict[str, MotionTicket]:
        """Revoke still-owned members together; return local stop tickets for surviving links only.

        connection_for is a synchronous identity lookup, not transport I/O; a
        missing key/None means disconnected. No neutral is sent here. The caller
        must recheck each returned ticket against the current connection at write
        time, and must never interpret local retirement as physical standstill.
        """
        if not isinstance(tickets, dict) or not isinstance(owner, str) or owner in ("", "idle", "stopping"):
            return {}

        with self._lock:
            def owned(rid, ticket):
                state = self._states.get(rid)
                return (isinstance(rid, str) and isinstance(ticket, MotionTicket)
                        and rid == ticket.robot_id and ticket.connection is not None
                        and state is not None and state.owner == owner
                        and type(ticket.generation) is int and ticket.generation == state.generation
                        and self._bindings.get(rid) is ticket.connection
                        and (ticket.input_sequence is None or
                             (type(ticket.input_sequence) is int and
                              ticket.input_sequence == self._sequences.get(rid))))

            # Resolve the entire scope before committing. The lookup may
            # re-enter this RLock (e.g. during emergency invalidation), so
            # its answers are not authority: revalidate ownership afterward.
            scope = [(rid, t) for rid, t in tuple(tickets.items()) if owned(rid, t)]
            current = {}
            for rid, _ in scope:
                try:
                    current[rid] = connection_for(rid)
                except LookupError:
                    current[rid] = None

            stopping = {}
            for rid, ticket in scope:
                if not owned(rid, ticket):
                    continue
                if current[rid] is ticket.connection:
                    stopping[rid] = self.transition(rid, ticket.connection, "stopping", reason)
                else:
                    # Invalidate the OLD ticket even if its link is gone.
                    # Never make the replacement link a destination for a stop.
                    self.transition(rid, ticket.connection, "idle", reason)
            return stopping

    def dispatch(self, tickets, connection_for, emit, *, stopping=False, intent=None):
        """Sequence a *synchronous local* write with GUI-thread invalidation.

        Never hold this lock across a transport await. Already-submitted packets
        are not retractable; physical stop must still be handled by the device.
        """
        with self._lock:
            if intent is not None and self.intent(intent[0]) != intent[1]:
                return False
            if not tickets or not all(self.matches(t, connection_for(t.robot_id),
                                                   allow_stopping=stopping) for t in tickets):
                return False
            emit()
            return True

    def finish(self, ticket, connection, reason):
        with self._lock:
            if self.matches(ticket, connection, allow_stopping=True):
                self.transition(ticket.robot_id, connection, "idle", reason)

    def intent(self, key, *, revoke=False):
        """Scope-specific fence for cancel-before-start, even during telemetry setup."""
        with self._lock:
            n = self._intents.get(key, 0) + int(revoke)
            self._intents[key] = n
            return n
