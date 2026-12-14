"""Explicit-state checks for the bounded request/acknowledgement protocol."""

from collections import deque
from typing import Callable, Dict, List, NamedTuple, Optional, Set, Tuple


IDLE = "idle"
WAITING = "waiting"
DONE_OK = "done_ok"
DONE_TO = "done_to"
TIMEOUT = 3


class State(NamedTuple):
    client: str
    chan_req: bool
    chan_ack: bool
    timer: int


Input = Tuple[bool, bool]
Edge = Tuple[Input, State]
Graph = Dict[State, List[Edge]]
Path = List[Edge]

INITIAL = State(IDLE, False, False, 0)


def step(state: State, send: bool, lose: bool) -> State:
    """Apply one synchronous transition using the two external inputs."""
    if state.client == IDLE:
        client = WAITING if send else IDLE
    elif state.client == WAITING:
        if state.chan_ack:
            client = DONE_OK
        elif state.timer == TIMEOUT:
            client = DONE_TO
        else:
            client = WAITING
    else:
        client = IDLE

    chan_req = state.client == IDLE and send
    chan_ack = state.chan_req and not lose

    if state.client == WAITING and not state.chan_ack:
        timer = min(state.timer + 1, TIMEOUT)
    elif state.client == WAITING:
        timer = state.timer
    else:
        timer = 0

    return State(client, chan_req, chan_ack, timer)


def build_graph() -> Graph:
    graph: Graph = {}
    seen = {INITIAL}
    pending = deque([INITIAL])
    inputs = [(send, lose) for send in (False, True) for lose in (False, True)]

    while pending:
        current = pending.popleft()
        edges = [(input_pair, step(current, *input_pair)) for input_pair in inputs]
        graph[current] = edges
        for _, successor in edges:
            if successor not in seen:
                seen.add(successor)
                pending.append(successor)

    return graph


def shortest_path(
    graph: Graph,
    start: State,
    goal: Callable[[State], bool],
    allowed: Optional[Set[State]] = None,
) -> Optional[Path]:
    previous: Dict[State, Optional[Tuple[State, Input]]] = {start: None}
    queue = deque([start])
    found: Optional[State] = None

    while queue:
        current = queue.popleft()
        if goal(current):
            found = current
            break
        for input_pair, successor in graph[current]:
            if allowed is not None and successor not in allowed:
                continue
            if successor not in previous:
                previous[successor] = (current, input_pair)
                queue.append(successor)

    if found is None:
        return None

    path: Path = []
    current = found
    while previous[current] is not None:
        predecessor, input_pair = previous[current]
        path.append((input_pair, current))
        current = predecessor
    path.reverse()
    return path


def cycle_from(graph: Graph, start: State, allowed: Set[State]) -> Optional[Path]:
    for input_pair, successor in graph[start]:
        if successor not in allowed:
            continue
        if successor == start:
            return [(input_pair, start)]
        tail = shortest_path(graph, successor, lambda state: state == start, allowed)
        if tail is not None:
            return [(input_pair, successor)] + tail
    return None


def find_lasso(
    graph: Graph,
    triggers: Set[State],
    forbidden: Set[State],
) -> Optional[Tuple[State, Path, Path, Path]]:
    allowed = set(graph) - forbidden
    best: Optional[Tuple[int, State, Path, Path, Path]] = None

    for trigger in sorted(triggers):
        prefix = shortest_path(graph, INITIAL, lambda state: state == trigger)
        if prefix is None:
            continue
        for cycle_start in sorted(allowed):
            middle = shortest_path(
                graph, trigger, lambda state: state == cycle_start, allowed
            )
            if middle is None:
                continue
            cycle = cycle_from(graph, cycle_start, allowed)
            if cycle is None:
                continue
            length = len(prefix) + len(middle) + len(cycle)
            if best is None or length < best[0]:
                best = (length, trigger, prefix, middle, cycle)

    if best is None:
        return None
    _, trigger, prefix, middle, cycle = best
    return trigger, prefix, middle, cycle


def state_text(state: State) -> str:
    return "client={} req={} ack={} timer={}".format(
        state.client,
        str(state.chan_req).upper(),
        str(state.chan_ack).upper(),
        state.timer,
    )


def print_path(path: Path, loop_start: Optional[State] = None) -> None:
    for input_pair, state in path:
        print(
            "  Input send={} lose={}".format(
                str(input_pair[0]).upper(), str(input_pair[1]).upper()
            )
        )
        marker = "  <loop starts>" if state == loop_start else ""
        print("  -> {}".format(state_text(state)) + marker)


def main() -> int:
    graph = build_graph()
    states = set(graph)
    checks = [
        ("S1 ACK only at timer 1", lambda s: not s.chan_ack or s.timer == 1),
        ("S2 ACK only while waiting", lambda s: not s.chan_ack or s.client == WAITING),
        ("S3 timeout only at T", lambda s: s.client != DONE_TO or s.timer == TIMEOUT),
    ]
    results: Dict[str, bool] = {}

    for name, predicate in checks:
        violation = next(
            (state for state in sorted(states) if not predicate(state)), None
        )
        results[name] = violation is None
        if violation is None:
            print("PASS {}".format(name))
        else:
            path = shortest_path(graph, INITIAL, lambda state: state == violation)
            print("FAIL {}\n{}".format(name, state_text(violation)))
            if path:
                print_path(path)

    waiting_states = {state for state in states if state.client == WAITING}
    terminal_states = {state for state in states if state.client in (DONE_OK, DONE_TO)}

    l1_lasso = find_lasso(graph, waiting_states, terminal_states)
    results["L1 eventual completion"] = l1_lasso is None
    if l1_lasso is None:
        print("PASS L1: every waiting path eventually reaches done_ok or done_to")
    else:
        _, prefix, middle, cycle = l1_lasso
        print("FAIL L1: non-terminating waiting lasso")
        print_path(prefix + middle + cycle)

    results["C1 CTL response"] = l1_lasso is None
    if l1_lasso is None:
        print("PASS C1 AG(waiting -> AF(done_ok or done_to))")
    else:
        print("FAIL C1 AG(waiting -> AF(done_ok or done_to))")

    l2_lasso = find_lasso(graph, waiting_states, {state for state in states if state.client == DONE_OK})
    results["L2 eventual success"] = l2_lasso is None
    if l2_lasso is None:
        print("PASS L2: every waiting path eventually reaches done_ok")
    else:
        _, prefix, middle, cycle = l2_lasso
        print("EXPECTED FAIL L2: an execution can lose every ACK")
        print("  prefix to a waiting request from initial:")
        print("  -> {}".format(state_text(INITIAL)))
        print_path(prefix)
        print("  continuation to a cycle without success:")
        if middle:
            print_path(middle)
        cycle_start = middle[-1][1] if middle else prefix[-1][1]
        print("  <loop starts at {}>".format(state_text(cycle_start)))
        print_path(cycle)

    c2_path = shortest_path(
        graph, INITIAL, lambda state: state.client == DONE_OK
    )
    results["C2 success is reachable"] = c2_path is not None
    if c2_path is None:
        print("FAIL C2 EF(client=done_ok): no witness")
    else:
        print("PASS C2 EF(client=done_ok): shortest witness")
        print("  -> {}".format(state_text(INITIAL)))
        print_path(c2_path)

    p6_targets = {
        state for state in states if state.client == DONE_OK and state.timer == TIMEOUT
    }
    results["P6 success at timeout threshold"] = not p6_targets
    print(
        "EXPECTED FALSE P6 EF(done_ok & timer=T): {} reachable target states".format(
            len(p6_targets)
        )
    )
    success_timer_invariant = all(
        state.client != DONE_OK or state.timer == 1 for state in states
    )
    print(
        "  invariant client=done_ok -> timer=1: {}".format(
            "PASS" if success_timer_invariant else "FAIL"
        )
    )

    expected = {
        "S1 ACK only at timer 1": True,
        "S2 ACK only while waiting": True,
        "S3 timeout only at T": True,
        "L1 eventual completion": True,
        "L2 eventual success": False,
        "C1 CTL response": True,
        "C2 success is reachable": True,
        "P6 success at timeout threshold": True,
    }
    print(
        "Explored {} reachable states and {} input transitions.".format(
            len(states), sum(len(edges) for edges in graph.values())
        )
    )
    return 0 if results == expected and success_timer_invariant else 1


if __name__ == "__main__":
    raise SystemExit(main())
