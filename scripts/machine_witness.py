# SPDX-License-Identifier: Apache-2.0
"""Find the shortest observable counterexample; no teacher states in the output."""

from collections import deque


def witness(candidate, oracle):
    """Breadth first over reachable state pairs of any size, with lexical tie-breaking."""
    queue = deque([(0, 0, (), ())])
    visited = {(0, 0)}
    while queue:
        left, right, inputs, outputs = queue.popleft()
        for symbol in range(4):
            actual, a = candidate[symbol][left]
            expected, b = oracle[symbol][right]
            if actual != expected:
                return inputs + (symbol,), outputs + (expected,)
            if (a, b) not in visited:
                visited.add((a, b))
                queue.append((a, b, inputs + (symbol,), outputs + (expected,)))
    return None


def canonical_minimal(table):
    """Return a state-renaming invariant key, or None for redundant machines."""
    size = len(table[0])
    order = [0]
    ids = {0: 0}
    transitions = []
    for state in order:
        for column in table:
            bit, nxt = column[state]
            if nxt not in ids:
                ids[nxt] = len(order)
                order.append(nxt)
            transitions.append((bit, ids[nxt]))
    if len(ids) != size:
        return None
    groups = [0] * size
    while True:
        partition = {}
        refined = []
        for state in range(size):
            key = tuple((col[state][0], groups[col[state][1]]) for col in table)
            refined.append(partition.setdefault(key, len(partition)))
        if refined == groups:
            return tuple(transitions) if len(partition) == size else None
        groups = refined
