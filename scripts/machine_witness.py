# SPDX-License-Identifier: Apache-2.0
"""Find the shortest observable counterexample; no teacher states in the output."""

from collections import deque


def witness(candidate, oracle):
    """Breadth first over reachable state pairs, with lexical tie-breaking."""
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
