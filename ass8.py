from collections import deque

def water_jug_bfs(jug1_capacity, jug2_capacity, target):
    """
    Solve water jug problem using BFS.
    jug1_capacity: capacity of first jug
    jug2_capacity: capacity of second jug
    target: desired amount to measure
    Returns the sequence of steps to get the target amount.
    """
    visited = set()
    queue = deque()
    parent = {}

    # Initial state (0,0)
    start = (0, 0)
    queue.append(start)
    visited.add(start)
    parent[start] = None

    while queue:
        jug1, jug2 = current = queue.popleft()

        # Check if we've reached target in either jug
        if jug1 == target or jug2 == target:
            # Reconstruct path
            path = []
            while current is not None:
                path.append(current)
                current = parent[current]
            return path[::-1]

        # Generate all possible states from current
        states = set()

        # Fill jug1
        states.add((jug1_capacity, jug2))
        # Fill jug2
        states.add((jug1, jug2_capacity))
        # Empty jug1
        states.add((0, jug2))
        # Empty jug2
        states.add((jug1, 0))

        # Pour jug1 -> jug2
        pour_to_jug2 = min(jug1, jug2_capacity - jug2)
        states.add((jug1 - pour_to_jug2, jug2 + pour_to_jug2))

        # Pour jug2 -> jug1
        pour_to_jug1 = min(jug2, jug1_capacity - jug1)
        states.add((jug1 + pour_to_jug1, jug2 - pour_to_jug1))

        # Explore states not visited
        for state in states:
            if state not in visited:
                queue.append(state)
                visited.add(state)
                parent[state] = current

    return None  # No solution


def print_solution(path):
    print("Steps to reach target:")
    for i, state in enumerate(path):
        print(f"Step {i}: Jug1: {state[0]}, Jug2: {state[1]}")


# Example: jug1 capacity=4, jug2 capacity=3, target=2
capacity1 = 4
capacity2 = 3
target_amount = 2

solution_path = water_jug_bfs(capacity1, capacity2, target_amount)

if solution_path:
    print_solution(solution_path)
else:
    print("No solution found.")
