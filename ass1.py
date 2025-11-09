import heapq

class Node:
    def __init__(self, position, parent=None):
        self.position = position  # Current cell in grid
        self.parent = parent      # Previous node for path tracing
        self.g = 0                # Cost from start to this node
        self.h = 0                # Heuristic estimate to goal
        self.f = 0                # Total cost (g + h)

    def __lt__(self, other):
        return self.f < other.f   # Compares nodes by total cost for priority queue


def heuristic(a, b):
    # Manhattan distance used as heuristic
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(grid, start, goal):
    open_list = []      # Priority queue of nodes to explore
    closed_set = set()  # Set of visited nodes

    start_node = Node(start)
    goal_node = Node(goal)

    heapq.heappush(open_list, start_node)  # Add start node to open list

    while open_list:
        current_node = heapq.heappop(open_list)  # Node with lowest f cost
        closed_set.add(current_node.position)    # Mark node as visited

        if current_node.position == goal_node.position:
            # Goal reached: reconstruct path by following parents
            path = []
            node = current_node
            while node:
                path.append(node.position)
                node = node.parent
            return path[::-1]  # Return reversed path

        # Explore neighbors (up, down, left, right)
        row, col = current_node.position
        neighbors = [(row-1, col), (row+1, col), (row, col-1), (row, col+1)]

        for neighbor_pos in neighbors:
            r, c = neighbor_pos
            # Check valid cell, free space, and not visited
            if (0 <= r < len(grid) and 0 <= c < len(grid[0]) and
                grid[r][c] == 0 and neighbor_pos not in closed_set):

                neighbor_node = Node(neighbor_pos, current_node)
                neighbor_node.g = current_node.g + 1            # Increment cost by 1 step
                neighbor_node.h = heuristic(neighbor_pos, goal_node.position)  # Estimate to goal
                neighbor_node.f = neighbor_node.g + neighbor_node.h             # Total cost

                # Skip if a better node with same position already in open list
                if any(open_node.position == neighbor_pos and open_node.f <= neighbor_node.f for open_node in open_list):
                    continue

                heapq.heappush(open_list, neighbor_node)  # Add neighbor to open list

    return None  # Return None if no path found


def print_grid_path(grid, path):
    # Print grid showing obstacles (#), free spaces (.), and path (P)
    grid_path = [['#' if cell == 1 else '.' for cell in row] for row in grid]

    for r, c in path:
        grid_path[r][c] = 'P'  # Mark path cells

    for row in grid_path:
        print(' '.join(row))


# Example grid: 0-free, 1-obstacle
grid_example = [
    [0, 0, 0, 0, 1, 0],
    [1, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0],
]

start_pos = (0, 0)  # Start at top-left corner
goal_pos = (4, 5)   # Goal at bottom-right corner

path_result = astar(grid_example, start_pos, goal_pos)  # Run A* search

if path_result:
    print("Path found:")
    print_grid_path(grid_example, path_result)  # Display grid with path
    print("Path steps:", path_result)  # Show list of path coordinates
else:
    print("No path found.")
