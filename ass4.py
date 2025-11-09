import heapq

def a_star(grid, start, goal):
    """
    Uses A* algorithm to find the most cost-efficient path in a grid maze.
    grid: 2D list, 0=free space, 1=obstacle
    start: (row, col) tuple
    goal: (row, col) tuple
    """
    open_list = []                                # Priority queue for open nodes
    closed_set = set()                            # Set for visited nodes
    
    def heuristic(a, b):
        # Manhattan distance as heuristic
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    
    start_node = (start, 0, heuristic(start, goal), None)  # node: position, cost, est. total cost, parent
    heapq.heappush(open_list, (start_node[1] + start_node[2], start_node))
    
    came_from = {}                                # Map to reconstruct path
    
    while open_list:
        _, current = heapq.heappop(open_list)     # Get node with lowest estimated total cost
        
        current_pos = current[0]
        if current_pos in closed_set:
            continue
        closed_set.add(current_pos)
        
        if current_pos == goal:
            # Reconstruct path
            path = []
            while current:
                path.append(current[0])
                current = came_from.get(current[0])
            return path[::-1]
        
        # Explore neighbors
        for dr, dc in [(0,1),(1,0),(0,-1),(-1,0)]:  # four directions
            r, c = current_pos[0] + dr, current_pos[1] + dc
            if (0 <= r < len(grid) and 0 <= c < len(grid[0]) and grid[r][c] == 0):
                neighbor_pos = (r, c)
                tentative_g = current[1] + 1   # cost so far increases by 1
                est_total = tentative_g + heuristic(neighbor_pos, goal)
                neighbor_node = (neighbor_pos, tentative_g, heuristic(neighbor_pos, goal), current[0])
                if neighbor_pos not in closed_set:
                    heapq.heappush(open_list, (est_total, neighbor_node))
                    came_from[neighbor_pos] = current
    
    return None  # No path if search exhausted


def print_path(grid, path):
    # Function to print grid with path marked
    grid_copy = [['#' if cell else '.' for cell in row] for row in grid]
    for r, c in path:
        grid_copy[r][c] = 'P'
    for row in grid_copy:
        print(' '.join(row))


# Example maze grid
grid = [
    [0, 0, 0, 1, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1],
    [0, 0, 0, 0, 0]
]
start_position = (0, 0)
goal_position = (4, 4)

path = a_star(grid, start_position, goal_position)

if path:
    print("Path found:")
    print_path(grid, path)
    print("Path steps:", path)
else:
    print("Path not found.")
