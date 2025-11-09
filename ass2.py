from collections import deque

def bfs_shortest_path(grid, start, goal):
    rows, cols = len(grid), len(grid[0])
    directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # Right, Down, Left, Up
    
    queue = deque()
    queue.append((start, [start]))  # Store current position and path taken to reach it
    
    visited = set()
    visited.add(start)
    
    while queue:
        (row, col), path = queue.popleft()
        
        if (row, col) == goal:
            return path  # Return shortest path when goal reached
        
        for dr, dc in directions:
            r, c = row + dr, col + dc
            # Check boundary, free cell, and not visited
            if 0 <= r < rows and 0 <= c < cols and grid[r][c] == 0 and (r, c) not in visited:
                visited.add((r, c))
                queue.append(((r, c), path + [(r, c)]))
    
    return None  # No path found


def print_maze_with_path(grid, path):
    display_grid = [['#' if cell == 1 else '.' for cell in row] for row in grid]
    for r, c in path:
        display_grid[r][c] = 'P'
    for row in display_grid:
        print(' '.join(row))


# Maze example: 0-free, 1-obstacle
maze = [
    [0, 0, 0, 1, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1],
    [0, 0, 0, 0, 0],
]

start_point = (0, 0)
goal_point = (4, 4)

result_path = bfs_shortest_path(maze, start_point, goal_point)

if result_path:
    print("Shortest path found:")
    print_maze_with_path(maze, result_path)
    print("Path steps:", result_path)
else:
    print("No path found.")
