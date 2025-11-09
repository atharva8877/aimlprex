def dfs_traversal(graph, start, visited=None, traversal_order=None):
    # Recursive DFS to explore all paths from start
    if visited is None:
        visited = set()
    if traversal_order is None:
        traversal_order = []
    
    visited.add(start)            # Mark current node visited
    traversal_order.append(start) # Log traversal order
    
    # Recur for all unvisited neighbors
    for neighbor in graph.get(start, []):
        if neighbor not in visited:
            dfs_traversal(graph, neighbor, visited, traversal_order)
    
    return traversal_order

def print_traversal(order):
    print("DFS Traversal Order:")
    for node in order:
        print(node, end=" -> ")
    print("End")

# Sample game map represented as adjacency list (graph)
game_map = {
    'A': ['B', 'C'],
    'B': ['D', 'E'],
    'C': ['F'],
    'D': [],
    'E': ['F'],
    'F': []
}

start_node = 'A'

traversal = dfs_traversal(game_map, start_node)
print_traversal(traversal)
