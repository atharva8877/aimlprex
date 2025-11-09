def tower_of_hanoi(n, source, auxiliary, target, moves=None):
    """
    Solve Tower of Hanoi problem for n disks.
    Print each move from source to target using auxiliary.
    """
    if moves is None:
        moves = []

    if n == 1:
        moves.append(f"Move disk 1 from {source} to {target}")
        return moves

    # Move top n-1 disks from source to auxiliary
    tower_of_hanoi(n-1, source, target, auxiliary, moves)
    moves.append(f"Move disk {n} from {source} to {target}")
    # Move n-1 disks from auxiliary to target
    tower_of_hanoi(n-1, auxiliary, source, target, moves)
    return moves


# Example: Solve for 3 disks
num_disks = 3
moves_list = tower_of_hanoi(num_disks, 'A', 'B', 'C')

print(f"Tower of Hanoi solution for {num_disks} disks:")
for move in moves_list:
    print(move)
