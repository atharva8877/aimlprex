def print_board(board):
    # Prints the current board state
    for row in board:
        print(" | ".join(row))
        print("-" * 9)


def is_winner(board, player):
    # Checks rows, columns, diagonals for win condition
    for i in range(3):
        if all(board[i][j] == player for j in range(3)) or all(board[j][i] == player for j in range(3)):
            return True
    if all(board[i][i] == player for i in range(3)) or all(board[i][2 - i] == player for i in range(3)):
        return True
    return False


def is_board_full(board):
    # Checks if no empty spaces remain
    return all(board[i][j] != ' ' for i in range(3) for j in range(3))


def get_valid_moves(board):
    # Returns list of empty cells to play
    return [(i, j) for i in range(3) for j in range(3) if board[i][j] == ' ']


def game():
    board = [[' ' for _ in range(3)] for _ in range(3)]
    current_player = 'X'

    while True:
        print_board(board)
        moves = get_valid_moves(board)
        if not moves:
            print("Game over! It's a draw.")
            break

        print(f"Player {current_player} turn. Enter row and column (0-2):")
        try:
            row, col = map(int, input().split())
        except:
            print("Invalid input. Enter two numbers separated by space.")
            continue

        if (row, col) not in moves:
            print("Invalid move. Try again.")
            continue

        board[row][col] = current_player

        if is_winner(board, current_player):
            print_board(board)
            print(f"Player {current_player} wins!")
            break

        if is_board_full(board):
            print_board(board)
            print("Game over! It's a draw.")
            break

        current_player = 'O' if current_player == 'X' else 'X'


# Start the Tic-Tac-Toe game
game()
