import math
import sys


class TicTacToeAI:
    """
    Unbeatable Tic-Tac-Toe AI using Minimax with Alpha-Beta Pruning.
    AI plays as 'X', Human plays as 'O'.
    """

    def __init__(self):
        self.board = [' ' for _ in range(9)]  # 1D board: index 0 to 8
        self.ai_symbol = 'X'
        self.human_symbol = 'O'
        self.current_winner = None

    # --- Board Display ---

    def print_board(self):
        """Print the current board state."""
        print("\n")
        for i in range(3):
            row = self.board[i * 3:(i + 1) * 3]
            print(" " + " | ".join(row))
            if i < 2:
                print("---+---+---")
        print("\n")

    # --- Game State Checks ---

    def empty_cells(self):
        """Return list of available move indices."""
        return [i for i, cell in enumerate(self.board) if cell == ' ']

    def is_board_full(self):
        """Check if the board is full."""
        return ' ' not in self.board

    def check_winner(self, symbol):
        """Check if the given symbol has won."""
        b = self.board
        winning_combinations = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
            [0, 4, 8], [2, 4, 6]  # Diagonals
        ]
        for combo in winning_combinations:
            if all(b[i] == symbol for i in combo):
                return True
        return False

    def evaluate(self):
        """Evaluate the board. Positive = AI wins, Negative = Human wins."""
        if self.check_winner(self.ai_symbol):
            return 10
        elif self.check_winner(self.human_symbol):
            return -10
        else:
            return 0

    # --- Minimax with Alpha-Beta Pruning ---

    def minimax(self, depth, is_maximizing, alpha=-math.inf, beta=math.inf):
        """
        Minimax algorithm with alpha-beta pruning.
        Returns: (score, best_move_index)
        """
        # Base case: check for terminal state
        score = self.evaluate()
        if score == 10:
            return score - depth, None  # Prefer shorter wins
        if score == -10:
            return score + depth, None  # Prefer longer losses (delay defeat)
        if self.is_board_full():
            return 0, None

        # Maximizing player = AI ('X')
        if is_maximizing:
            best_score = -math.inf
            best_move = None

            for move in self.empty_cells():
                self.board[move] = self.ai_symbol
                score, _ = self.minimax(depth + 1, False, alpha, beta)
                self.board[move] = ' '  # Undo move

                if score > best_score:
                    best_score = score
                    best_move = move

                # Pruning
                alpha = max(alpha, best_score)
                if alpha >= beta:
                    break

            return best_score, best_move

        # Minimizing player = Human ('O')
        else:
            best_score = math.inf
            best_move = None

            for move in self.empty_cells():
                self.board[move] = self.human_symbol
                score, _ = self.minimax(depth + 1, True, alpha, beta)
                self.board[move] = ' '  # Undo move

                if score < best_score:
                    best_score = score
                    best_move = move

                # Pruning
                beta = min(beta, best_score)
                if alpha >= beta:
                    break

            return best_score, best_move

    # --- AI Move ---

    def ai_move(self):
        """Make the AI's move."""
        if not self.empty_cells():
            return None

        _, move = self.minimax(0, True)
        if move is not None:
            self.board[move] = self.ai_symbol
            return move
        return None

    # --- Human Move ---

    def human_move(self):
        """Get and validate human move input."""
        while True:
            try:
                move = int(input("Enter your move (1-9): ")) - 1
                if move < 0 or move > 8:
                    print("Please enter a number between 1 and 9.")
                    continue
                if self.board[move] != ' ':
                    print("That cell is already taken! Choose another.")
                    continue
                self.board[move] = self.human_symbol
                return move
            except ValueError:
                print("Invalid input. Please enter a number (1-9).")

    # --- Game Loop ---

    def play(self):
        """Start the game."""
        print("\n" + "=" * 40)
        print("🎮 Tic-Tac-Toe AI (Unbeatable)")
        print("You are 'O'. AI is 'X'.")
        print("Enter numbers 1-9 corresponding to board positions:")
        print(" 1 | 2 | 3 ")
        print("---+---+---")
        print(" 4 | 5 | 6 ")
        print("---+---+---")
        print(" 7 | 8 | 9 ")
        print("=" * 40 + "\n")

        # Decide who goes first
        turn = input("Do you want to go first? (y/n): ").strip().lower()
        human_turn = turn == 'y'

        while True:
            self.print_board()

            if human_turn:
                print("Your turn (O):")
                self.human_move()
                if self.check_winner(self.human_symbol):
                    self.print_board()
                    print("🎉 Congratulations! You won!")
                    break
                human_turn = False
            else:
                print("AI is thinking (X)...")
                self.ai_move()
                if self.check_winner(self.ai_symbol):
                    self.print_board()
                    print("🤖 AI wins! Better luck next time.")
                    break
                human_turn = True

            if self.is_board_full():
                self.print_board()
                print("🤝 It's a draw!")
                break


# --- Run the Game ---
if __name__ == "__main__":
    game = TicTacToeAI()
    game.play()