from dataclasses import dataclass, field
import math
import random
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, Union, List, Set
from queue import PriorityQueue
from competitive_sudoku.sudoku import GameState, Move, SudokuBoard, TabooMove
import competitive_sudoku.sudokuai

class SudokuEvaluator(nn.Module):
    """Neural network for board evaluation"""
    def __init__(self, board_size=9):
        super().__init__()
        self.board_size = board_size
        
        # Enhanced input features
        input_channels = 3  # board state, row/col completion, block completion
        self.features = nn.Sequential(
            nn.Linear(board_size * board_size * input_channels, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()  # Output between -1 and 1
        )
        
    def forward(self, x):
        return self.features(x)

class MCTSNode:
    """Monte Carlo Tree Search node with neural network evaluation"""
    def __init__(self, game_state: GameState, parent=None, move=None):
        self.state = game_state
        self.parent = parent
        self.move = move
        self.children = []
        self.visits = 0
        self.value = 0.0
        self.untried_moves = None  # Lazy initialization
        
    def get_untried_moves(self) -> List[Move]:
        """Get legal moves not yet tried"""
        if self.untried_moves is None:
            N = self.state.board.N
            m = self.state.board.m
            n = self.state.board.n
            
            # Reuse A2's move generation logic
            assigned_by_row = [set() for _ in range(N)]
            assigned_by_col = [set() for _ in range(N)]
            assigned_by_block = [[set() for _ in range(m)] for _ in range(n)]
            
            for i in range(N):
                for j in range(N):
                    value = self.state.board.get((i, j))
                    if value != SudokuBoard.empty:
                        assigned_by_row[i].add(value)
                        assigned_by_col[j].add(value)
                        assigned_by_block[i//m][j//n].add(value)
            
            moves = []
            squares = self.state.player_squares()
            if squares is None:
                squares = [(i, j) for i in range(N) for j in range(N)]
            
            for i, j in squares:
                values = [v for v in range(1, N+1) 
                         if v not in assigned_by_row[i] 
                         and v not in assigned_by_col[j] 
                         and v not in assigned_by_block[i//m][j//n]
                         and TabooMove((i, j), v) not in self.state.taboo_moves]
                moves.extend([Move((i, j), v) for v in values])
            
            self.untried_moves = moves
        return self.untried_moves

    def select_child(self, exploration_weight=1.41):
        """Select best child using UCT formula"""
        return max(
            self.children,
            key=lambda c: (c.value / (c.visits + 1e-6) + 
                         exploration_weight * math.sqrt(math.log(self.visits + 1) / (c.visits + 1e-6)))
        )
        
    def exploration(self):
        """Explore the game state by trying an untried move"""
        # Get all untried moves for the current state
        moves = self.get_untried_moves()
        
        # If no moves are available, return None
        if not moves:
            print("No valid moves available for exploration.")
            return None
        
        # Randomly select one move from the list of untried moves
        move = random.choice(moves)
        moves.remove(move)
        
        # Create the next game state based on the selected move
        next_state = GameState(
            board=self.state.board.copy(), 
            taboo_moves=self.state.taboo_moves.copy(), 
            current_player=self.state.current_player
        )
        next_state.board.put(move.square, move.value)
        
        # Create a new child node for the explored state
        child = MCTSNode(next_state, parent=self, move=move)
        self.children.append(child)
        return child
        
    def update(self, result: float):
        """Update statistics"""
        self.visits += 1
        self.value += result

class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    """Hybrid agent combining A2's alpha-beta with MCTS+NN"""
    def __init__(self):
        super().__init__()
        self.evaluator = SudokuEvaluator()
        self.optimizer = optim.Adam(self.evaluator.parameters(), lr=0.001)
        
        # Strategy selection thresholds
        self.mcts_threshold = 0.7  # Use MCTS when board is less than 70% full
        self.ab_threshold = 0.3    # Use alpha-beta when less than 30% empty
        
    def compute_best_move(self, game_state: GameState) -> None:
        """Choose between MCTS and alpha-beta based on game state"""
        board_fullness = self.get_board_fullness(game_state)
        
        # Get all legal moves as fallback
        node = MCTSNode(game_state)
        legal_moves = node.get_untried_moves()
        
        if not legal_moves:
            return
        
        # Propose a safe move immediately
        self.propose_move(random.choice(legal_moves))
        
        try:
            if board_fullness < self.mcts_threshold:
                # Early/mid game: Use MCTS with neural network
                best_move = self.run_mcts(game_state)
            else:
                # Late game: Fallback to simple strategy 
                best_move = self.run_a2_strategy(game_state)
            
            if best_move:
                self.propose_move(best_move)
        except Exception:
            pass
        
    def run_mcts(self, game_state: GameState, iterations=50) -> Optional[Move]:
        """Run MCTS with neural network evaluation"""
        try:
            root = MCTSNode(game_state)
            
            if not root.get_untried_moves():
                return None
            
            for _ in range(iterations):
                node = root
                
                # Selection
                while node.children and not node.get_untried_moves():
                    node = node.select_child()
                    
                # Exploration
                if node.get_untried_moves():
                    node = node.exploration()
                    if not node:
                        continue
                        
                # Simulation/Evaluation
                value = self.evaluate_position(node.state)
                
                # Backpropagation
                while node:
                    node.update(value)
                    node = node.parent
                    
            # Choose move with most visits
            if root.children:
                best_child = max(root.children, key=lambda c: c.visits)
                return best_child.move
            
            return None
        except Exception:
            return None
        
    def run_a2_strategy(self, game_state: GameState) -> Optional[Move]:
        """Simplified late-game strategy"""
        try:
            node = MCTSNode(game_state)
            moves = node.get_untried_moves()
            
            if not moves:
                return None

            best_move = None
            best_score = float('-inf')
            
            for move in moves:
                i, j = move.square
                score = 0
                
                # Prefer corner and edge moves
                if (i == 0 or i == game_state.board.N - 1) and \
                   (j == 0 or j == game_state.board.N - 1):
                    score += 1
                
                if score > best_score:
                    best_score = score
                    best_move = move

            return best_move or moves[0]
        
        except Exception:
            return None
        
    def evaluate_position(self, game_state: GameState) -> float:
        """Evaluate board position using neural network"""
        try:
            features = self.extract_features(game_state)
            with torch.no_grad():
                value = self.evaluator(features)
            return value.item()
        except Exception:
            return 0.0
        
    def extract_features(self, game_state: GameState) -> torch.Tensor:
        """Extract features for neural network input"""
        N = game_state.board.N
        features = []
        
        # Board state
        for i in range(N):
            for j in range(N):
                value = game_state.board.get((i, j))
                features.append(1.0 if value != SudokuBoard.empty else 0.0)
                
        # Row/column completion
        for i in range(N):
            row_filled = sum(1 for j in range(N) 
                           if game_state.board.get((i, j)) != SudokuBoard.empty)
            col_filled = sum(1 for j in range(N) 
                           if game_state.board.get((j, i)) != SudokuBoard.empty)
            features.append(row_filled / N)
            features.append(col_filled / N)
            
        # Block completion
        m, n = game_state.board.m, game_state.board.n
        for block_i in range(m):
            for block_j in range(n):
                filled = sum(1 for i in range(block_i*m, (block_i+1)*m)
                           for j in range(block_j*n, (block_j+1)*n)
                           if game_state.board.get((i, j)) != SudokuBoard.empty)
                features.append(filled / (m * n))
                
        return torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        
    def get_board_fullness(self, game_state: GameState) -> float:
        """Calculate how full the board is"""
        N = game_state.board.N
        filled = sum(1 for i in range(N) for j in range(N) 
                    if game_state.board.get((i, j)) != SudokuBoard.empty)
        return filled / (N * N)
