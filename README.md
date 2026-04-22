# Competitive Sudoku AI

Two AI agents for the competitive Sudoku game framework, each using a different search strategy.

## Game Overview

Competitive Sudoku is a two-player variant where players take turns placing numbers on a shared board. Each valid move (filling a cell with a number consistent with Sudoku rules) scores points based on how many rows, columns, and 3×3 blocks it completes. The player with the higher score when the board is full wins.

Both agents plug into the `competitive_sudoku` framework and inherit from `SudokuAI`.

---

## Part 1 — Alpha-Beta Minimax with Barrier Strategy

**File:** [part 1/sudokuai.py](part%201/sudokuai.py)

A classical game-tree search agent using minimax with alpha-beta pruning, augmented with domain-specific heuristics for the Sudoku board structure.

### How it works

**Move scoring and prioritization**
Moves are ranked by a parity heuristic: squares that leave an *odd* number of blanks in their row, column, or block are deprioritised because the opponent can exploit the remaining cells. Corner and edge intersections are given bonus priority. A priority queue selects the top candidate moves before building the search tree.

**Barrier detection**
The agent identifies *barrier squares* — cells on the diagonal boundary between the two players' allowed regions. Occupying a barrier square blocks the opponent from expanding into new territory, so these moves receive a scoring penalty on the opponent's side and a bonus on the agent's side. The logic handles both "attacking from top" and "attacking from bottom" orientations.

**Halting moves**
Certain moves create *cascading fills* that force the opponent into a specific response. These are flagged as halting moves and searched with higher priority.

**Alpha-beta tree**
The tree alternates between `MaxNode` (agent's turn, maximises score) and `MinNode` (opponent's turn, minimises score). Scoring is exponential: completing a row/column/block of length *n* scores `2^n - 1`, making completions disproportionately valuable. Pruning removes branches that cannot affect the final decision.

---

## Part 2 — MCTS with Neural Network Evaluation

**File:** [part 2/sudokuai.py](part%202/sudokuai.py)

A hybrid agent combining Monte Carlo Tree Search (MCTS) with a small feedforward neural network to evaluate board positions, with an automatic strategy switch in the late game.

### How it works

**Neural network evaluator**
A three-layer feedforward network (256 → 128 → 64 hidden units, ReLU activations) takes 108 input features extracted from the board:
- 81 binary occupancy values (which cells are filled)
- 18 row/column completion rates
- 9 block completion rates

It outputs a single value in `[-1, 1]` representing the estimated advantage for the current player.

**MCTS with UCT**
The agent builds a search tree using the UCT (Upper Confidence bounds applied to Trees) formula to balance exploiting known good moves with exploring untried ones. Instead of random rollouts, each new leaf node is evaluated directly by the neural network, making the search more directed. The move visited most often by the root node is returned.

**Adaptive strategy**
- **Early/mid-game (board < 70% full):** MCTS + neural network evaluation.
- **Late-game (board ≥ 70% full):** Switches to a fast heuristic that prefers corner and edge intersections, where the search space is small enough that MCTS overhead is unnecessary.

A legal fallback move is always computed at the start of each turn so the agent never times out without proposing a move.

### Highlights
- Probabilistic search that improves with available time
- Neural network replaces random rollouts for more accurate evaluation
- Automatic mid-game / late-game strategy switch
- Requires PyTorch

---

## Comparison

| | Part 1 | Part 2 |
|---|---|---|
| **Algorithm** | Alpha-Beta Minimax | MCTS + Neural Network |
| **Move evaluation** | Heuristic (parity, barriers, exponential scoring) | Neural network (`[-1, 1]` value) |
| **Search style** | Deterministic depth-limited tree | Probabilistic iterative simulation |
| **Late-game adaptation** | None (uniform search) | Switches to fast heuristic at 70% fullness |
| **Special features** | Barrier detection, halting moves | UCT exploration, feature extraction |
| **Dependencies** | `competitive_sudoku` only | `competitive_sudoku`, PyTorch |

---

## Requirements

Both parts require the `competitive_sudoku` framework to be installed or on the Python path. Part 2 requires:

```
torch
```

---

## Running the agents

Refer to the `competitive_sudoku` framework documentation for how to run matches. The agents are drop-in replacements — point the framework at the relevant `sudokuai.py` file for each part.
