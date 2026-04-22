#  (C) Copyright Wieger Wesselink 2021. Distributed under the GPL-3.0-or-later
#  Software License, (See accompanying file LICENSE or copy at
#  https://www.gnu.org/licenses/gpl-3.0.txt)

from dataclasses import dataclass, field
import math
import random
from queue import PriorityQueue
from typing import Optional, Union
from competitive_sudoku.sudoku import GameState, Move, SudokuBoard, TabooMove
import competitive_sudoku.sudokuai


@dataclass(order=True)
class PItem:
    priority: int
    item: tuple[int, int] = field(compare=False)


class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    """
    Sudoku AI that computes a move for a given sudoku configuration.
    """

    def __init__(self):
        """
        Evaluate the game state. Higher values are better for the player (us).
        """
        super().__init__()

    def compute_best_move(self, game_state: GameState) -> None:

        N = game_state.board.N
        m = game_state.board.m
        n = game_state.board.n

        assigned_by_row = [set() for _ in range(N)]
        assigned_by_col = [set() for _ in range(N)]
        assigned_by_block = [[set() for _ in range(m)] for _ in range(n)]

        for i in range(N):
            for j in range(N):
                value = game_state.board.get((i, j))
                if value != SudokuBoard.empty:
                    assigned_by_row[i].add(value)
                    assigned_by_col[j].add(value)
                    assigned_by_block[i//m][j//n].add(value)

        # prefer cells with odd number of blanks
        odd_by_row = [0 for _ in range(N)]
        odd_by_col = [0 for _ in range(N)]
        odd_by_block = [[0 for _ in range(m)] for _ in range(n)]
        for i in range(N):
            for j in range(N):
                if game_state.board.get((i, j)) == SudokuBoard.empty:
                    odd_by_row[i] = 1 - odd_by_row[i]
                    odd_by_col[j] = 1 - odd_by_col[j]
                    odd_by_block[i//m][j//n] = 1 - odd_by_block[i//m][j//n]

        all_squares = game_state.player_squares()
        random.shuffle(all_squares)
        root_squares = []
        p_queue = PriorityQueue()
        barriers = set()

        from_top : Optional[bool] = None
        our_squares = None
        their_squares = None
        if game_state.current_player == 1 and game_state.allowed_squares1 is not None and len(game_state.allowed_squares1) > 0:
            from_top = game_state.allowed_squares1[0][0] == 0
            our_squares = set(game_state.allowed_squares1)
            their_squares = set(game_state.allowed_squares2)
        elif game_state.current_player == 2 and game_state.allowed_squares2 is not None and len(game_state.allowed_squares2) > 0:
            from_top = game_state.allowed_squares2[0][0] != 0
            our_squares = set(game_state.allowed_squares2)
            their_squares = set(game_state.allowed_squares1)

        def is_barrier(i: int, j: int) -> bool:
            # diagonal barrier
            if from_top:
                if i == 0 and (j == 0 or j == N-1): # skip single corner
                    pass
                if i >= N-1: # skip last row
                    pass
                if j >= 1 and (i+1, j-1) in their_squares and (i+1,j) in our_squares and (i,j-1) in our_squares:
                    return True
                if j < N-1 and (i+1, j+1) in their_squares and (i+1,j) in our_squares and (i,j+1) in our_squares:
                    return True
            else:
                if i == N-1 and (j == 0 or j == N-1): # skip single corner
                    pass
                if i <= 0: # skip first row
                    pass
                if j >= 1 and (i-1, j-1) in their_squares and (i-1,j) in our_squares and (i,j-1) in our_squares:
                    return True
                if j < N-1 and (i-1, j+1) in their_squares and (i-1,j) in our_squares and (i,j+1) in our_squares:
                    return True

            # horizontal barrier
            if i > 0 and i < N-1 and (j == 0 or (i, j-1) in our_squares) and (j == N-1 or (i, j+1) in our_squares):
                if from_top:
                    if ((j != 0 and (i+1, j-1) in their_squares) or (i+1, j) in their_squares or (j != N-1 and (i+1, j+1) in their_squares)) \
                        and ((j == 0 or [i-1, j-1] not in their_squares) and [i-1, j] not in their_squares and (j == N-1 or [i-1, j+1] not in their_squares)):
                        return True
                else:
                    if ((j != 0 and (i-1, j-1) in their_squares) or (i-1, j) in their_squares or (j != N-1 and (i-1, j+1) in their_squares)) \
                        and ((j == 0 or [i+1, j-1] not in their_squares) and [i+1, j] not in their_squares and (j == N-1 or [i+1, j+1] not in their_squares)):
                        return True
            return False

        for [i, j] in all_squares:
            p = 0.0 - odd_by_row[i] - odd_by_col[j] - odd_by_block[i//m][j//n]

            # try to reserve corner squares
            if (i == 0 or i == N-1) and (j == 0 or j == N-1):
                p += 1.5
            elif (i == 0 or i == 1 or i == N-2 or i == N-1) and (j == 0 or j == 1 or j == N-2 or j == N-1):
                p -= 0.5

            # build the barrier
            if is_barrier(i, j):
                barriers.add((i, j))
                p -= 1.5

            p_queue.put(PItem(p, (i, j)))

        limit = max((game_state.board.N + 1) // 2, 8)
        for _ in range(limit):
            if p_queue.empty():
                break
            root_squares.append(p_queue.get().item)

        root_moves : list[Move] = []
        halting_root_moves = []
        for [i, j] in root_squares:
            values = [ v for v in range(1, N+1) if v not in assigned_by_row[i] and v not in assigned_by_col[j] and v not in assigned_by_block[i//m][j//n] and TabooMove((i, j), v) not in game_state.taboo_moves ]
            if len(values) == 0:
                raise ValueError('no possible value')
            elif len(values) == 1:
                root_moves.append(Move((i, j), values.pop()))
            else:
                halting_values : set[int] = set()
                for _j in range(N):
                    if j != _j and game_state.board.get((i, _j)) == SudokuBoard.empty:
                        other_values = [ v for v in range(1, N+1) if v not in assigned_by_row[i] and v not in assigned_by_col[_j] and v not in assigned_by_block[i//m][_j//n] ]
                        if len(other_values) == 1 and other_values[0] in values and TabooMove((i, _j), other_values[0]) not in game_state.taboo_moves:
                            halting_values.add(other_values.pop())
                for _i in range(N):
                    if i != _i and game_state.board.get((_i, j)) == SudokuBoard.empty:
                        other_values = [ v for v in range(1, N+1) if v not in assigned_by_row[_i] and v not in assigned_by_col[j] and v not in assigned_by_block[_i//m][j//n] ]
                        if len(other_values) == 1 and other_values[0] in values and TabooMove((_i, j), other_values[0]) not in game_state.taboo_moves:
                            halting_values.add(other_values.pop())
                for _i in range(i//m*m, (i//m+1)*m):
                    for _j in range(j//n*n, (j//n+1)*n):
                        if i != _i and j != _j and game_state.board.get((_i, _j)) == SudokuBoard.empty and TabooMove((_i, _j), game_state.board.get((i, j))) not in game_state.taboo_moves:
                            other_values = [ v for v in range(1, N+1) if v not in assigned_by_row[_i] and v not in assigned_by_col[_j] and v not in assigned_by_block[_i//m][_j//n] ]
                            if len(other_values) == 1 and other_values[0] in values:
                                halting_values.add(other_values.pop())
                root_moves.append(Move((i, j), random.choice([ n for n in values if n not in halting_values ])))
                if len(halting_values) > 0:
                    halting_root_moves.append(Move((i, j), halting_values.pop()))

        # fallback choice
        best_move = random.choice(root_moves)
        self.propose_move(best_move)

        root_nodes = [MaxNode(game_state, move.square) for move in root_moves]
        if len(halting_root_moves) > 0:
            root_nodes.append(MaxNode(game_state, None))

        our_nodes = root_nodes

        while len(our_nodes) > 0:
            # evaluation
            max_score = -math.inf
            for i, node in enumerate(root_nodes):
                score = node.alpha_beta(-math.inf, math.inf)
                if i < len(root_moves) and root_moves[i].square in barriers: # prefer barriers
                    score += 1.5
                if score > max_score:
                    max_score = score
                    best_move = root_moves[i] if i < len(root_moves) else random.choice(halting_root_moves)
            self.propose_move(best_move)

            # enumerate next level
            next_our_nodes = []
            for our_node in our_nodes:
                our_node.emit()
                for their_node in our_node.children or []:
                    their_node.emit()
                    next_our_nodes.extend(their_node.children or [])
            our_nodes = next_our_nodes


class NodeBase():
    def __init__(self, parent: Union[GameState, 'NodeBase'], square: Optional[tuple[int, int]], is_max: bool):
        self.pruned = False

        if isinstance(parent, GameState):
            self.parent = None
            self.score = 0
            self.init_state = parent
            self.max_squares : list[tuple[int, int]] = []
            self.min_squares : list[tuple[int, int]] = []
            self.next_max_squares = set(parent.player_squares())
            parent.current_player = 3 - parent.current_player
            self.next_min_squares = set(parent.player_squares())
            parent.current_player = 3 - parent.current_player
        else:
            self.parent = parent
            self.score = parent.score
            self.init_state = parent.init_state
            self.max_squares = parent.max_squares.copy()
            self.min_squares = parent.min_squares.copy()
            self.next_max_squares = parent.next_max_squares.copy()
            self.next_min_squares = parent.next_min_squares.copy()

        if square is None: return

        N = self.init_state.board.N
        m = self.init_state.board.m
        n = self.init_state.board.n
        [_i, _j] = square

        self.next_max_squares.discard(square)
        self.next_min_squares.discard(square)

        next_squares = self.next_squares()
        for i in range(_i - 1, _i + 2):
            if i < 0 or i >= N:
                continue
            for j in range(_j - 1, _j + 2):
                if j < 0 or j >= N:
                    continue
                if self.init_state.board.get((i, j)) == SudokuBoard.empty and (i, j) not in self.max_squares and (i, j) not in self.min_squares:
                    next_squares.add((i, j))

        completion = 0
        if all([(self.init_state.board.get((_i, j)) != SudokuBoard.empty or [_i, j] in self.max_squares or [_i, j] in self.min_squares)
                for j in range(N)]):
            completion += 1
        if all([(self.init_state.board.get((i, _j)) != SudokuBoard.empty or [i, _j] in self.max_squares or [i, _j] in self.min_squares)
                for i in range(N)]):
            completion += 1
        if all([(self.init_state.board.get((i, j)) != SudokuBoard.empty or [i, j] in self.max_squares or [i, j] in self.min_squares)
                for i in range(_i//m*m, (_i//m+1)*m) for j in range(_j//n*n, (_j//n+1)*n)]):
            completion += 1
        score = 2 ** completion - 1

        self.score += (score if is_max else -score)

    def next_squares(self) -> set[tuple[int, int]]:
        raise NotImplementedError()

    def prune(self):
        self.pruned = True
        if self.children is not None:
            for child in self.children:
                child.prune()
            self.children = None

    def alpha_beta(self, alpha: float, beta: float):
        raise NotImplementedError()

    def emit(self):
        raise NotImplementedError()

    def is_board_full(self):
        return len(self.init_state.occupied_squares1) + len(self.init_state.occupied_squares2) + len(self.min_squares) + len(self.max_squares) == self.init_state.board.N ** 2


class MaxNode(NodeBase):
    def __init__(self, parent: Union[GameState, 'MinNode'], square: Optional[tuple[int, int]]):
        super().__init__(parent, square, True)

        self.children : list[MinNode] = []

        if isinstance(parent, MinNode):
            parent.children.append(self)
        if square is not None:
            self.max_squares.append(square)

    def next_squares(self):
        return self.next_max_squares

    def alpha_beta(self, alpha: float, beta: float):
        if self.pruned:
            raise ValueError('pruned')
        elif self.children is None or len(self.children) == 0:
            return self.score
        else:
            value = -math.inf
            pruing = False
            for child in self.children:
                if pruing:
                    child.prune()
                else:
                    value = max(value, child.alpha_beta(alpha, beta))
                    if value > beta:
                        pruing = True
                    alpha = max(alpha, value)
            return value

    def emit(self):
        if self.children is None or len(self.children) != 0:
            return
        elif self.is_board_full() or self.pruned:
            self.children = None
        else:
            if len(self.next_max_squares) > 0:
                N = self.init_state.board.N
                m = self.init_state.board.m
                n = self.init_state.board.n
                # prefer cells with odd number of blanks
                odd_by_row = [0 for _ in range(N)]
                odd_by_col = [0 for _ in range(N)]
                odd_by_block = [[0 for _ in range(m)] for _ in range(n)]
                for i in range(N):
                    for j in range(N):
                        if self.init_state.board.get((i, j)) == SudokuBoard.empty:
                            odd_by_row[i] = 1 - odd_by_row[i]
                            odd_by_col[j] = 1 - odd_by_col[j]
                            odd_by_block[i//m][j//n] = 1 - odd_by_block[i//m][j//n]

                ranks = [[], [], [], []]
                limit = max((self.init_state.board.N + 1) // 2, 4)
                if len(self.next_max_squares) <= limit:
                    for square in self.next_max_squares:
                        _ = MinNode(self, square)
                    return

                for [i, j] in self.next_max_squares:
                    ranks[odd_by_row[i] + odd_by_col[j] + odd_by_block[i//m][j//n]].append((i, j))

                if len(ranks[3]) > 0:
                    for s, square in enumerate(ranks[3]):
                        if s >= limit:
                            break
                        _ = MinNode(self, square)
                elif len(ranks[2]) > 0:
                    for s, square in enumerate(ranks[2]):
                        if s >= limit:
                            break
                        _ = MinNode(self, square)
                elif len(ranks[1]) > 0:
                    for s, square in enumerate(ranks[1]):
                        if s >= limit:
                            break
                        _ = MinNode(self, square)
                else:
                    for s, square in enumerate(ranks[0]):
                        if s >= limit:
                            break
                        _ = MinNode(self, square)
            else:
                _ = MinNode(self, None)


class MinNode(NodeBase):
    def __init__(self, parent: MaxNode, square: Optional[tuple[int, int]]):
        super().__init__(parent, square, False)

        self.children : list[MaxNode] = []

        parent.children.append(self)
        if square is not None:
            self.min_squares.append(square)

    def next_squares(self):
        return self.next_min_squares

    def alpha_beta(self, alpha: float, beta: float):
        if self.pruned:
            raise ValueError('pruned')
        elif self.children is None or len(self.children) == 0:
            return self.score
        else:
            value = math.inf
            for child in self.children:
                value = min(value, child.alpha_beta(alpha, beta))
                if value < alpha:
                    break
                beta = min(beta, value)
            return value

    def emit(self):
        if self.children is None or len(self.children) != 0:
            return
        elif self.is_board_full() or self.pruned:
            self.children = None
        else:
            if len(self.next_min_squares) > 0:
                N = self.init_state.board.N
                m = self.init_state.board.m
                n = self.init_state.board.n
                # prefer cells with odd number of blanks
                odd_by_row = [0 for _ in range(N)]
                odd_by_col = [0 for _ in range(N)]
                odd_by_block = [[0 for _ in range(m)] for _ in range(n)]
                for i in range(N):
                    for j in range(N):
                        if self.init_state.board.get((i, j)) == SudokuBoard.empty:
                            odd_by_row[i] = 1 - odd_by_row[i]
                            odd_by_col[j] = 1 - odd_by_col[j]
                            odd_by_block[i//m][j//n] = 1 - odd_by_block[i//m][j//n]

                ranks = [[], [], [], []]
                limit = max((self.init_state.board.N + 1) // 2, 4)

                if len(self.next_min_squares) <= limit:
                    for square in self.next_min_squares:
                        _ = MinNode(self, square)
                    return
                for [i, j] in self.next_min_squares:
                    ranks[odd_by_row[i] + odd_by_col[j] + odd_by_block[i//m][j//n]].append((i, j))

                if len(ranks[3]) > 0:
                    for s, square in enumerate(ranks[3]):
                        if s >= limit:
                            break
                        _ = MaxNode(self, square)
                elif len(ranks[2]) > 0:
                    for s, square in enumerate(ranks[2]):
                        if s >= limit:
                            break
                        _ = MaxNode(self, square)
                elif len(ranks[1]) > 0:
                    for s, square in enumerate(ranks[1]):
                        if s >= limit:
                            break
                        _ = MaxNode(self, square)
                else:
                    for s, square in enumerate(ranks[0]):
                        if s >= limit:
                            break
                        _ = MaxNode(self, square)
            else:
                _ = MaxNode(self, None)
