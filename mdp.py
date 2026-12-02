# Implementação de um MDP baseado em grade para o problema do rato e queijo.

from enum import IntEnum


class CellType(IntEnum):
    EMPTY = 0
    WALL = 1
    CHEESE = 2
    TRAP = 3


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


ACTION_DELTAS = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}


PERPENDICULAR_ACTIONS = {
    Action.UP: (Action.LEFT, Action.RIGHT),
    Action.DOWN: (Action.LEFT, Action.RIGHT),
    Action.LEFT: (Action.UP, Action.DOWN),
    Action.RIGHT: (Action.UP, Action.DOWN),
}


class GridMDP:
    def __init__(self,rows, cols, slip_prob= 0.2, gamma= 0.9, step_reward= -0.1, cheese_reward = 10.0, trap_reward = -10.0):
        self.rows = rows
        self.cols = cols
        self.slip_prob = slip_prob
        self.gamma = gamma
        self.step_reward = step_reward
        self.cheese_reward = cheese_reward
        self.trap_reward = trap_reward
        self.grid = [[CellType.EMPTY for _ in range(cols)] for _ in range(rows)]

    def set_cell(self, r, c, cell_type):
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.grid[r][c] = CellType(cell_type)
        else:
            raise IndexError(f"Coordenada ({r}, {c}) fora dos limites do tabuleiro.")

    def is_wall(self, state):
        r, c = state
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return True
        return self.grid[r][c] == CellType.WALL

    def is_terminal(self, state):
        if self.is_wall(state):
            return False
        r, c = state
        return self.grid[r][c] in (CellType.CHEESE, CellType.TRAP)

    def get_states(self, include_terminal = False):
        states =  []
        for r in range(self.rows):
            for c in range(self.cols):
                state = (r, c)
                if self.is_wall(state):
                    continue
                if not include_terminal and self.is_terminal(state):
                    continue
                states.append(state)
        return states

    def get_reward(self, next_state):
        r, c = next_state
        cell = self.grid[r][c]
        if cell == CellType.CHEESE:
            return self.cheese_reward
        if cell == CellType.TRAP:
            return self.trap_reward
        return self.step_reward

    def _move(self, state, action):
        dr, dc = ACTION_DELTAS[action]
        candidate = (state[0] + dr, state[1] + dc)
        return state if self.is_wall(candidate) else candidate

    def get_transitions(self, state, action):
        if self.is_terminal(state) or self.is_wall(state):
            return []

        chosen_action = Action(action)
        left_slip, right_slip = PERPENDICULAR_ACTIONS[chosen_action]

        outcomes = [
            (1.0 - self.slip_prob, chosen_action),
            (self.slip_prob / 2.0, left_slip),
            (self.slip_prob / 2.0, right_slip),
        ]

        transitions = []
        for prob, act in outcomes:
            if prob > 0.0:
                next_state = self._move(state, act)
                reward = self.get_reward(next_state)
                transitions.append((prob, next_state, reward))

        return transitions