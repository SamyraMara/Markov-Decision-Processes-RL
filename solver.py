import random
from mdp import GridMDP, Action

UP = Action.UP
DOWN = Action.DOWN
LEFT = Action.LEFT
RIGHT = Action.RIGHT
ACTIONS = [UP, DOWN, LEFT, RIGHT]


class PolicyIterationSolver:
    def __init__(self, mdp: GridMDP, theta: float = 1e-4) -> None:
        self.mdp = mdp
        self.theta = theta
        self.V: dict[tuple[int, int], float] = {}
        self.policy: dict[tuple[int, int], Action] = {}
        self.history: list[tuple[dict[tuple[int, int], float], dict[tuple[int, int], Action]]] = []
        self.history_labels: list[str] = []
        self.reset()

    def reset(self) -> None:
        self.V = {}
        self.policy = {}
        for s in self.mdp.get_states(include_terminal=True):
            self.V[s] = 0.0

        for s in self.mdp.get_states(include_terminal=False):
            self.policy[s] = UP

        self.interation = 0
        self.policy_stable = False
        self.history = [(self.V.copy(), self.policy.copy())]
        self.history_labels = ["Iteração 0 (Inicial)"]

    def compute_action_value(self, state: tuple[int, int], action: int) -> float:
        total = 0.0
        for prob, next_state, reward in self.mdp.get_transitions(state, action):
            total += prob * (reward + self.mdp.gamma * self.V[next_state])

        return total

    def policy_evaluation_step(self) -> float:
        delta = 0.0
        for s in self.mdp.get_states(include_terminal=False):
            v = self.V[s]
            self.V[s] = self.compute_action_value(s, self.policy[s])
            delta = max(delta, abs(v - self.V[s]))

        return delta

    def policy_improvement_step(self) -> bool:
        policy_stable = True
        for s in self.mdp.get_states(include_terminal=False):
            old_action = self.policy[s]
            best_action = old_action
            max_value = self.compute_action_value(s, old_action)
            for a in ACTIONS:
                value = self.compute_action_value(s, a)
                if value > max_value + 1e-9:
                    max_value = value
                    best_action = a
            self.policy[s] = best_action
            if self.policy[s] != old_action:
                policy_stable = False

        self.policy_stable = policy_stable
        return policy_stable

    def step(self) -> bool:
        for _ in range(1000):
            delta = self.policy_evaluation_step()
            if delta < self.theta:
                break
        self.policy_improvement_step()
        self.interation += 1
        self.history.append((self.V.copy(), self.policy.copy()))
        self.history_labels.append(f"Iteração {self.interation}")
        return self.policy_stable

    def solve(self) -> None:
        stop = False
        max_iters = 200
        while not stop and self.interation < max_iters:
            stop = self.step()


def sample_next_state(mdp: GridMDP, state: tuple[int, int], action: Action) -> tuple[tuple[int, int], float]:
    """Sorteia uma transição estocástica real p(s', r | s, a) para animar o ratinho e treinar Q-Learning."""
    transitions = mdp.get_transitions(state, action)
    if not transitions:
        return state, 0.0

    probs = [t[0] for t in transitions]
    chosen = random.choices(transitions, weights=probs, k=1)[0]
    _, next_state, reward = chosen
    return next_state, reward


class QLearningSolver:
    """Implementação tabular de Q-Learning (model-free) para comparação com Policy Iteration."""

    def __init__(
        self,
        mdp: GridMDP,
        episodes: int | None = None,
        epsilon_start: float = 0.4,
        epsilon_end: float = 0.05,
    ) -> None:
        self.mdp = mdp
        non_term_count = max(1, len(mdp.get_states(include_terminal=False)))
        self.episodes = episodes if episodes is not None else max(1500, non_term_count * 120)
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.Q: dict[tuple[int, int], dict[Action, float]] = {}
        self.visits: dict[tuple[int, int], dict[Action, int]] = {}
        self.V: dict[tuple[int, int], float] = {}
        self.policy: dict[tuple[int, int], Action] = {}
        self.history: list[tuple[dict[tuple[int, int], float], dict[tuple[int, int], Action]]] = []
        self.history_labels: list[str] = []
        self.reset()

    def reset(self) -> None:
        all_states = self.mdp.get_states(include_terminal=True)
        non_terminal = self.mdp.get_states(include_terminal=False)

        self.Q = {s: {a: 0.0 for a in ACTIONS} for s in all_states}
        self.visits = {s: {a: 0 for a in ACTIONS} for s in all_states}
        self.V = {s: 0.0 for s in all_states}
        self.policy = {s: UP for s in non_terminal}
        self.episodes_done = 0
        self.history = [(self.V.copy(), self.policy.copy())]
        self.history_labels = ["Episódio 0 (Inicial)"]

    def choose_action(self, state: tuple[int, int], epsilon: float) -> tuple[Action, bool]:
        """Escolhe uma ação via epsilon-greedy. Retorna (acao, explorou)."""
        if random.random() < epsilon:
            return random.choice(ACTIONS), True
        max_q = max(self.Q[state].values())
        best_actions = [a for a in ACTIONS if abs(self.Q[state][a] - max_q) < 1e-9]
        return random.choice(best_actions), False

    def learn_step(
        self,
        state: tuple[int, int],
        action: Action,
        reward: float,
        next_state: tuple[int, int],
        live_mode: bool = False,
    ) -> None:
        """Atualiza Q(s, a), V(s) e policy(s) a partir de uma transição observada."""
        self.visits[state][action] += 1
        if live_mode:
            alpha = max(0.05, 0.55 / (1.0 + 0.025 * self.visits[state][action]))
        else:
            alpha = max(0.015, 1.0 / (1.0 + 0.04 * self.visits[state][action]))

        if self.mdp.is_terminal(next_state):
            target = reward
        else:
            target = reward + self.mdp.gamma * max(self.Q[next_state].values())

        self.Q[state][action] += alpha * (target - self.Q[state][action])

        if not self.mdp.is_terminal(state) and not self.mdp.is_wall(state):
            best_a = max(ACTIONS, key=lambda a: self.Q[state][a])
            self.V[state] = self.Q[state][best_a]
            self.policy[state] = best_a

    def _extract_v_and_policy(self) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], Action]]:
        all_states = self.mdp.get_states(include_terminal=True)
        non_terminal = self.mdp.get_states(include_terminal=False)
        V = {s: 0.0 for s in all_states}
        policy: dict[tuple[int, int], Action] = {}
        for s in non_terminal:
            best_a = max(ACTIONS, key=lambda a: self.Q[s][a])
            V[s] = self.Q[s][best_a]
            policy[s] = best_a
        return V, policy

    def solve(self) -> None:
        non_terminal = self.mdp.get_states(include_terminal=False)
        if not non_terminal:
            return

        max_steps = max(40, self.mdp.rows * self.mdp.cols * 4)
        num_snapshots = 20
        snapshot_interval = max(1, self.episodes // num_snapshots)

        for ep in range(1, self.episodes + 1):
            progress = ep / self.episodes
            epsilon = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress
            state = random.choice(non_terminal)

            for _ in range(max_steps):
                if self.mdp.is_terminal(state):
                    break

                action, _ = self.choose_action(state, epsilon)
                next_state, reward = sample_next_state(self.mdp, state, action)
                self.learn_step(state, action, reward, next_state, live_mode=False)
                state = next_state

            self.episodes_done = ep
            if ep % snapshot_interval == 0 or ep == self.episodes:
                V_snap, pol_snap = self._extract_v_and_policy()
                self.history.append((V_snap, pol_snap))
                self.history_labels.append(f"Episódio {ep}/{self.episodes}")

        self.V, self.policy = self._extract_v_and_policy()
