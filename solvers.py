import random
from mdp import GridMDP, Action


def value_iteration(
    mdp: GridMDP, theta: float = 1e-4, max_iters: int = 1000
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], Action], list[dict[tuple[int, int], float]]]:
    """
    Executa Value Iteration no GridMDP.
    Retorna:
      - V: função valor ótima v*(s)
      - policy: política ótima pi*(s)
      - history: lista com o histórico de V em cada iteração (para visualizar o aprendizado)
    """
    all_states = mdp.get_states(include_terminal=True)
    non_terminal_states = mdp.get_states(include_terminal=False)

    V: dict[tuple[int, int], float] = {s: 0.0 for s in all_states}
    history: list[dict[tuple[int, int], float]] = [V.copy()]

    for _ in range(max_iters):
        delta = 0.0
        new_V = V.copy()

        for s in non_terminal_states:
            best_value = float("-inf")
            for a in Action:
                q_sa = sum(
                    prob * (reward + mdp.gamma * V[next_s])
                    for prob, next_s, reward in mdp.get_transitions(s, a)
                )
                if q_sa > best_value:
                    best_value = q_sa

            new_V[s] = best_value
            delta = max(delta, abs(best_value - V[s]))

        V = new_V
        history.append(V.copy())

        if delta < theta:
            break

    # Extração da política ótima pi*(s)
    policy: dict[tuple[int, int], Action] = {}
    for s in non_terminal_states:
        best_action = max(
            Action,
            key=lambda a: sum(
                prob * (reward + mdp.gamma * V[next_s])
                for prob, next_s, reward in mdp.get_transitions(s, a)
            ),
        )
        policy[s] = best_action

    return V, policy, history


def sample_next_state(
    mdp: GridMDP, state: tuple[int, int], action: Action
) -> tuple[tuple[int, int], float]:
    """Sorteia uma transição estocástica real p(s', r | s, a) para animar o ratinho."""
    transitions = mdp.get_transitions(state, action)
    if not transitions:
        return state, 0.0

    probs = [t[0] for t in transitions]
    chosen = random.choices(transitions, weights=probs, k=1)[0]
    _, next_state, reward = chosen
    return next_state, reward