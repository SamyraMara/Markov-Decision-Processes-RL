import pygame
from mdp import GridMDP, CellType, Action
from solvers import value_iteration, sample_next_state

CELL_SIZE = 100
FPS = 60

COLORS = {
    "BG": (245, 245, 245),
    "GRID": (200, 200, 200),
    "WALL": (60, 60, 70),
    "CHEESE": (255, 215, 0),
    "TRAP": (220, 70, 70),
    "TEXT": (30, 30, 30),
}

ACTION_ARROWS = {
    Action.UP: "↑",
    Action.DOWN: "↓",
    Action.LEFT: "←",
    Action.RIGHT: "→",
}


def load_mouse_sprites(cell_size: int) -> dict[Action, pygame.Surface]:
    """Carrega e redimensiona os 4 desenhos do ratinho."""
    size = int(cell_size * 0.7)
    files = {
        Action.UP: "assets/mouse_up.png",
        Action.DOWN: "assets/mouse_down.png",
        Action.LEFT: "assets/mouse_left.png",
        Action.RIGHT: "assets/mouse_right.png",
    }
    sprites = {}
    for action, path in files.items():
        img = pygame.image.load(path).convert_alpha()
        sprites[action] = pygame.transform.smoothscale(img, (size, size))
    return sprites


def value_to_color(value: float, max_abs: float = 10.0) -> tuple[int, int, int]:
    """Converte V(s) em uma cor suave (verde = bom, vermelho = ruim)."""
    norm = max(-1.0, min(1.0, value / max_abs))
    if norm >= 0:
        return (int(240 - 110 * norm), 245, int(240 - 110 * norm))
    return (245, int(240 + 110 * norm), int(240 + 110 * norm))


def draw_grid(
    screen: pygame.Surface,
    mdp: GridMDP,
    V: dict[tuple[int, int], float],
    policy: dict[tuple[int, int], Action],
    mouse_pos: tuple[int, int],
    mouse_dir: Action,
    mouse_sprites: dict[Action, pygame.Surface],
    font_small: pygame.font.Font,
    font_arrow: pygame.font.Font,
) -> None:
    screen.fill(COLORS["BG"])

    for r in range(mdp.rows):
        for c in range(mdp.cols):
            rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            cell = mdp.grid[r][c]
            state = (r, c)

            # Cor de fundo da célula
            if cell == CellType.WALL:
                color = COLORS["WALL"]
            elif cell == CellType.CHEESE:
                color = COLORS["CHEESE"]
            elif cell == CellType.TRAP:
                color = COLORS["TRAP"]
            else:
                color = value_to_color(V.get(state, 0.0))

            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, COLORS["GRID"], rect, 2)

            # Valor V(s) e seta da política
            if cell == CellType.EMPTY:
                val_text = font_small.render(f"{V.get(state, 0.0):.2f}", True, COLORS["TEXT"])
                screen.blit(val_text, (rect.x + 6, rect.y + 6))

                if state in policy:
                    arrow_text = font_arrow.render(ACTION_ARROWS[policy[state]], True, (90, 90, 90))
                    arrow_rect = arrow_text.get_rect(bottomright=(rect.right - 8, rect.bottom - 4))
                    screen.blit(arrow_text, arrow_rect)

    # Desenha o ratinho centralizado na célula atual
    mr, mc = mouse_pos
    sprite = mouse_sprites[mouse_dir]
    sprite_rect = sprite.get_rect(
        center=(mc * CELL_SIZE + CELL_SIZE // 2, mr * CELL_SIZE + CELL_SIZE // 2)
    )
    screen.blit(sprite, sprite_rect)


def main() -> None:
    # 1. Configura o tabuleiro
    mdp = GridMDP(rows=4, cols=5, slip_prob=0.2, gamma=0.9, step_reward=-0.1)
    mdp.set_cell(0, 4, CellType.CHEESE)
    mdp.set_cell(1, 4, CellType.TRAP)
    mdp.set_cell(1, 1, CellType.WALL)
    mdp.set_cell(2, 2, CellType.WALL)

    # 2. Roda o aprendizado
    V, policy, history = value_iteration(mdp)

    # 3. Inicializa o Pygame
    pygame.init()
    screen = pygame.display.set_mode((mdp.cols * CELL_SIZE, mdp.rows * CELL_SIZE))
    pygame.display.set_caption("Stochastic Gridworld MDP - Ratinho")
    clock = pygame.time.Clock()

    font_small = pygame.font.SysFont("arial", 16, bold=True)
    font_arrow = pygame.font.SysFont("arial", 22, bold=True)
    mouse_sprites = load_mouse_sprites(CELL_SIZE)

    start_pos = (3, 0)
    mouse_pos = start_pos
    mouse_dir = Action.RIGHT
    iter_idx = len(history) - 1  # Começa mostrando o resultado final
    simulating = False
    step_timer = 0

    running = True
    while running:
        dt = clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    # ENTER: reinicia o ratinho e roda a simulação
                    mouse_pos = start_pos
                    simulating = True
                elif event.key == pygame.K_SPACE:
                    # ESPAÇO: avança 1 iteração do Value Iteration (volta pro 0 se chegou no fim)
                    iter_idx = (iter_idx + 1) % len(history)

        # Movimento automático do ratinho a cada 400ms
        if simulating:
            step_timer += dt
            if step_timer >= 400:
                step_timer = 0
                if mdp.is_terminal(mouse_pos):
                    simulating = False
                else:
                    action = policy[mouse_pos]
                    mouse_dir = action  # Vira o ratinho para a direção escolhida
                    mouse_pos, _ = sample_next_state(mdp, mouse_pos, action)

        draw_grid(
            screen,
            mdp,
            history[iter_idx],
            policy,
            mouse_pos,
            mouse_dir,
            mouse_sprites,
            font_small,
            font_arrow,
        )
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()