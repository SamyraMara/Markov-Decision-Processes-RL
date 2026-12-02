from pathlib import Path
import time
import pygame

from mdp import GridMDP, CellType, Action
from solver import PolicyIterationSolver, QLearningSolver, sample_next_state

FPS = 60
PANEL_WIDTH = 386
MIN_WIN_W = 1140
MIN_WIN_H = 760

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

COLORS = {
    "BG": (242, 244, 248),
    "CANVAS_BG": (233, 236, 242),
    "GRID": (195, 200, 210),
    "WALL": (55, 60, 72),
    "CHEESE": (255, 240, 185),
    "CHEESE_FALLBACK": (255, 218, 68),
    "CHEESE_BORDER": (215, 165, 15),
    "TRAP": (252, 216, 216),
    "TRAP_FALLBACK": (228, 82, 82),
    "TRAP_BORDER": (195, 60, 60),
    "TEXT": (30, 34, 42),
    "MUTED": (105, 112, 125),
    "PANEL_BG": (252, 252, 254),
    "PANEL_BORDER": (216, 220, 228),
    "CARD_BG": (244, 246, 250),
    "BTN_BG": (235, 239, 246),
    "BTN_HOVER": (220, 227, 238),
    "BTN_ACTIVE": (59, 130, 246),
    "BTN_ACTIVE_TEXT": (255, 255, 255),
    "ACCENT_GREEN": (34, 155, 90),
    "ACCENT_GREEN_HOVER": (28, 135, 78),
    "ACCENT_PURPLE": (124, 58, 237),
    "ACCENT_PURPLE_HOVER": (109, 40, 217),
    "ACCENT_ORANGE": (230, 126, 34),
    "ACCENT_RED": (210, 65, 65),
    "START_BADGE": (59, 130, 246),
    "TRAIL": (124, 58, 237),
    "EXPLORE_RING": (245, 158, 11),
}

ACTION_ARROWS = {
    Action.UP: "↑",
    Action.DOWN: "↓",
    Action.LEFT: "←",
    Action.RIGHT: "→",
}


class BrushMode:
    WALL = "wall"
    CHEESE = "cheese"
    TRAP = "trap"
    EMPTY = "empty"
    MOUSE_START = "mouse_start"


class AssetManager:
    """Gerencia os sprites do ratinho, do queijo (Queijo.png/queijo.png) e da ratoeira (Ratoeira.png/ratoeira.png)."""

    CHEESE_CANDIDATES = ("Queijo.png", "queijo.png", "cheese.png")
    TRAP_CANDIDATES = ("Ratoeira.png", "ratoeira.png", "trap.png")

    def __init__(self) -> None:
        self.raw_mouse: dict[Action, pygame.Surface] = {}
        self.raw_cheese: pygame.Surface | None = None
        self.raw_trap: pygame.Surface | None = None

        self._cached_size: int = -1
        self.mouse_sprites: dict[Action, pygame.Surface] = {}
        self.cheese_sprite: pygame.Surface | None = None
        self.trap_sprite: pygame.Surface | None = None
        self.cheese_icon: pygame.Surface | None = None
        self.trap_icon: pygame.Surface | None = None

        self._load_raw_assets()

    @staticmethod
    def _trim_and_load(path: Path) -> pygame.Surface | None:
        if not path.is_file():
            return None
        try:
            surf = pygame.image.load(str(path)).convert_alpha()
            bbox = surf.get_bounding_rect()
            if bbox.width > 0 and bbox.height > 0:
                return surf.subsurface(bbox).copy()
            return surf
        except pygame.error:
            return None

    @staticmethod
    def _scale_aspect(surf: pygame.Surface, max_size: int) -> pygame.Surface:
        w, h = surf.get_size()
        if w <= 0 or h <= 0:
            return pygame.transform.smoothscale(surf, (max_size, max_size))
        scale = min(max_size / w, max_size / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return pygame.transform.smoothscale(surf, (new_w, new_h))

    def _load_first_available(self, candidates: tuple[str, ...]) -> pygame.Surface | None:
        for name in candidates:
            loaded = self._trim_and_load(ASSETS_DIR / name)
            if loaded is not None:
                return loaded
        return None

    def _load_raw_assets(self) -> None:
        mouse_files = {
            Action.UP: ASSETS_DIR / "mouse_up.png",
            Action.DOWN: ASSETS_DIR / "mouse_down.png",
            Action.LEFT: ASSETS_DIR / "mouse_left.png",
            Action.RIGHT: ASSETS_DIR / "mouse_right.png",
        }
        for action, path in mouse_files.items():
            if path.is_file():
                self.raw_mouse[action] = pygame.image.load(str(path)).convert_alpha()
            else:
                surf = pygame.Surface((64, 64), pygame.SRCALPHA)
                pygame.draw.circle(surf, (130, 130, 140), (32, 32), 24)
                self.raw_mouse[action] = surf

        self.refresh_optional_assets()

    def refresh_optional_assets(self) -> None:
        """Carrega os sprites de queijo e ratoeira da pasta assets."""
        had_cheese = self.raw_cheese is not None
        had_trap = self.raw_trap is not None

        if self.raw_cheese is None:
            self.raw_cheese = self._load_first_available(self.CHEESE_CANDIDATES)
            if self.raw_cheese is not None:
                self.cheese_icon = self._scale_aspect(self.raw_cheese, 20)

        if self.raw_trap is None:
            self.raw_trap = self._load_first_available(self.TRAP_CANDIDATES)
            if self.raw_trap is not None:
                self.trap_icon = self._scale_aspect(self.raw_trap, 20)

        if (self.raw_cheese is not None) != had_cheese or (self.raw_trap is not None) != had_trap:
            self._cached_size = -1

    def update_scale(self, cell_size: int) -> None:
        if cell_size == self._cached_size:
            return
        self._cached_size = cell_size
        mouse_size = max(16, int(cell_size * 0.72))
        item_size = max(16, int(cell_size * 0.76))

        for action, raw in self.raw_mouse.items():
            self.mouse_sprites[action] = pygame.transform.smoothscale(raw, (mouse_size, mouse_size))

        if self.raw_cheese is not None:
            self.cheese_sprite = self._scale_aspect(self.raw_cheese, item_size)
        else:
            self.cheese_sprite = None

        if self.raw_trap is not None:
            self.trap_sprite = self._scale_aspect(self.raw_trap, item_size)
        else:
            self.trap_sprite = None


def value_to_color(value: float, max_abs: float = 10.0) -> tuple[int, int, int]:
    """Converte V(s) em uma cor suave (verde = bom, vermelho = ruim)."""
    norm = max(-1.0, min(1.0, value / max_abs))
    if norm >= 0:
        return (int(240 - 115 * norm), 245, int(240 - 115 * norm))
    return (245, int(240 + 115 * norm), int(240 + 115 * norm))


def draw_fallback_cheese(screen: pygame.Surface, rect: pygame.Rect) -> None:
    cx, cy = rect.center
    r = max(10, int(rect.width * 0.26))
    pts = [(cx - r, cy + r // 2), (cx + r, cy + r // 2), (cx + r // 2, cy - r)]
    pygame.draw.polygon(screen, (255, 195, 0), pts)
    pygame.draw.polygon(screen, (180, 130, 0), pts, 2)


def draw_fallback_trap(screen: pygame.Surface, rect: pygame.Rect) -> None:
    cx, cy = rect.center
    w = max(14, int(rect.width * 0.44))
    h = max(10, int(rect.height * 0.30))
    base = pygame.Rect(cx - w // 2, cy - h // 2, w, h)
    pygame.draw.rect(screen, (150, 95, 55), base, border_radius=4)
    pygame.draw.rect(screen, (90, 50, 25), base, 2, border_radius=4)
    pygame.draw.arc(screen, (220, 220, 225), base.inflate(-4, 6), 0, 3.14, 2)


class Button:
    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        action_id: str,
        active: bool = False,
        variant: str = "default",
        swatch: tuple[int, int, int] | None = None,
        icon: pygame.Surface | None = None,
        symbol: str | None = None,
    ) -> None:
        self.rect = rect
        self.label = label
        self.action_id = action_id
        self.active = active
        self.variant = variant
        self.swatch = swatch
        self.icon = icon
        self.symbol = symbol

    def _draw_symbol(self, screen: pygame.Surface, center: tuple[int, int], color: tuple[int, int, int]) -> None:
        cx, cy = center
        if self.symbol == "play":
            pts = [(cx - 4, cy - 5), (cx - 4, cy + 5), (cx + 5, cy)]
            pygame.draw.polygon(screen, color, pts)
        elif self.symbol == "pause":
            pygame.draw.rect(screen, color, (cx - 4, cy - 5, 3, 10), border_radius=1)
            pygame.draw.rect(screen, color, (cx + 1, cy - 5, 3, 10), border_radius=1)
        elif self.symbol == "stop":
            pygame.draw.rect(screen, color, (cx - 4, cy - 4, 9, 9), border_radius=1)
        elif self.symbol == "prev":
            pts = [(cx + 4, cy - 5), (cx + 4, cy + 5), (cx - 5, cy)]
            pygame.draw.polygon(screen, color, pts)
        elif self.symbol == "next":
            pts = [(cx - 4, cy - 5), (cx - 4, cy + 5), (cx + 5, cy)]
            pygame.draw.polygon(screen, color, pts)

    def draw(self, screen: pygame.Surface, font: pygame.font.Font, mouse_xy: tuple[int, int]) -> None:
        hovered = self.rect.collidepoint(mouse_xy)

        if self.active:
            bg = COLORS["BTN_ACTIVE"]
            fg = COLORS["BTN_ACTIVE_TEXT"]
            border = (37, 99, 235)
        elif self.variant == "green":
            bg = COLORS["ACCENT_GREEN_HOVER"] if hovered else COLORS["ACCENT_GREEN"]
            fg = (255, 255, 255)
            border = (22, 120, 68)
        elif self.variant == "purple":
            bg = COLORS["ACCENT_PURPLE_HOVER"] if hovered else COLORS["ACCENT_PURPLE"]
            fg = (255, 255, 255)
            border = (91, 33, 182)
        elif self.variant == "orange":
            bg = (210, 110, 25) if hovered else COLORS["ACCENT_ORANGE"]
            fg = (255, 255, 255)
            border = (185, 95, 20)
        elif self.variant == "red":
            bg = (190, 50, 50) if hovered else COLORS["ACCENT_RED"]
            fg = (255, 255, 255)
            border = (165, 40, 40)
        else:
            bg = COLORS["BTN_HOVER"] if hovered else COLORS["BTN_BG"]
            fg = COLORS["TEXT"]
            border = COLORS["PANEL_BORDER"]

        pygame.draw.rect(screen, bg, self.rect, border_radius=6)
        pygame.draw.rect(screen, border, self.rect, 2 if self.active else 1, border_radius=6)

        if not self.label and self.symbol is not None:
            self._draw_symbol(screen, self.rect.center, fg)
            return

        text_surf = font.render(self.label, True, fg)
        offset_x = 0
        if self.icon is not None:
            offset_x = 12
            icon_rect = self.icon.get_rect(
                midleft=(self.rect.centerx - (text_surf.get_width() + 24) // 2, self.rect.centery)
            )
            screen.blit(self.icon, icon_rect)
        elif self.symbol is not None:
            offset_x = 9
            sym_x = self.rect.centerx - (text_surf.get_width() + 18) // 2 + 5
            self._draw_symbol(screen, (sym_x, self.rect.centery), fg)
        elif self.swatch is not None:
            offset_x = 9
            sw_rect = pygame.Rect(
                self.rect.centerx - (text_surf.get_width() + 18) // 2,
                self.rect.centery - 6,
                12,
                12,
            )
            pygame.draw.rect(screen, self.swatch, sw_rect, border_radius=3)
            pygame.draw.rect(screen, (80, 80, 80), sw_rect, 1, border_radius=3)

        text_rect = text_surf.get_rect(center=(self.rect.centerx + offset_x, self.rect.centery))
        screen.blit(text_surf, text_rect)


class VisualizerApp:
    def __init__(self) -> None:
        pygame.init()
        self.win_w = MIN_WIN_W
        self.win_h = MIN_WIN_H
        self.screen = pygame.display.set_mode((self.win_w, self.win_h), pygame.RESIZABLE)
        pygame.display.set_caption("Stochastic Gridworld MDP & Q-Learning - Ratinho")
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("segoeui", 18, bold=True)
        self.font_sub = pygame.font.SysFont("segoeui", 13)
        self.font_sec = pygame.font.SysFont("segoeui", 14, bold=True)
        self.font_btn = pygame.font.SysFont("segoeui", 13, bold=True)
        self.font_val = pygame.font.SysFont("segoeui", 14, bold=True)
        self.font_small_ui = pygame.font.SysFont("segoeui", 12)

        self._cached_font_cell_size = -1
        self.font_cell_val = pygame.font.SysFont("arial", 14, bold=True)
        self.font_cell_arrow = pygame.font.SysFont("arial", 20, bold=True)
        self.font_cell_tag = pygame.font.SysFont("arial", 11, bold=True)

        self.assets = AssetManager()

        # Estado geral
        self.brush = BrushMode.WALL
        self.algorithm = "PI"  # "PI" ou "QL"

        self.start_pos = (3, 0)
        self.mouse_pos = self.start_pos
        self.mouse_dir = Action.RIGHT
        self.status_msg = "Pronto! Edite o tabuleiro ou escolha um algoritmo ao lado."

        # Replay das iterações do Policy Iteration
        self.playing_iters = False
        self.iter_timer = 0
        self.iter_idx = 0

        # Simulação simples do ratinho seguindo política fixa
        self.simulating_mouse = False
        self.mouse_timer = 0

        # Estado das Tentativas ao Vivo do Q-Learning
        self.ql_live_mode = False       # True quando está exibindo a tabela de tentativas ao vivo
        self.ql_live_running = False    # True quando o ratinho está treinando ao vivo
        self.ql_speed = 1               # 1, 4 ou 20
        self.ql_step_timer = 0
        self.ql_pause_timer = 0         # Pausa curta ao atingir queijo/armadilha para visualização
        self.ql_attempt = 0             # Número da tentativa atual
        self.ql_step_in_attempt = 0
        self.ql_attempt_return = 0.0
        self.ql_wins = 0
        self.ql_traps = 0
        self.ql_timeouts = 0
        self.ql_epsilon = 0.60
        self.ql_last_explored = False
        self.ql_trail: list[tuple[int, int]] = []
        self.ql_flash_cell: tuple[int, int] | None = None
        self.ql_flash_color: tuple[int, int, int] = (34, 197, 94)

        # Solvers e métricas comparativas
        self.pi_solver: PolicyIterationSolver | None = None
        self.ql_solver: QLearningSolver | None = None
        self.pi_time_ms = 0.0
        self.ql_time_ms = 0.0
        self.mae_v = 0.0
        self.policy_agreement = 100.0
        self.same_policy_cells = 0
        self.total_policy_cells = 0

        self.buttons: list[Button] = []
        self.dragging_grid = False
        self.drag_button = 1
        self.asset_check_timer = 0

        self._setup_default_board()

    def _setup_default_board(self) -> None:
        self.mdp = GridMDP(rows=4, cols=5, slip_prob=0.2, gamma=0.9, step_reward=-0.1)
        self.mdp.set_cell(0, 4, CellType.CHEESE)
        self.mdp.set_cell(1, 4, CellType.TRAP)
        self.mdp.set_cell(1, 1, CellType.WALL)
        self.mdp.set_cell(2, 2, CellType.WALL)
        self.start_pos = (3, 0)
        self.mouse_pos = self.start_pos
        self.mouse_dir = Action.RIGHT
        self._stop_all_animations()
        self.ql_live_mode = False
        self.recompute_solvers(show_final=True)
        self.status_msg = "Tabuleiro padrão carregado."

    def _stop_all_animations(self) -> None:
        self.simulating_mouse = False
        self.playing_iters = False
        self.ql_live_running = False
        self.ql_pause_timer = 0
        self.ql_flash_cell = None

    def _update_comparison_metrics(self) -> None:
        if self.pi_solver is None or self.ql_solver is None:
            return
        states = self.mdp.get_states(include_terminal=False)
        self.total_policy_cells = len(states)
        if states:
            self.mae_v = sum(abs(self.pi_solver.V[s] - self.ql_solver.V[s]) for s in states) / len(states)
            self.same_policy_cells = sum(
                1
                for s in states
                if self.pi_solver.policy.get(s) == self.ql_solver.policy.get(s)
                and (not self.ql_live_mode or sum(self.ql_solver.visits[s].values()) > 0)
            )
            self.policy_agreement = (self.same_policy_cells / len(states)) * 100.0
        else:
            self.mae_v = 0.0
            self.same_policy_cells = 0
            self.policy_agreement = 100.0

    def recompute_solvers(self, show_final: bool = True) -> None:
        """Executa Policy Iteration e Q-Learning completo para comparação inicial."""
        t0 = time.perf_counter()
        self.pi_solver = PolicyIterationSolver(self.mdp)
        self.pi_solver.solve()
        self.pi_time_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        self.ql_solver = QLearningSolver(self.mdp)
        if self.ql_live_mode:
            self._reset_ql_live_state()
        else:
            self.ql_solver.solve()
        self.ql_time_ms = (time.perf_counter() - t1) * 1000.0

        self._update_comparison_metrics()

        if self.pi_solver is not None:
            if show_final:
                self.iter_idx = len(self.pi_solver.history) - 1
            else:
                self.iter_idx = min(self.iter_idx, len(self.pi_solver.history) - 1)

    def _reset_ql_live_state(self) -> None:
        """Zera a tabela Q para assistir às tentativas do ratinho desde o zero."""
        if self.ql_solver is None:
            self.ql_solver = QLearningSolver(self.mdp)
        else:
            self.ql_solver.reset()

        self.ql_live_mode = True
        self.ql_attempt = 1
        self.ql_step_in_attempt = 0
        self.ql_attempt_return = 0.0
        self.ql_wins = 0
        self.ql_traps = 0
        self.ql_timeouts = 0
        self.ql_epsilon = 0.60
        self.ql_last_explored = False
        self.ql_pause_timer = 0
        self.ql_flash_cell = None
        self.mouse_pos = self.start_pos
        self.mouse_dir = Action.RIGHT
        self.ql_trail = [self.start_pos]
        self.ql_time_ms = 0.0
        self._update_comparison_metrics()

    def _start_next_ql_attempt(self) -> None:
        self.ql_attempt += 1
        self.ql_step_in_attempt = 0
        self.ql_attempt_return = 0.0
        self.ql_epsilon = max(0.05, 0.60 * (0.975 ** (self.ql_attempt - 1)))
        self.ql_last_explored = False
        self.ql_flash_cell = None
        self.mouse_pos = self.start_pos
        self.ql_trail = [self.start_pos]

    def _step_ql_live_attempt(self) -> None:
        """Executa 1 passo real da tentativa atual do ratinho no Q-Learning."""
        assert self.ql_solver is not None

        if self.mdp.is_wall(self.start_pos) or self.mdp.is_terminal(self.start_pos):
            self._ensure_valid_start()
            if self.mdp.is_wall(self.start_pos) or self.mdp.is_terminal(self.start_pos):
                self.ql_live_running = False
                self.status_msg = "Coloque uma célula livre para o ratinho iniciar as tentativas."
                return

        if self.mdp.is_terminal(self.mouse_pos) or self.mdp.is_wall(self.mouse_pos):
            self._start_next_ql_attempt()
            return

        max_steps = max(30, self.mdp.rows * self.mdp.cols * 3)
        state = self.mouse_pos

        action, explored = self.ql_solver.choose_action(state, self.ql_epsilon)
        self.ql_last_explored = explored
        self.mouse_dir = action

        intended_next = self.mdp._move(state, action)
        next_state, reward = sample_next_state(self.mdp, state, action)
        slipped = next_state != intended_next

        t0 = time.perf_counter()
        self.ql_solver.learn_step(state, action, reward, next_state, live_mode=True)
        self.ql_time_ms += (time.perf_counter() - t0) * 1000.0

        self.mouse_pos = next_state
        self.ql_step_in_attempt += 1
        self.ql_attempt_return += reward
        self.ql_trail.append(next_state)
        if len(self.ql_trail) > 60:
            self.ql_trail = self.ql_trail[-60:]

        # Verifica se terminou a tentativa (Queijo, Armadilha ou Limite de passos)
        if self.mdp.is_terminal(next_state):
            self.ql_solver.episodes_done = self.ql_attempt
            self._update_comparison_metrics()
            cell_type = self.mdp.grid[next_state[0]][next_state[1]]
            if cell_type == CellType.CHEESE:
                self.ql_wins += 1
                self.ql_flash_cell = next_state
                self.ql_flash_color = (34, 197, 94)
                self.status_msg = (
                    f"Tentativa #{self.ql_attempt}: ACHOU O QUEIJO em {self.ql_step_in_attempt} passos! "
                    f"(Retorno: {self.ql_attempt_return:+.1f})"
                )
            else:
                self.ql_traps += 1
                self.ql_flash_cell = next_state
                self.ql_flash_color = (239, 68, 68)
                self.status_msg = (
                    f"Tentativa #{self.ql_attempt}: CAIU NA ARMADILHA em {self.ql_step_in_attempt} passos! "
                    f"(Retorno: {self.ql_attempt_return:+.1f})"
                )

            if self.ql_speed == 1:
                self.ql_pause_timer = 340
            elif self.ql_speed == 4:
                self.ql_pause_timer = 90
            else:
                self._start_next_ql_attempt()

        elif self.ql_step_in_attempt >= max_steps:
            self.ql_timeouts += 1
            self.ql_solver.episodes_done = self.ql_attempt
            self._update_comparison_metrics()
            self.status_msg = f"Tentativa #{self.ql_attempt}: Limite de {max_steps} passos atingido. Reiniciando..."
            if self.ql_speed == 1:
                self.ql_pause_timer = 200
            else:
                self._start_next_ql_attempt()
        else:
            mode_tag = "Explorou (ε)" if explored else "Política Q"
            slip_tag = " [Escorregou!]" if slipped else ""
            bump_tag = " [Parede]" if next_state == state else ""
            self.status_msg = (
                f"Tentativa #{self.ql_attempt} (Passo {self.ql_step_in_attempt}): "
                f"{mode_tag} {ACTION_ARROWS[action]} para {next_state}{slip_tag}{bump_tag}"
            )

    def _compute_grid_geometry(self) -> tuple[int, int, int]:
        avail_w = max(240, self.win_w - PANEL_WIDTH - 48)
        avail_h = max(240, self.win_h - 88)
        cell_size = max(32, min(115, avail_w // self.mdp.cols, avail_h // self.mdp.rows))
        grid_w = cell_size * self.mdp.cols
        grid_h = cell_size * self.mdp.rows
        offset_x = (self.win_w - PANEL_WIDTH - grid_w) // 2
        offset_y = 56 + (self.win_h - 68 - grid_h) // 2
        return offset_x, offset_y, cell_size

    def _update_cell_fonts(self, cell_size: int) -> None:
        if cell_size == self._cached_font_cell_size:
            return
        self._cached_font_cell_size = cell_size
        val_sz = max(10, min(16, int(cell_size * 0.16)))
        arr_sz = max(13, min(24, int(cell_size * 0.24)))
        tag_sz = max(9, min(12, int(cell_size * 0.12)))
        self.font_cell_val = pygame.font.SysFont("arial", val_sz, bold=True)
        self.font_cell_arrow = pygame.font.SysFont("arial", arr_sz, bold=True)
        self.font_cell_tag = pygame.font.SysFont("arial", tag_sz, bold=True)

    def _resize_grid(self, new_rows: int, new_cols: int) -> None:
        new_rows = max(2, min(12, new_rows))
        new_cols = max(2, min(12, new_cols))
        if new_rows == self.mdp.rows and new_cols == self.mdp.cols:
            return

        new_mdp = GridMDP(
            rows=new_rows,
            cols=new_cols,
            slip_prob=self.mdp.slip_prob,
            gamma=self.mdp.gamma,
            step_reward=self.mdp.step_reward,
            cheese_reward=self.mdp.cheese_reward,
            trap_reward=self.mdp.trap_reward,
        )
        for r in range(min(self.mdp.rows, new_rows)):
            for c in range(min(self.mdp.cols, new_cols)):
                new_mdp.set_cell(r, c, self.mdp.grid[r][c])

        self.mdp = new_mdp
        self.start_pos = (min(self.start_pos[0], new_rows - 1), min(self.start_pos[1], new_cols - 1))
        if self.mdp.is_wall(self.start_pos):
            self.mdp.set_cell(self.start_pos[0], self.start_pos[1], CellType.EMPTY)
        self.mouse_pos = self.start_pos
        self._stop_all_animations()
        self.recompute_solvers(show_final=True)
        self.status_msg = f"Grid redimensionado para {new_rows}x{new_cols}."

    def _change_slip(self, delta: float) -> None:
        new_slip = round(max(0.0, min(1.0, self.mdp.slip_prob + delta)), 2)
        if abs(new_slip - self.mdp.slip_prob) < 1e-6:
            return
        self.mdp.slip_prob = new_slip
        self._stop_all_animations()
        self.recompute_solvers(show_final=True)
        self.status_msg = f"Chance de escorregar ajustada para {int(round(new_slip * 100))}%."

    def _ensure_valid_start(self) -> None:
        if not self.mdp.is_wall(self.start_pos) and not self.mdp.is_terminal(self.start_pos):
            return
        for r in range(self.mdp.rows - 1, -1, -1):
            for c in range(self.mdp.cols):
                if not self.mdp.is_wall((r, c)) and not self.mdp.is_terminal((r, c)):
                    self.start_pos = (r, c)
                    self.mouse_pos = self.start_pos
                    return
        for r in range(self.mdp.rows):
            for c in range(self.mdp.cols):
                if not self.mdp.is_wall((r, c)):
                    self.start_pos = (r, c)
                    self.mouse_pos = self.start_pos
                    return

    def _apply_grid_click(self, mx: int, my: int, mouse_button: int) -> None:
        ox, oy, cell_size = self._compute_grid_geometry()
        c = (mx - ox) // cell_size
        r = (my - oy) // cell_size
        if not (0 <= r < self.mdp.rows and 0 <= c < self.mdp.cols):
            return

        target = (r, c)
        changed = False

        if mouse_button == 3:
            if self.mdp.grid[r][c] != CellType.EMPTY:
                self.mdp.set_cell(r, c, CellType.EMPTY)
                changed = True
                self.status_msg = f"Célula ({r}, {c}) limpa."
        elif self.brush == BrushMode.MOUSE_START:
            if self.mdp.is_wall(target):
                self.mdp.set_cell(r, c, CellType.EMPTY)
                changed = True
            if self.start_pos != target or self.mouse_pos != target:
                self.start_pos = target
                self.mouse_pos = target
                self.ql_trail = [target]
                self._stop_all_animations()
                self.status_msg = f"Posição inicial do ratinho definida em ({r}, {c})."
        else:
            mapping = {
                BrushMode.WALL: CellType.WALL,
                BrushMode.CHEESE: CellType.CHEESE,
                BrushMode.TRAP: CellType.TRAP,
                BrushMode.EMPTY: CellType.EMPTY,
            }
            new_type = mapping[self.brush]
            if self.mdp.grid[r][c] != new_type:
                self.mdp.set_cell(r, c, new_type)
                changed = True
                if target == self.start_pos and new_type != CellType.EMPTY:
                    self._ensure_valid_start()
                if self.mdp.is_wall(self.mouse_pos):
                    self.mouse_pos = self.start_pos
                nomes = {
                    CellType.WALL: "Parede",
                    CellType.CHEESE: "Queijo (+10)",
                    CellType.TRAP: "Armadilha (-10)",
                    CellType.EMPTY: "Célula livre",
                }
                self.status_msg = f"{nomes[new_type]} colocado em ({r}, {c})."

        if changed:
            self._stop_all_animations()
            self.recompute_solvers(show_final=True)

    def _build_sidebar_buttons(self) -> None:
        self.buttons.clear()
        px = self.win_w - PANEL_WIDTH + 18
        w_full = PANEL_WIDTH - 36
        half_w = (w_full - 8) // 2

        # 1. Tamanho do grid & Escorregamento
        btn_x_minus = px + w_full - 130
        btn_x_plus = px + w_full - 38
        self.buttons.append(Button(pygame.Rect(btn_x_minus, 70, 38, 26), "-", "rows_dec"))
        self.buttons.append(Button(pygame.Rect(btn_x_plus, 70, 38, 26), "+", "rows_inc"))

        self.buttons.append(Button(pygame.Rect(btn_x_minus, 104, 38, 26), "-", "cols_dec"))
        self.buttons.append(Button(pygame.Rect(btn_x_plus, 104, 38, 26), "+", "cols_inc"))

        self.buttons.append(Button(pygame.Rect(btn_x_minus, 138, 38, 26), "-5%", "slip_dec"))
        self.buttons.append(Button(pygame.Rect(btn_x_plus, 138, 38, 26), "+5%", "slip_inc"))

        # 2. Pincéis de edição do caminho
        self.buttons.append(
            Button(
                pygame.Rect(px, 204, half_w, 30),
                "Parede",
                "brush_wall",
                active=(self.brush == BrushMode.WALL),
                swatch=COLORS["WALL"],
            )
        )
        self.buttons.append(
            Button(
                pygame.Rect(px + half_w + 8, 204, half_w, 30),
                "Queijo (+10)",
                "brush_cheese",
                active=(self.brush == BrushMode.CHEESE),
                swatch=COLORS["CHEESE"],
                icon=self.assets.cheese_icon,
            )
        )
        self.buttons.append(
            Button(
                pygame.Rect(px, 240, half_w, 30),
                "Armadilha (-10)",
                "brush_trap",
                active=(self.brush == BrushMode.TRAP),
                swatch=COLORS["TRAP"],
                icon=self.assets.trap_icon,
            )
        )
        self.buttons.append(
            Button(
                pygame.Rect(px + half_w + 8, 240, half_w, 30),
                "Célula Livre",
                "brush_empty",
                active=(self.brush == BrushMode.EMPTY),
                swatch=(240, 240, 240),
            )
        )
        self.buttons.append(
            Button(
                pygame.Rect(px, 276, half_w, 30),
                "Posição Rato",
                "brush_mouse",
                active=(self.brush == BrushMode.MOUSE_START),
                swatch=COLORS["START_BADGE"],
            )
        )
        self.buttons.append(
            Button(pygame.Rect(px + half_w + 8, 276, half_w, 30), "Mapa Padrão", "reset_board")
        )

        # 3. Seletor de Algoritmo
        self.buttons.append(
            Button(
                pygame.Rect(px, 352, half_w, 32),
                "Policy Iteration",
                "algo_pi",
                active=(self.algorithm == "PI"),
            )
        )
        self.buttons.append(
            Button(
                pygame.Rect(px + half_w + 8, 352, half_w, 32),
                "Q-Learning",
                "algo_ql",
                active=(self.algorithm == "QL"),
            )
        )

        if self.algorithm == "PI":
            play_label = "Pausar Iterações" if self.playing_iters else "Play Iterações"
            play_sym = "pause" if self.playing_iters else "play"
            play_variant = "orange" if self.playing_iters else "green"
            self.buttons.append(Button(pygame.Rect(px, 424, 38, 34), "", "iter_prev", symbol="prev"))
            self.buttons.append(
                Button(
                    pygame.Rect(px + 44, 424, w_full - 88, 34),
                    play_label,
                    "iter_play",
                    variant=play_variant,
                    symbol=play_sym,
                )
            )
            self.buttons.append(Button(pygame.Rect(px + w_full - 38, 424, 38, 34), "", "iter_next", symbol="next"))

            sim_label = "Parar Ratinho" if self.simulating_mouse else "Andar Ratinho"
            sim_sym = "stop" if self.simulating_mouse else "play"
            sim_variant = "red" if self.simulating_mouse else "default"
            self.buttons.append(
                Button(
                    pygame.Rect(px, 468, w_full - 110, 34),
                    sim_label,
                    "mouse_sim",
                    variant=sim_variant,
                    symbol=sim_sym,
                )
            )
            self.buttons.append(Button(pygame.Rect(px + w_full - 102, 468, 102, 34), "Reset Rato", "mouse_reset"))
        else:
            # Controles dedicados para assistir às tentativas do ratinho no Q-Learning
            if self.ql_live_running:
                live_lbl = "Pausar Tentativas"
                live_sym = "pause"
                live_var = "orange"
            elif self.ql_live_mode and self.ql_attempt > 1:
                live_lbl = "Continuar Tent."
                live_sym = "play"
                live_var = "purple"
            else:
                live_lbl = "Ver Tentativas"
                live_sym = "play"
                live_var = "purple"

            self.buttons.append(
                Button(
                    pygame.Rect(px, 438, 178, 32),
                    live_lbl,
                    "ql_live_toggle",
                    variant=live_var,
                    symbol=live_sym,
                )
            )
            self.buttons.append(Button(pygame.Rect(px + 184, 438, 76, 32), "Zerar QL", "ql_reset_zero"))
            self.buttons.append(Button(pygame.Rect(px + 266, 438, w_full - 266, 32), "Concluir", "ql_finish_all"))

            # Velocidade das tentativas + Teste da política aprendida (sem exploração)
            self.buttons.append(
                Button(pygame.Rect(px + 68, 478, 46, 28), "1x", "ql_spd_1", active=(self.ql_speed == 1))
            )
            self.buttons.append(
                Button(pygame.Rect(px + 120, 478, 46, 28), "4x", "ql_spd_4", active=(self.ql_speed == 4))
            )
            self.buttons.append(
                Button(pygame.Rect(px + 172, 478, 52, 28), "20x", "ql_spd_20", active=(self.ql_speed == 20))
            )

            sim_lbl = "Parar" if self.simulating_mouse else "Testar Rato"
            sim_var = "red" if self.simulating_mouse else "green"
            self.buttons.append(
                Button(pygame.Rect(px + 232, 478, w_full - 232, 28), sim_lbl, "mouse_sim", variant=sim_var)
            )

    def _handle_button_action(self, action_id: str) -> None:
        if action_id == "rows_dec":
            self._resize_grid(self.mdp.rows - 1, self.mdp.cols)
        elif action_id == "rows_inc":
            self._resize_grid(self.mdp.rows + 1, self.mdp.cols)
        elif action_id == "cols_dec":
            self._resize_grid(self.mdp.rows, self.mdp.cols - 1)
        elif action_id == "cols_inc":
            self._resize_grid(self.mdp.rows, self.mdp.cols + 1)
        elif action_id == "slip_dec":
            self._change_slip(-0.05)
        elif action_id == "slip_inc":
            self._change_slip(+0.05)
        elif action_id == "brush_wall":
            self.brush = BrushMode.WALL
        elif action_id == "brush_cheese":
            self.brush = BrushMode.CHEESE
        elif action_id == "brush_trap":
            self.brush = BrushMode.TRAP
        elif action_id == "brush_empty":
            self.brush = BrushMode.EMPTY
        elif action_id == "brush_mouse":
            self.brush = BrushMode.MOUSE_START
        elif action_id == "reset_board":
            self._setup_default_board()
        elif action_id == "algo_pi":
            self._stop_all_animations()
            self.algorithm = "PI"
            if self.pi_solver:
                self.iter_idx = len(self.pi_solver.history) - 1
            self.mouse_pos = self.start_pos
            self.status_msg = "Exibindo solução ótima via Policy Iteration (solver.py)."
        elif action_id == "algo_ql":
            self._stop_all_animations()
            self.algorithm = "QL"
            if not self.ql_live_mode:
                self._reset_ql_live_state()
                self.ql_live_running = True
                self.status_msg = "Iniciando tentativas ao vivo do ratinho no Q-Learning!"
            else:
                self.status_msg = "Modo Q-Learning ativo. Clique em 'Ver Tentativas' para acompanhar o treino."
        elif action_id == "iter_prev":
            if self.pi_solver:
                self.playing_iters = False
                self.iter_idx = (self.iter_idx - 1) % len(self.pi_solver.history)
        elif action_id == "iter_next":
            if self.pi_solver:
                self.playing_iters = False
                self.iter_idx = (self.iter_idx + 1) % len(self.pi_solver.history)
        elif action_id == "iter_play":
            if self.playing_iters:
                self.playing_iters = False
                self.status_msg = "Animação das iterações pausada."
            else:
                self._stop_all_animations()
                self.playing_iters = True
                self.iter_timer = 0
                if self.pi_solver and self.iter_idx >= len(self.pi_solver.history) - 1:
                    self.iter_idx = 0
                self.status_msg = "Reproduzindo evolução das iterações do Policy Iteration..."
        elif action_id == "ql_live_toggle":
            if self.ql_live_running:
                self.ql_live_running = False
                self.status_msg = f"Treino pausado na Tentativa #{self.ql_attempt}."
            else:
                self._stop_all_animations()
                if not self.ql_live_mode:
                    self._reset_ql_live_state()
                self.ql_live_running = True
                self.ql_step_timer = 0
                self.status_msg = f"Assistindo tentativa #{self.ql_attempt} do ratinho..."
        elif action_id == "ql_reset_zero":
            was_running = self.ql_live_running
            self._stop_all_animations()
            self._reset_ql_live_state()
            self.ql_live_running = was_running
            self.status_msg = "Tabela Q zerada! O ratinho começará a aprender do zero."
        elif action_id == "ql_finish_all":
            self._stop_all_animations()
            self.ql_live_mode = False
            t1 = time.perf_counter()
            self.ql_solver = QLearningSolver(self.mdp)
            self.ql_solver.solve()
            self.ql_time_ms = (time.perf_counter() - t1) * 1000.0
            self.mouse_pos = self.start_pos
            self.ql_trail = []
            self._update_comparison_metrics()
            self.status_msg = f"Q-Learning concluído ({self.ql_solver.episodes} episódios treinados)."
        elif action_id == "ql_spd_1":
            self.ql_speed = 1
        elif action_id == "ql_spd_4":
            self.ql_speed = 4
        elif action_id == "ql_spd_20":
            self.ql_speed = 20
        elif action_id == "mouse_sim":
            if self.simulating_mouse:
                self.simulating_mouse = False
                self.status_msg = "Teste do ratinho parado."
            else:
                self._stop_all_animations()
                self.mouse_pos = self.start_pos
                self.ql_trail = [self.start_pos]
                self.simulating_mouse = True
                self.mouse_timer = 0
                self.status_msg = "Testando política atual do ratinho (sem exploração aleatória)..."
        elif action_id == "mouse_reset":
            self._stop_all_animations()
            self.mouse_pos = self.start_pos
            self.mouse_dir = Action.RIGHT
            self.ql_trail = [self.start_pos]
            self.status_msg = f"Ratinho reposicionado em {self.start_pos}."

    def _get_displayed_v_and_policy(self) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], Action]]:
        if self.algorithm == "QL":
            assert self.ql_solver is not None
            return self.ql_solver.V, self.ql_solver.policy
        assert self.pi_solver is not None
        return self.pi_solver.history[self.iter_idx]

    def _step_mouse_simulation(self) -> None:
        _, current_policy = self._get_displayed_v_and_policy()
        if self.mdp.is_terminal(self.mouse_pos) or self.mdp.is_wall(self.mouse_pos):
            self.simulating_mouse = False
            return

        if self.mouse_pos not in current_policy:
            self.simulating_mouse = False
            self.status_msg = "Sem ação disponível para a célula atual."
            return

        action = current_policy[self.mouse_pos]
        self.mouse_dir = action
        intended_next = self.mdp._move(self.mouse_pos, action)
        next_pos, reward = sample_next_state(self.mdp, self.mouse_pos, action)
        slipped = next_pos != intended_next
        self.mouse_pos = next_pos
        self.ql_trail.append(next_pos)

        if self.mdp.is_terminal(self.mouse_pos):
            self.simulating_mouse = False
            if self.mdp.grid[self.mouse_pos[0]][self.mouse_pos[1]] == CellType.CHEESE:
                extra = " (escorregando!)" if slipped else ""
                self.status_msg = f"Ratinho alcançou o QUEIJO{extra}! Recompensa: {reward:+.1f}"
            else:
                extra = " (escorregou!)" if slipped else ""
                self.status_msg = f"Ratinho caiu na ARMADILHA{extra}! Recompensa: {reward:+.1f}"
        elif slipped:
            self.status_msg = f"Escorregou ao tentar ir {ACTION_ARROWS[action]}! Foi para {self.mouse_pos}."
        else:
            self.status_msg = f"Moveu {ACTION_ARROWS[action]} para {self.mouse_pos} (r={reward:+.1f})."

    def _draw_board(self) -> None:
        canvas_rect = pygame.Rect(0, 0, self.win_w - PANEL_WIDTH, self.win_h)
        pygame.draw.rect(self.screen, COLORS["CANVAS_BG"], canvas_rect)

        # Barra de status superior
        header_rect = pygame.Rect(16, 12, self.win_w - PANEL_WIDTH - 32, 36)
        pygame.draw.rect(self.screen, COLORS["PANEL_BG"], header_rect, border_radius=8)
        pygame.draw.rect(self.screen, COLORS["PANEL_BORDER"], header_rect, 1, border_radius=8)

        badge_color = (37, 99, 235) if self.algorithm == "PI" else COLORS["ACCENT_PURPLE"]
        badge_text = "PI" if self.algorithm == "PI" else "QL"
        badge_rect = pygame.Rect(header_rect.x + 8, header_rect.y + 6, 36, 24)
        pygame.draw.rect(self.screen, badge_color, badge_rect, border_radius=5)
        b_surf = self.font_btn.render(badge_text, True, (255, 255, 255))
        self.screen.blit(b_surf, b_surf.get_rect(center=badge_rect.center))

        status_surf = self.font_sub.render(self.status_msg, True, COLORS["TEXT"])
        self.screen.blit(status_surf, (badge_rect.right + 10, header_rect.centery - status_surf.get_height() // 2))

        ox, oy, cell_size = self._compute_grid_geometry()
        self.assets.update_scale(cell_size)
        self._update_cell_fonts(cell_size)

        V, policy = self._get_displayed_v_and_policy()
        pi_policy = self.pi_solver.policy if self.pi_solver else {}

        # Moldura do tabuleiro
        board_rect = pygame.Rect(ox - 2, oy - 2, cell_size * self.mdp.cols + 4, cell_size * self.mdp.rows + 4)
        pygame.draw.rect(self.screen, (180, 186, 198), board_rect, border_radius=4)

        for r in range(self.mdp.rows):
            for c in range(self.mdp.cols):
                rect = pygame.Rect(ox + c * cell_size, oy + r * cell_size, cell_size, cell_size)
                cell = self.mdp.grid[r][c]
                state = (r, c)

                if cell == CellType.WALL:
                    color = COLORS["WALL"]
                elif cell == CellType.CHEESE:
                    color = COLORS["CHEESE"] if self.assets.cheese_sprite is not None else COLORS["CHEESE_FALLBACK"]
                elif cell == CellType.TRAP:
                    color = COLORS["TRAP"] if self.assets.trap_sprite is not None else COLORS["TRAP_FALLBACK"]
                else:
                    visited = (
                        not (self.algorithm == "QL" and self.ql_live_mode)
                        or (self.ql_solver is not None and sum(self.ql_solver.visits.get(state, {}).values()) > 0)
                    )
                    color = value_to_color(V.get(state, 0.0)) if visited else (246, 247, 250)

                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, COLORS["GRID"], rect, 1)

                # Marcador discreto da célula inicial do ratinho
                if state == self.start_pos and cell != CellType.WALL:
                    pygame.draw.rect(self.screen, COLORS["START_BADGE"], rect.inflate(-4, -4), 2, border_radius=4)
                    if cell_size >= 58 and self.mouse_pos != state:
                        st_lbl = self.font_cell_tag.render("INÍCIO", True, COLORS["START_BADGE"])
                        self.screen.blit(st_lbl, (rect.x + 5, rect.bottom - st_lbl.get_height() - 4))

                if cell == CellType.CHEESE:
                    pygame.draw.rect(self.screen, COLORS["CHEESE_BORDER"], rect, 2)
                    if self.assets.cheese_sprite is not None:
                        sp_rect = self.assets.cheese_sprite.get_rect(center=rect.center)
                        self.screen.blit(self.assets.cheese_sprite, sp_rect)
                    else:
                        draw_fallback_cheese(self.screen, rect)
                    if cell_size >= 52:
                        lbl = self.font_cell_tag.render("+10", True, (125, 85, 0))
                        self.screen.blit(lbl, (rect.x + 5, rect.y + 4))

                elif cell == CellType.TRAP:
                    pygame.draw.rect(self.screen, COLORS["TRAP_BORDER"], rect, 2)
                    if self.assets.trap_sprite is not None:
                        sp_rect = self.assets.trap_sprite.get_rect(center=rect.center)
                        self.screen.blit(self.assets.trap_sprite, sp_rect)
                    else:
                        draw_fallback_trap(self.screen, rect)
                    if cell_size >= 52:
                        tag_col = (165, 35, 35) if self.assets.trap_sprite is not None else (255, 240, 240)
                        lbl = self.font_cell_tag.render("-10", True, tag_col)
                        self.screen.blit(lbl, (rect.x + 5, rect.y + 4))

                elif cell == CellType.EMPTY:
                    cell_visits = (
                        sum(self.ql_solver.visits.get(state, {}).values())
                        if (self.algorithm == "QL" and self.ql_solver is not None)
                        else 1
                    )
                    show_learned = not (self.algorithm == "QL" and self.ql_live_mode and cell_visits == 0)

                    if cell_size >= 42:
                        val_col = COLORS["TEXT"] if show_learned else (175, 180, 190)
                        val_text = self.font_cell_val.render(f"{V.get(state, 0.0):.2f}", True, val_col)
                        self.screen.blit(val_text, (rect.x + 5, rect.y + 4))

                    if show_learned and state in policy:
                        act = policy[state]
                        differs_from_pi = (
                            self.algorithm == "QL"
                            and state in pi_policy
                            and pi_policy[state] != act
                        )
                        arrow_color = (180, 60, 190) if differs_from_pi else (75, 80, 90)
                        arrow_text = self.font_cell_arrow.render(ACTION_ARROWS[act], True, arrow_color)
                        arrow_rect = arrow_text.get_rect(bottomright=(rect.right - 6, rect.bottom - 3))
                        self.screen.blit(arrow_text, arrow_rect)

                # Destaque visual quando o ratinho atinge queijo/armadilha na tentativa
                if self.ql_flash_cell == state:
                    pygame.draw.rect(self.screen, self.ql_flash_color, rect.inflate(-2, -2), 4, border_radius=4)

        # Desenha o rastro da tentativa atual do ratinho (no modo Q-Learning ou simulação)
        if (self.algorithm == "QL" or self.simulating_mouse) and len(self.ql_trail) >= 2:
            trail_surf = pygame.Surface((self.win_w - PANEL_WIDTH, self.win_h), pygame.SRCALPHA)
            pts = [
                (ox + c * cell_size + cell_size // 2, oy + r * cell_size + cell_size // 2)
                for r, c in self.ql_trail
                if 0 <= r < self.mdp.rows and 0 <= c < self.mdp.cols
            ]
            if len(pts) >= 2:
                pygame.draw.lines(trail_surf, (124, 58, 237, 135), False, pts, max(3, cell_size // 18))
                for pt in pts[:-1]:
                    pygame.draw.circle(trail_surf, (124, 58, 237, 175), pt, max(4, cell_size // 16))
            self.screen.blit(trail_surf, (0, 0))

        # Desenha o ratinho centralizado na célula atual
        mr, mc = self.mouse_pos
        if 0 <= mr < self.mdp.rows and 0 <= mc < self.mdp.cols:
            cx = ox + mc * cell_size + cell_size // 2
            cy = oy + mr * cell_size + cell_size // 2

            # Anel âmbar indicando passo exploratório (epsilon-greedy) na tentativa ao vivo
            if self.algorithm == "QL" and self.ql_live_mode and self.ql_last_explored:
                pygame.draw.circle(self.screen, COLORS["EXPLORE_RING"], (cx, cy), int(cell_size * 0.39), 3)

            sprite = self.assets.mouse_sprites[self.mouse_dir]
            sprite_rect = sprite.get_rect(center=(cx, cy))
            self.screen.blit(sprite, sprite_rect)

    def _draw_sidebar(self, mouse_xy: tuple[int, int]) -> None:
        panel_x = self.win_w - PANEL_WIDTH
        panel_rect = pygame.Rect(panel_x, 0, PANEL_WIDTH, self.win_h)
        pygame.draw.rect(self.screen, COLORS["PANEL_BG"], panel_rect)
        pygame.draw.line(self.screen, COLORS["PANEL_BORDER"], (panel_x, 0), (panel_x, self.win_h), 2)

        px = panel_x + 18
        w_full = PANEL_WIDTH - 36

        # Cabeçalho do painel
        self.screen.blit(self.font_title.render("Painel de Controle", True, COLORS["TEXT"]), (px, 12))
        self.screen.blit(
            self.font_small_ui.render("Ambiente Estocástico, Edição e Tentativas RL", True, COLORS["MUTED"]),
            (px, 35),
        )

        # Seção 1: Dimensões e Escorregamento
        pygame.draw.line(self.screen, COLORS["PANEL_BORDER"], (px, 58), (px + w_full, 58), 1)
        val_center_x = px + w_full - 65

        self.screen.blit(self.font_sec.render("Linhas do Grid:", True, COLORS["TEXT"]), (px, 73))
        r_surf = self.font_val.render(f"{self.mdp.rows}", True, COLORS["TEXT"])
        self.screen.blit(r_surf, r_surf.get_rect(center=(val_center_x, 83)))

        self.screen.blit(self.font_sec.render("Colunas do Grid:", True, COLORS["TEXT"]), (px, 107))
        c_surf = self.font_val.render(f"{self.mdp.cols}", True, COLORS["TEXT"])
        self.screen.blit(c_surf, c_surf.get_rect(center=(val_center_x, 117)))

        self.screen.blit(self.font_sec.render("Chance Escorregar:", True, COLORS["TEXT"]), (px, 141))
        s_surf = self.font_val.render(f"{int(round(self.mdp.slip_prob * 100))}%", True, COLORS["TEXT"])
        self.screen.blit(s_surf, s_surf.get_rect(center=(val_center_x, 151)))

        # Seção 2: Edição de Caminho
        pygame.draw.line(self.screen, COLORS["PANEL_BORDER"], (px, 174), (px + w_full, 174), 1)
        self.screen.blit(
            self.font_sec.render("Editar Caminho (Clique/Arraste no Grid)", True, COLORS["TEXT"]),
            (px, 181),
        )

        # Seção 3: Algoritmo & Simulação / Tentativas
        pygame.draw.line(self.screen, COLORS["PANEL_BORDER"], (px, 318), (px + w_full, 318), 1)
        self.screen.blit(self.font_sec.render("Algoritmo e Aprendizado", True, COLORS["TEXT"]), (px, 326))

        if self.algorithm == "PI":
            labels = self.pi_solver.history_labels if self.pi_solver else []
            cur_lbl = labels[self.iter_idx] if labels else "-"
            iter_info = f"Passo {self.iter_idx + 1}/{len(labels)}  •  {cur_lbl}"
            self.screen.blit(self.font_small_ui.render(iter_info, True, COLORS["MUTED"]), (px, 396))
        else:
            if self.ql_live_mode:
                info1 = (
                    f"Tentativa #{self.ql_attempt}  •  Passo {self.ql_step_in_attempt}  •  "
                    f"Exploração ε = {int(round(self.ql_epsilon * 100))}%"
                )
                info2 = (
                    f"Queijos: {self.ql_wins}   |   Armadilhas: {self.ql_traps}   |   "
                    f"Esgotou: {self.ql_timeouts}"
                )
            else:
                ep_tot = self.ql_solver.episodes if self.ql_solver else 0
                info1 = f"Treino completo concluído ({ep_tot} episódios)"
                info2 = "Clique em 'Zerar QL' ou 'Ver Tentativas' para ver do início"
            self.screen.blit(self.font_small_ui.render(info1, True, COLORS["TEXT"]), (px, 392))
            self.screen.blit(self.font_small_ui.render(info2, True, COLORS["MUTED"]), (px, 412))
            self.screen.blit(self.font_small_ui.render("Veloc.:", True, COLORS["TEXT"]), (px, 483))

        # Seção 4: Card Comparativo PI vs Q-Learning
        pygame.draw.line(self.screen, COLORS["PANEL_BORDER"], (px, 518), (px + w_full, 518), 1)
        self.screen.blit(self.font_sec.render("Comparativo: PI vs Q-Learning", True, COLORS["TEXT"]), (px, 528))

        card_rect = pygame.Rect(px, 556, w_full, 130)
        pygame.draw.rect(self.screen, COLORS["CARD_BG"], card_rect, border_radius=8)
        pygame.draw.rect(self.screen, COLORS["PANEL_BORDER"], card_rect, 1, border_radius=8)

        pi_iters = self.pi_solver.interation if self.pi_solver else 0
        if self.ql_live_mode:
            ql_desc = f"{max(0, self.ql_attempt - 1)} tent. ao vivo"
        else:
            ql_eps = self.ql_solver.episodes if self.ql_solver else 0
            ql_desc = f"{ql_eps} episódios ({self.ql_time_ms:.0f} ms)"

        lines = [
            ("Policy Iteration:", f"{pi_iters} iterações ({self.pi_time_ms:.1f} ms)"),
            ("Q-Learning:", ql_desc),
            ("Diferença Média |V|:", f"{self.mae_v:.3f}"),
            (
                "Concordância Política:",
                f"{self.policy_agreement:.0f}% ({self.same_policy_cells}/{self.total_policy_cells} cél.)",
            ),
        ]
        for idx, (k_txt, v_txt) in enumerate(lines):
            ly = card_rect.y + 10 + idx * 28
            self.screen.blit(self.font_small_ui.render(k_txt, True, COLORS["MUTED"]), (card_rect.x + 12, ly))
            v_surf = self.font_btn.render(v_txt, True, COLORS["TEXT"])
            self.screen.blit(v_surf, (card_rect.right - v_surf.get_width() - 12, ly))

        # Rodapé
        cheese_ok = "OK" if self.assets.raw_cheese is not None else "pendente"
        trap_ok = "OK" if self.assets.raw_trap is not None else "pendente"
        hint1 = "ENTER: Simular/Tentativas | ESPAÇO: Passo | Dir.: Limpar"
        hint2 = f"Sprites: Queijo ({cheese_ok}) | Ratoeira ({trap_ok}) | Anel laranja = ε"
        self.screen.blit(self.font_small_ui.render(hint1, True, COLORS["MUTED"]), (px, self.win_h - 46))
        self.screen.blit(self.font_small_ui.render(hint2, True, COLORS["MUTED"]), (px, self.win_h - 26))

        for btn in self.buttons:
            btn.draw(self.screen, self.font_btn, mouse_xy)

    def run(self) -> None:
        running = True
        while running:
            dt = self.clock.tick(FPS)
            mouse_xy = pygame.mouse.get_pos()

            self.asset_check_timer += dt
            if self.asset_check_timer >= 2000:
                self.asset_check_timer = 0
                self.assets.refresh_optional_assets()

            self._build_sidebar_buttons()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.VIDEORESIZE:
                    self.win_w = max(880, event.w)
                    self.win_h = max(MIN_WIN_H, event.h)
                    self.screen = pygame.display.set_mode((self.win_w, self.win_h), pygame.RESIZABLE)

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN:
                        if self.algorithm == "QL":
                            self._handle_button_action("ql_live_toggle")
                        else:
                            self._handle_button_action("mouse_sim")
                    elif event.key == pygame.K_SPACE:
                        if self.algorithm == "QL":
                            if not self.ql_live_mode:
                                self._reset_ql_live_state()
                            self.ql_live_running = False
                            if self.ql_pause_timer > 0:
                                self.ql_pause_timer = 0
                                self._start_next_ql_attempt()
                            else:
                                self._step_ql_live_attempt()
                        else:
                            self._handle_button_action("iter_next")
                    elif event.key == pygame.K_p:
                        if self.algorithm == "QL":
                            self._handle_button_action("ql_live_toggle")
                        else:
                            self._handle_button_action("iter_play")
                    elif event.key == pygame.K_r:
                        if self.algorithm == "QL":
                            self._handle_button_action("ql_reset_zero")
                        else:
                            self._handle_button_action("mouse_reset")

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button in (1, 3):
                        mx, my = event.pos
                        if mx >= self.win_w - PANEL_WIDTH:
                            if event.button == 1:
                                for btn in self.buttons:
                                    if btn.rect.collidepoint((mx, my)):
                                        self._handle_button_action(btn.action_id)
                                        break
                        else:
                            self.dragging_grid = True
                            self.drag_button = event.button
                            self._apply_grid_click(mx, my, event.button)

                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == self.drag_button:
                        self.dragging_grid = False

                elif event.type == pygame.MOUSEMOTION:
                    if self.dragging_grid and event.pos[0] < self.win_w - PANEL_WIDTH:
                        self._apply_grid_click(event.pos[0], event.pos[1], self.drag_button)

            # Replay das iterações do Policy Iteration
            if self.playing_iters and self.pi_solver:
                self.iter_timer += dt
                if self.iter_timer >= 480:
                    self.iter_timer = 0
                    if self.iter_idx < len(self.pi_solver.history) - 1:
                        self.iter_idx += 1
                        self.status_msg = f"Reproduzindo: {self.pi_solver.history_labels[self.iter_idx]}"
                    else:
                        self.playing_iters = False
                        self.status_msg = f"Convergência exibida ({self.pi_solver.history_labels[self.iter_idx]})."

            # Animação das Tentativas ao Vivo do Q-Learning
            if self.ql_live_running and self.algorithm == "QL":
                if self.ql_pause_timer > 0:
                    self.ql_pause_timer -= dt
                    if self.ql_pause_timer <= 0:
                        self.ql_pause_timer = 0
                        self._start_next_ql_attempt()
                else:
                    self.ql_step_timer += dt
                    if self.ql_speed == 1:
                        if self.ql_step_timer >= 210:
                            self.ql_step_timer = 0
                            self._step_ql_live_attempt()
                    elif self.ql_speed == 4:
                        if self.ql_step_timer >= 52:
                            self.ql_step_timer = 0
                            self._step_ql_live_attempt()
                    else:
                        # 20x: múltiplos passos por frame para assistir dezenas de tentativas rapidamente
                        self.ql_step_timer = 0
                        for _ in range(6):
                            self._step_ql_live_attempt()
                            if not self.ql_live_running:
                                break

            # Simulação de teste do ratinho (sem exploração)
            if self.simulating_mouse:
                self.mouse_timer += dt
                if self.mouse_timer >= 340:
                    self.mouse_timer = 0
                    self._step_mouse_simulation()

            self._draw_board()
            self._draw_sidebar(mouse_xy)
            pygame.display.flip()

        pygame.quit()


def main() -> None:
    app = VisualizerApp()
    app.run()


if __name__ == "__main__":
    main()
