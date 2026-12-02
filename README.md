# Stochastic Gridworld MDP & Q-Learning

Implementação computacional e visualizador interativo de um **Processo de Decisão de Markov (MDP)** estocástico em ambiente *Gridworld* (problema clássico do rato e do queijo), desenvolvido como trabalho prático da disciplina de **Processos Estocásticos** da **FGV/EMAP** por:

* **Samyra Mara Candido Silva**
* **Eliane da Silva Moreira**
* **Stephany Casali de Oliveira**
* **Lucas Batista Perreira**

O projeto modela a tomada de decisão sequencial sob incerteza, onde um agente (ratinho) navega por um tabuleiro sujeito a escorregamentos estocásticos, buscando maximizar o retorno esperado descontado ao alcançar objetivos positivos (queijos) e evitar estados terminais negativos (armadilhas). Além da resolução exata via **Programação Dinâmica (*Policy Iteration*)**, o projeto inclui uma implementação comparativa e visualização passo a passo via **Aprendizado por Reforço (*Q-Learning*)**.

---

## Formulação Matemática

O ambiente é formalmente definido pela quíntupla $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, p, \mathcal{R}, \gamma \rangle$, seguindo a notação de *Sutton & Barto (2018)*:

* **Espaço de Estados ($\mathcal{S}$ e $\mathcal{S}^+$):**
  * $\mathcal{S}$: Conjunto de todas as células livres (`EMPTY`) onde o agente pode tomar decisões.
  * $\mathcal{S}^+$: Conjunto de todos os estados válidos, incluindo os estados terminais (`CHEESE` e `TRAP`). Células do tipo `WALL` são inacessíveis.
* **Espaço de Ações ($\mathcal{A}$):**
  $$\mathcal{A} = \{\text{UP } (-1, 0),\; \text{DOWN } (+1, 0),\; \text{LEFT } (0, -1),\; \text{RIGHT } (0, +1)\}$$
* **Dinâmica de Transição Estocástica ($p(s', r \mid s, a)$):**
  Ao escolher uma ação $a \in \mathcal{A}$ em um estado não terminal $s \in \mathcal{S}$, o ambiente apresenta uma probabilidade de escorregamento $\sigma \in [0, 1]$ (`slip_prob`):
  * Com probabilidade $1 - \sigma$, o agente se move na direção pretendida $a$.
  * Com probabilidade $\sigma / 2$ cada, o agente desliza para uma das duas direções **perpendiculares** ($a_{\perp 1}, a_{\perp 2}$).
  * Caso o movimento resultante colida com uma parede (`WALL`) ou com a borda do tabuleiro, o agente permanece no estado atual ($s' = s$).
* **Função de Recompensa ($\mathcal{R}$):**
  * Entrada em `CHEESE`: $+10.0$ (estado terminal)
  * Entrada em `TRAP`: $-10.0$ (estado terminal)
  * Passo em célula `EMPTY`: $r_{\text{step}} = -0.1$ (penalidade por passo para incentivar caminhos mais curtos)
* **Fator de Desconto ($\gamma \in [0, 1)$):**
  Pondera o valor presente de recompensas futuras no retorno acumulado $G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$ (padrão $\gamma = 0.9$).

### Equação de Bellman de Otimalidade

O objetivo é encontrar a função valor ótima $v_{\ast}(s)$ e a política ótima $\pi_{\ast}(s)$:

$$
v_{\ast}(s) = \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}^+, r} p(s', r \mid s, a) \left[ r + \gamma v_{\ast}(s') \right]
$$

---

## Algoritmos Implementados

1. **Iteração de Política (*Policy Iteration* — *Model-Based*):**
   Utiliza o conhecimento completo da dinâmica $p(s', r \mid s, a)$ do `GridMDP`, alternando entre:
   * **Avaliação da Política (*Policy Evaluation*):** Atualiza iterativamente $V(s)$ para a política atual $\pi$ até convergir ($\Delta < \theta$).
   * **Melhoria da Política (*Policy Improvement*):** Atualiza $\pi(s) \leftarrow \arg\max_{a} \sum_{s', r} p(s', r \mid s, a)[r + \gamma V(s')]$ até que a política se torne estável ($\pi = \pi_{\ast}$).

2. **Q-Learning (*Off-Policy TD Control* — *Model-Free*):**
   Implementado para comparação direta com Programação Dinâmica. Sem acesso às probabilidades de transição do ambiente, o agente interage por tentativa e erro usando uma política $\varepsilon$-gulosa e atualiza a tabela $Q(s, a)$ a cada passo observado $(S_t, A_t, R_{t+1}, S_{t+1})$:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha_t \left[ R_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q(S_{t+1}, a') - Q(S_t, A_t) \right]
$$

---

## Funcionalidades da Interface Gráfica

O visualizador em **Pygame** (`visualizer.py`) oferece um painel de controle lateral completo:

* **Configuração do Ambiente em Tempo Real:**
  * Ajuste do tamanho do tabuleiro (**Linhas** e **Colunas** de `2x2` até `12x12`) com redimensionamento automático.
  * Ajuste da **porcentagem de escorregamento** ($\sigma$ de `0%` a `100%`, em incrementos de `5%`).
* **Editor Interativo de Caminho:**
  * Clique ou arraste sobre o grid para posicionar **Paredes**, **Queijos (`+10`)**, **Armadilhas (`-10`)**, **Células Livres** ou alterar a **Posição Inicial do Ratinho** (botão direito do mouse limpa qualquer célula rapidamente).
* **Visualização de Policy Iteration:**
  * Mapa de calor suave para $V(s)$ (tons de verde para valores positivos e vermelho para negativos) e setas indicando $\pi(s)$.
  * Botão **Play Iterações** para animar passo a passo a evolução de $V(s)$ e $\pi(s)$ desde a iteração inicial até a convergência, além de simulação do ratinho caminhando pelo ambiente estocástico.
* **Visualização de Tentativas ao Vivo no Q-Learning:**
  * Acompanhamento episódio por episódio do ratinho aprendendo do zero ($Q = 0$), exibindo o **rastro da tentativa atual**, indicação de ações exploratórias ($\varepsilon$-greedy com anel laranja), placar de queijos/armadilhas e controle de velocidade (`1x`, `4x`, `20x`, além de botão **Concluir** e **Testar Rato** sem exploração).
* **Painel Comparativo (*PI vs. Q-Learning*):**
  * Exibe em tempo real o número de iterações/episódios, a diferença média absoluta $|V_{\text{PI}}(s) - V_{\text{QL}}(s)|$ e a porcentagem de concordância entre as políticas aprendidas (destacando em roxo eventuais setas divergentes).

### Atalhos de Teclado

| Tecla / Ação | Função |
| :--- | :--- |
| `ENTER` | Inicia/pausa a caminhada do ratinho (*PI*) ou as tentativas ao vivo (*Q-Learning*) |
| `ESPAÇO` | Avança manualmente 1 iteração (*PI*) ou 1 passo da tentativa (*Q-Learning*) |
| `P` | Reproduz/pausa a animação de iterações ou tentativas |
| `R` | Reposiciona o ratinho (*PI*) ou zera o aprendizado da tabela Q (*Q-Learning*) |
| `Botão Direito` | Limpa a célula clicada no tabuleiro (`EMPTY`) |

---

## Estrutura do Projeto

```text
Markov-Decision-Processes-RL/
├── assets/
│   ├── mouse_up.png       # Sprite do ratinho olhando para cima
│   ├── mouse_down.png     # Sprite do ratinho olhando para baixo
│   ├── mouse_left.png     # Sprite do ratinho olhando para a esquerda
│   ├── mouse_right.png    # Sprite do ratinho olhando para a direita
│   ├── Quejo.png          # Sprite do queijo (+10.0)
│   └── Ratoera.png        # Sprite da ratoeira (-10.0)
├── mdp.py                 # Definição do ambiente GridMDP, estados, ações e transições p(s', r | s, a)
├── solver.py              # Implementação do PolicyIterationSolver, QLearningSolver e amostragem
├── visualizer.py          # Interface gráfica interativa, editor de grid e animações em Pygame
└── README.md              # Documentação do projeto
```

---

## Como Instalar e Executar

**1. Clonar o repositório**

```bash
git clone https://github.com/SamyraMara/Markov-Decision-Processes-RL.git
cd Markov-Decision-Processes-RL
```

**2. Criar e ativar o ambiente virtual (opcional, recomendado)**

Linux / macOS / WSL:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**3. Instalar as dependências**

```bash
pip install pygame
```

**4. Executar o visualizador**

```bash
python visualizer.py
```

---

## Referências Bibliográficas

1. **SUTTON, Richard S.; BARTO, Andrew G.** *Reinforcement Learning: An Introduction*. 2. ed. Cambridge: MIT Press, 2018. (Capítulo 3: *Finite Markov Decision Processes*; Capítulo 4: *Dynamic Programming*; Capítulo 6: *Temporal-Difference Learning*). Disponível gratuitamente em: [incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html).
