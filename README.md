## Stochastic Gridworld MDP 

Implementação computacional de um **Processo de Decisão de Markov (MDP)** estocástico em ambiente *Gridworld* (problema clássico do rato e do queijo), desenvolvido como trabalho prático da disciplina de Processos Estocásticos da FGV/EMAP por:

* **Samyra Mara Candido Silva**
* **Eliane da Silva Moreira**
* **Stephany Casali de Oliveira**
* **Lucas Batista Perreira**

O projeto modela a tomada de decisão sequencial sob incerteza, onde um agente navega por um tabuleiro sujeito a escorregamentos estocásticos, buscando maximizar o retorno esperado descontado ao alcançar objetivos positivos (queijo) e evitar estados terminais negativos (armadilhas).

### Formulação Matemática
---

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
  * Passo em célula `EMPTY`: $r_{\text{step}} = -0.1$ (penalidade de custo por passo para incentivar caminhos mais curtos)
* **Fator de Desconto ($\gamma \in [0, 1]$):**
  Pondera o valor presente de recompensas futuras no retorno acumulado $G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$.

**Equação de Bellman de Otimalidade**

O objetivo dos algoritmos de resolução é encontrar a função valor ótima $v_{\ast}(s)$ e a política ótima $\pi_{\ast}(s)$:

$$
v_{\ast}(s) = \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}^+, r} p(s', r \mid s, a) \left[ r + \gamma v_{\ast}(s') \right]
$$

###  Estrutura do Projeto
---
O projeto segue a seguite estrutura:
```text
/
├── src/
│   └──  mdp.py           # Definição do ambiente GridMDP, estados, ações e transições p(s', r | s, a)
└── README.md
```

### Como Instalar e Executar
---


**1.** Clonar o Repositório

**2.** Configurar o Ambiente Virtual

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

**3.** Executar 
...

### Referências Bibliográficas
---

1. **SUTTON, Richard S.; BARTO, Andrew G.** *Reinforcement Learning: An Introduction*. 2. ed. Cambridge: MIT Press, 2018. (Capítulo 3: *Finite Markov Decision Processes*; Capítulo 4: *Dynamic Programming*). Disponível gratuitamente em: [incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html).

