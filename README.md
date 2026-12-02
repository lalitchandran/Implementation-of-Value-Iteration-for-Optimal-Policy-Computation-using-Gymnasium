# Implementation-of-Value-Iteration-for-Optimal-Policy-Computation-using-Gymnasium

---

## Aim

To implement the **Value Iteration** algorithm for solving a finite Markov Decision Process using the Gymnasium `FrozenLake-v1` environment, and to compute the optimal state-value function and optimal policy using the Bellman optimality equation.

---

## Problem Statement

In this experiment, the `FrozenLake-v1` environment is solved with a custom 4 × 4 map using the **Value Iteration** algorithm.

The agent starts from the top-left corner (`S`) and must reach the goal (`G`) at the bottom-left corner without falling into holes (`H`). The environment is slippery, so each action may move the agent in a direction other than the one intended. Value Iteration repeatedly applies the Bellman optimality update until the value function converges, and then extracts the optimal policy greedily from the converged values.

The objective is to find:

1. The optimal state-value function $V^*(s)$
2. The optimal policy $\pi^*(s)$

---

## Software Requirements

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description

The experiment uses the Gymnasium `FrozenLake-v1` environment with a custom map description:

```
FFFS
HFHF
FFFH
GFFF
```

Here `S` is the start state, `F` is a frozen (safe) tile, `H` is a hole, and `G` is the goal.

| Component | Description |
|---|---|
| Environment | `FrozenLake-v1` (custom `desc`) |
| Map size | 4 × 4 |
| Observation space | 16 discrete states |
| Action space | 4 discrete actions |
| Actions | 0 = Left, 1 = Down, 2 = Right, 3 = Up |
| Reward | +1 for reaching the goal, 0 otherwise |
| Terminal states | Goal and hole states |
| Slipperiness | Enabled (`is_slippery=True`) |
| Discount factor ($\gamma$) | 0.99 |
| Convergence threshold ($\theta$) | 1e-8 |

---

## MDP Representation

The FrozenLake environment is a finite MDP $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$:

- **States** $\mathcal{S}$: the 16 grid cells, indexed as $s = 4 \cdot \text{row} + \text{col}$.
- **Actions** $\mathcal{A}$: {Left, Down, Right, Up}.
- **Transition model** $P(s' \mid s, a)$: stored in `env.unwrapped.P[s][a]` as a list of `(probability, next_state, reward, terminated)` tuples. Because the environment is slippery, each intended action produces three possible outcomes, each with probability 1/3.
- **Reward** $R$: +1 on transitions into the goal, 0 otherwise.
- **Discount factor** $\gamma$: 0.99.

---

## Theory

Value Iteration is a Dynamic Programming method for computing the optimal value function of a finite MDP. Unlike Policy Iteration, it does not maintain an explicit policy during the computation. Instead, it repeatedly applies the **Bellman optimality backup** to every state until the values stop changing.

The Bellman optimality equation is:

$$
V^*(s) = \max_a \sum_{s'} P(s' \mid s,a)\left[R(s,a,s') + \gamma V^*(s')\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $s$ | Current state |
| $a$ | Action |
| $s'$ | Next state |
| $P(s' \mid s,a)$ | Transition probability |
| $R(s,a,s')$ | Reward |
| $\gamma$ | Discount factor |
| $V^*(s)$ | Optimal value of state $s$ |

Once the values have converged, the optimal policy is extracted greedily:

$$
\pi^*(s) = \arg\max_a \sum_{s'} P(s' \mid s,a)\left[R(s,a,s') + \gamma V^*(s')\right]
$$

Terminal transitions are handled by setting the future value to zero when the transition terminates, so that goal and hole states contribute no future return.

---

## Algorithm

1. Create the Gymnasium `FrozenLake-v1` environment with the custom map.
2. Initialize the value function $V(s) = 0$ for all states.
3. Repeat until convergence:
   - For each state $s$, compute the expected return of every action using the current $V$.
   - Update $V(s)$ to the maximum action value (Bellman optimality backup).
   - Record the largest change $\Delta$ across all states in this sweep.
4. Stop when $\Delta < \theta$.
5. Extract the optimal policy greedily from the converged value function.
6. Display the number of iterations, the optimal value function, and the optimal policy.

---

## Python Program

```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create FrozenLake Environment (custom start and goal)
# -------------------------------------------------

env_desc = [
    "FFFS",
    "HFHF",
    "FFFH",
    "GFFF"
]

env = gym.make("FrozenLake-v1", desc=env_desc, is_slippery=True)

# -------------------------------------------------
# Value Iteration Algorithm
# -------------------------------------------------

def value_iteration(env, gamma=0.99, theta=1e-8):

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    V = np.zeros(n_states)
    policy = np.zeros(n_states, dtype=int)
    iteration = 0

    while True:
        delta = 0
        new_V = V.copy()

        for state in range(n_states):
            action_values = []

            for action in range(n_actions):
                expected_return = 0

                for probability, next_state, reward, terminated in env.unwrapped.P[state][action]:
                    expected_return += probability * (
                        reward + gamma * (0 if terminated else V[next_state])
                    )

                action_values.append(expected_return)

            new_V[state] = max(action_values)
            policy[state] = np.argmax(action_values)

            delta = max(delta, abs(new_V[state] - V[state]))

        V = new_V
        iteration += 1

        if delta < theta:
            break

    return V, policy, iteration

# -------------------------------------------------
# Run Value Iteration
# -------------------------------------------------

V, policy, iterations = value_iteration(env, gamma=0.99, theta=1e-8)

# -------------------------------------------------
# Display Output
# -------------------------------------------------

print("Name: S LALIT CHANDRAN")
print("Register Number: 212223240077")
print("Value Iteration Completed")
print("Number of Iterations:", iterations)

print("\nOptimal State-Value Function:")
print(np.round(V.reshape(4, 4), 4))

action_symbols = {
    0: "L",
    1: "D",
    2: "R",
    3: "U"
}

policy_grid = np.array(
    [action_symbols[action] for action in policy]
).reshape(4, 4)

print("\nOptimal Policy:")
print(policy_grid)

env.close()
```

---

## Output
<img width="377" height="352" alt="image" src="https://github.com/user-attachments/assets/a5786524-5b63-46bc-b609-87e71f72c005" />

---

## Result

Value Iteration converged after **207 iterations** on the custom 4 × 4 slippery FrozenLake map. The optimal state-value function and the corresponding optimal policy were computed. The value at the start state (top-left) is approximately **0.3413**, and the highest values appear near the goal, with the largest value of about **0.9296** at the cell just above the goal region.

---

## Inference

- Value Iteration converges to the optimal value function without explicitly maintaining a policy during the updates. The policy is only extracted once the values have stabilised.
- Holes have a value of 0 because they are terminal states, so no future reward can be collected from them.
- Values are highest in the bottom rows, close to the goal, and decrease with distance from it, as expected in a discounted MDP.
- Because the environment is slippery, the value of the start state is well below 1: even the optimal policy can slide into a hole with some probability.
- Compared with Policy Iteration on the default map (which converged in 7 policy iterations), Value Iteration needs many more sweeps (207). This is because each Value Iteration sweep performs only a single Bellman backup per state, whereas each Policy Iteration step performs a full policy evaluation before improving the policy.
