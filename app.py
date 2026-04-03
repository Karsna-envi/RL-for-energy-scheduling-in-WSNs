import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time

from env import WSNEnv
from baseline import RoundRobinScheduler
from dqn_agent import DQNAgent

# -------------------------------
# SAFE SESSION STATE INIT
# -------------------------------
def init_state(key, value):
    if key not in st.session_state:
        st.session_state[key] = value

# Core flags
init_state("initialized", False)
init_state("running", False)
init_state("step", 0)

# Metrics
init_state("packets_rr", 0)
init_state("packets_dqn", 0)

init_state("energy_used_rr", 0.0)
init_state("energy_used_dqn", 0.0)

init_state("usage_rr", np.zeros(10))
init_state("usage_dqn", np.zeros(10))

init_state("energy_rr", [])
init_state("energy_dqn", [])

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(layout="wide")
st.title("⚡ Smart WSN Scheduling Dashboard (RL vs Baseline)")

# -------------------------------
# SIDEBAR
# -------------------------------
num_nodes = st.sidebar.slider("Nodes", 3, 10, 5)
speed = st.sidebar.slider("Speed", 0.01, 0.1, 0.03)

start = st.sidebar.button("▶ Start")
pause = st.sidebar.button("⏸ Pause")
reset = st.sidebar.button("🔄 Reset")

# -------------------------------
# SESSION INIT
# -------------------------------
if not st.session_state.initialized or reset:

    st.session_state.initialized = True

    st.session_state.env_rr = WSNEnv(num_nodes)
    st.session_state.env_dqn = WSNEnv(num_nodes)

    st.session_state.state_rr = st.session_state.env_rr.reset()
    st.session_state.state_dqn = st.session_state.env_dqn.reset()

    st.session_state.rr_agent = RoundRobinScheduler(num_nodes)

    dqn = DQNAgent(len(st.session_state.state_dqn), num_nodes)
    try:
        dqn.load("dqn_model.pth")
        dqn.epsilon = 0.0
    except:
        pass

    st.session_state.dqn_agent = dqn

    # Reset metrics
    st.session_state.step = 0
    st.session_state.packets_rr = 0
    st.session_state.packets_dqn = 0

    st.session_state.energy_used_rr = 0.0
    st.session_state.energy_used_dqn = 0.0

    st.session_state.usage_rr = np.zeros(num_nodes)
    st.session_state.usage_dqn = np.zeros(num_nodes)

    st.session_state.energy_rr = []
    st.session_state.energy_dqn = []

if start:
    st.session_state.running = True

if pause:
    st.session_state.running = False

# -------------------------------
# HELPERS
# -------------------------------
def jains_index(x):
    return (np.sum(x) ** 2) / (len(x) * np.sum(x ** 2) + 1e-6)

# Node positions
angles = np.linspace(0, 2*np.pi, num_nodes, endpoint=False)
positions = [(np.cos(a), np.sin(a)) for a in angles]

# -------------------------------
# PLACEHOLDERS
# -------------------------------
col1, col2 = st.columns(2)
graph_placeholder = st.empty()
metrics_placeholder = st.empty()
leaderboard_placeholder = st.empty()
ai_placeholder = st.empty()

# -------------------------------
# MAIN LOOP
# -------------------------------
while st.session_state.running:

    env_rr = st.session_state.env_rr
    env_dqn = st.session_state.env_dqn

    state_rr = st.session_state.state_rr
    state_dqn = st.session_state.state_dqn

    # RR step
    prev_energy_rr = env_rr.energy.copy()
    action_rr = st.session_state.rr_agent.act()
    state_rr, reward_rr, done_rr = env_rr.step(action_rr)

    st.session_state.energy_used_rr += np.sum(prev_energy_rr - env_rr.energy)
    st.session_state.usage_rr[action_rr] += 1
    if reward_rr > 0:
        st.session_state.packets_rr += 1

    # DQN step
    prev_energy_dqn = env_dqn.energy.copy()
    action_dqn = st.session_state.dqn_agent.act(state_dqn)
    state_dqn, reward_dqn, done_dqn = env_dqn.step(action_dqn)

    st.session_state.energy_used_dqn += np.sum(prev_energy_dqn - env_dqn.energy)
    st.session_state.usage_dqn[action_dqn] += 1
    if reward_dqn > 0:
        st.session_state.packets_dqn += 1

    st.session_state.state_rr = state_rr
    st.session_state.state_dqn = state_dqn

    st.session_state.energy_rr.append(np.mean(env_rr.energy))
    st.session_state.energy_dqn.append(np.mean(env_dqn.energy))

    st.session_state.step += 1

    # -------------------------------
    # NETWORK VISUAL (FIXED)
    # -------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    def draw(ax, env, title):
        energies = env.energy / env.max_energy

        # connections
        for i in range(num_nodes):
            for j in range(i+1, num_nodes):
                x1, y1 = positions[i]
                x2, y2 = positions[j]
                ax.plot([x1, x2], [y1, y2], linewidth=0.3, alpha=0.3)

        # nodes (FIXED HERE)
        for i in range(num_nodes):
            x, y = positions[i]
            e = float(energies[i])

            ax.scatter(x, y, s=800, c=[e], cmap='RdYlGn', vmin=0, vmax=1, alpha=0.2)
            ax.scatter(x, y, s=400, c=[e], cmap='RdYlGn', vmin=0, vmax=1)

            ax.text(x, y, f"{env.energy[i]:.1f}", ha='center')

        ax.set_title(title)
        ax.axis('off')

    draw(axes[0], env_rr, "Round Robin")
    draw(axes[1], env_dqn, "DQN")

    col1.pyplot(fig, clear_figure=True)

    # -------------------------------
    # ENERGY GRAPH
    # -------------------------------
    fig2, ax2 = plt.subplots()
    ax2.plot(st.session_state.energy_rr, label="RR", linewidth=2)
    ax2.plot(st.session_state.energy_dqn, label="DQN", linewidth=2)
    ax2.legend()
    ax2.grid()

    graph_placeholder.pyplot(fig2, clear_figure=True)

    # -------------------------------
    # METRICS
    # -------------------------------
    eff_rr = st.session_state.energy_used_rr / max(st.session_state.packets_rr, 1)
    eff_dqn = st.session_state.energy_used_dqn / max(st.session_state.packets_dqn, 1)

    throughput_rr = st.session_state.packets_rr / st.session_state.step
    throughput_dqn = st.session_state.packets_dqn / st.session_state.step

    fairness_rr = jains_index(st.session_state.usage_rr)
    fairness_dqn = jains_index(st.session_state.usage_dqn)

    metrics_placeholder.markdown(f"""
### 📊 Live Metrics

**RR vs DQN**
- Packets: {st.session_state.packets_rr} vs {st.session_state.packets_dqn}
- Efficiency: {eff_rr:.3f} vs {eff_dqn:.3f}
- Throughput: {throughput_rr:.3f} vs {throughput_dqn:.3f}
- Fairness: {fairness_rr:.3f} vs {fairness_dqn:.3f}
""")

    # -------------------------------
    # LEADERBOARD
    # -------------------------------
    winner = "DQN" if st.session_state.packets_dqn > st.session_state.packets_rr else "RR"

    leaderboard_placeholder.markdown(f"""
## 🏆 Leaderboard

**Current Winner:** 🥇 {winner}

- RR Packets: {st.session_state.packets_rr}
- DQN Packets: {st.session_state.packets_dqn}
""")

    # -------------------------------
    # AI INSIGHT
    # -------------------------------
    if st.session_state.packets_dqn > st.session_state.packets_rr:
        explanation = "DQN adapts based on energy levels, improving efficiency."
    else:
        explanation = "Round Robin is stable but may become inefficient over time."

    ai_placeholder.markdown(f"""
## 🧠 AI Insight

{explanation}
""")

    time.sleep(speed)

    if done_rr or done_dqn:
        st.session_state.running = False
        break