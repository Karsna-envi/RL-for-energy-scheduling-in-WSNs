# ⚡ Energy-Aware Scheduling in Wireless Sensor Networks using Reinforcement Learning

## 📌 Overview

Wireless Sensor Networks (WSNs) consist of battery-powered sensor nodes that collect and transmit data. Efficient energy usage is critical because once a node’s energy is depleted, the network performance degrades.

This project introduces an **intelligent scheduling system using Reinforcement Learning (RL)** to optimize energy consumption and improve network performance.

We compare:

* 🔁 **Round Robin (Baseline)**
* 🧠 **Q-Learning (Tabular RL)**
* 🚀 **Deep Q-Network (DQN)**

An **interactive Streamlit dashboard** is built to visualize real-time network behavior and compare performance.

---

## 🎯 Objectives

* Simulate a Wireless Sensor Network with energy constraints
* Implement energy-aware scheduling using RL
* Compare RL with traditional Round Robin
* Improve:

  * Network lifetime
  * Packet delivery
  * Energy efficiency
* Visualize system behavior using a real-time dashboard
* Extend learning capability using Deep Learning (DQN)

---

## 🧠 Key Concept

Instead of scheduling nodes blindly (like Round Robin), RL agents:

* Observe the network state (energy + queue)
* Learn from rewards
* Adapt scheduling decisions dynamically

👉 Result:

* Balanced energy consumption
* Reduced node failure
* Improved overall performance

---

## 🏗️ Project Structure

```bash
wsnrlproject/
│
├── env.py                  # WSN simulation environment
├── agent.py               # Q-Learning agent
├── dqn_agent.py           # DQN implementation
├── baseline.py            # Round Robin scheduler
│
├── train_qlearning.py     # Train Q-learning model
├── train_dqn.py           # Train DQN model
├── train_baseline.py      # Baseline simulation
│
├── evaluate.py            # Compare all methods
├── evaluate_dqn.py        # Evaluate DQN
├── test_baseline.py       # Baseline testing
│
├── plots.py               # Visualization graphs
├── app.py                 # Streamlit dashboard
│
├── q_table.pkl            # Saved Q-learning model
├── dqn_model.pth          # Saved DQN model
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Technologies Used

* Python 3.10+
* NumPy
* Matplotlib
* Streamlit
* PyTorch (for DQN)

---

## 🌐 Environment Description

* Multiple sensor nodes with limited battery energy
* Each time step:

  * One node transmits data
  * Energy is consumed
* Simulation ends when any node dies

---

## 🔁 Scheduling Methods

### 🔹 Round Robin (Baseline)

* Cycles through nodes sequentially
* No intelligence or adaptability

---

### 🔹 Q-Learning

* Learns optimal scheduling using a Q-table
* Uses:

  * State → energy + queue
  * Action → node selection

---

### 🔹 Deep Q-Network (DQN)

* Uses neural networks
* Handles larger state spaces
* Learns more complex scheduling policies

---

## 📊 Performance Metrics

| Metric            | Description                 |
| ----------------- | --------------------------- |
| Network Lifetime  | Steps until first node dies |
| Packets Delivered | Total transmissions         |
| Energy Used       | Total energy consumed       |
| Energy per Packet | Efficiency                  |
| Throughput        | Packets per step            |
| Fairness Index    | Load balancing              |

---

## 🧪 Validation Methodology

* Each method evaluated over **multiple runs (10+)**
* Different random seeds used
* Results reported as:

```text
Mean ± Standard Deviation
```

👉 Ensures reliable and unbiased results

---

## 🎨 Streamlit Dashboard Features

### ⚡ Real-Time Simulation

* Smooth animation of network behavior
* Live scheduling decisions

### 🟢 Energy Visualization

* Green → High energy
* Red → Low energy

### ⚖️ Side-by-Side Comparison

* Round Robin vs DQN

### 📈 Live Graphs

* Energy trends over time

### 📊 Advanced Metrics

* Throughput
* Efficiency
* Fairness index
* Energy variance

### 🏆 Leaderboard

* Displays best-performing method

### 🧠 AI Insight Panel

* Explains performance differences

---

## ▶️ How to Run

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 2️⃣ Train Models

```bash
python train_qlearning.py
python train_dqn.py
```

---

### 3️⃣ Evaluate Models

```bash
python evaluate.py
```

---

### 4️⃣ Run Dashboard

```bash
streamlit run app.py
```

---

## 📈 Expected Results

| Method      | Performance |
| ----------- | ----------- |
| Round Robin | Lowest      |
| Q-Learning  | Moderate    |
| DQN         | Best        |

---

## 🔥 Key Contributions

* Energy-aware scheduling using RL
* Comparison with traditional baseline
* Real-time visualization dashboard
* Advanced performance metrics
* Scalable deep learning approach

---

## 🚀 Future Work

* Multi-hop communication
* Real-world datasets
* Graph Neural Networks (GNN)
* Multi-agent RL

---

## 🎤 Viva Explanation (Simple)

👉
“This project uses reinforcement learning to intelligently schedule sensor nodes based on energy levels and network conditions, improving efficiency and extending network lifetime compared to traditional methods.”

---

## 🏆 Conclusion

This project demonstrates that:

👉 **Reinforcement Learning significantly improves energy efficiency and network lifetime in Wireless Sensor Networks.**

--