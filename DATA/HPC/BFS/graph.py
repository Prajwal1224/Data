import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("result.txt")

N = df["N"]
seq = df["BFS_SEQ"]
par = df["BFS_PAR"]
speedup = df["BFS_SPEEDUP"]

CORES = 4

efficiency = speedup / CORES

# ================= GRAPH 1 =================
# Sequential vs Parallel Time

plt.figure(figsize=(8,5))

plt.plot(N, seq, marker='o', label='Sequential BFS')
plt.plot(N, par, marker='o', label='Parallel BFS')

plt.xlabel("Input Size")
plt.ylabel("Execution Time (sec)")
plt.title("Sequential vs Parallel BFS")

plt.xticks(N)
plt.legend()
plt.grid()

plt.show()

# ================= GRAPH 2 =================
# Speedup Graph

plt.figure(figsize=(8,5))

plt.plot(N, speedup, marker='o')

plt.xlabel("Input Size")
plt.ylabel("Speedup")
plt.title("BFS Speedup")

plt.xticks(N)
plt.grid()

plt.show()

# ================= GRAPH 3 =================
# Efficiency Graph

plt.figure(figsize=(8,5))

plt.plot(N, efficiency, marker='o')

plt.xlabel("Input Size")
plt.ylabel("Efficiency")
plt.title("BFS Parallel Efficiency")

plt.xticks(N)
plt.grid()

plt.show()

# ================= GRAPH 4 =================
# Bar Graph Comparison

bar_width = 0.35
index = range(len(N))

plt.figure(figsize=(10,5))

plt.bar(index,
        seq,
        bar_width,
        label='Sequential BFS')

plt.bar([i + bar_width for i in index],
        par,
        bar_width,
        label='Parallel BFS')

plt.xlabel('Input Size')
plt.ylabel('Execution Time (sec)')
plt.title('BFS Performance Comparison')

plt.xticks([i + bar_width / 2 for i in index], N)

plt.legend()
plt.grid()

plt.show()