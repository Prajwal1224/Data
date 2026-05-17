import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("bubble_output.txt")

N = df["N"]
seq = df["SEQ"]
par = df["PAR"]
speedup = df["SPEEDUP"]

if "EFFICIENCY" in df.columns:
        efficiency = df["EFFICIENCY"]
else:
        cores = int(df["CORES"].iloc[0]) if "CORES" in df.columns else 4
        efficiency = speedup / cores

# ================= GRAPH 1 =================
# Sequential vs Parallel Time

plt.figure(figsize=(8,5))

plt.plot(N, seq,
         marker='o',
         label='Sequential Bubble Sort')

plt.plot(N, par,
         marker='o',
         label='Parallel Bubble Sort')

plt.xlabel("Input Size")
plt.ylabel("Execution Time (sec)")
plt.title("Sequential vs Parallel Bubble Sort")

plt.xticks(N)
plt.legend()
plt.grid()

plt.show()

# ================= GRAPH 2 =================
# Speedup Graph

plt.figure(figsize=(8,5))

plt.plot(N,
         speedup,
         marker='o')

plt.xlabel("Input Size")
plt.ylabel("Speedup")
plt.title("Bubble Sort Speedup")

plt.xticks(N)
plt.grid()

plt.show()

# ================= GRAPH 3 =================
# Efficiency Graph

plt.figure(figsize=(8,5))

plt.plot(N,
         efficiency,
         marker='o')

plt.xlabel("Input Size")
plt.ylabel("Efficiency")
plt.title("Parallel Efficiency")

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
        label='Sequential')

plt.bar([i + bar_width for i in index],
        par,
        bar_width,
        label='Parallel')

plt.xlabel('Input Size')
plt.ylabel('Execution Time (sec)')
plt.title('Bubble Sort Performance Comparison')

plt.xticks([i + bar_width/2 for i in index], N)

plt.legend()
plt.grid()

plt.show()

# g++ -fopenmp main.cpp -o bubble
# ./bubble
