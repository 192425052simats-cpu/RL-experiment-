import random
import math
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Problem Setup
# -----------------------------
prices = [10, 15, 20, 25, 30]          # 5 price points
conversion_probs = [0.30, 0.25, 0.20, 0.15, 0.10]  # true (unknown) probabilities
T = 2000                              # number of time steps
optimal_price = 20

# -----------------------------
# Environment Simulation
# -----------------------------
def get_revenue(price_index):
    """Simulate customer response"""
    if random.random() < conversion_probs[price_index]:
        return prices[price_index]
    else:
        return 0

# -----------------------------
# ε-Greedy Algorithm
# -----------------------------
def epsilon_greedy(epsilon=0.1):
    Q = [0] * len(prices)
    N = [0] * len(prices)
    total_revenue = []
    revenue_sum = 0

    for t in range(T):
        if random.random() < epsilon:
            i = random.randint(0, len(prices) - 1)
        else:
            i = Q.index(max(Q))

        revenue = get_revenue(i)
        revenue_sum += revenue

        N[i] += 1
        Q[i] += (revenue - Q[i]) / N[i]

        total_revenue.append(revenue_sum)

    return total_revenue, N

# -----------------------------
# UCB Algorithm
# -----------------------------
def ucb(c=2):
    Q = [0] * len(prices)
    N = [0] * len(prices)
    total_revenue = []
    revenue_sum = 0

    for t in range(1, T + 1):
        ucb_values = []

        for i in range(len(prices)):
            if N[i] == 0:
                ucb_values.append(float('inf'))
            else:
                ucb_values.append(Q[i] + c * math.sqrt(math.log(t) / N[i]))

        i = ucb_values.index(max(ucb_values))
        revenue = get_revenue(i)
        revenue_sum += revenue

        N[i] += 1
        Q[i] += (revenue - Q[i]) / N[i]

        total_revenue.append(revenue_sum)

    return total_revenue, N

# -----------------------------
# Thompson Sampling Algorithm
# -----------------------------
def thompson_sampling():
    alpha = [1] * len(prices)
    beta = [1] * len(prices)
    total_revenue = []
    revenue_sum = 0
    N = [0] * len(prices)

    for t in range(T):
        samples = [random.betavariate(alpha[i], beta[i]) for i in range(len(prices))]
        i = samples.index(max(samples))

        revenue = get_revenue(i)
        revenue_sum += revenue
        N[i] += 1

        if revenue > 0:
            alpha[i] += 1
        else:
            beta[i] += 1

        total_revenue.append(revenue_sum)

    return total_revenue, N

# -----------------------------
# Run Experiments
# -----------------------------
eg_revenue, eg_count = epsilon_greedy()
ucb_revenue, ucb_count = ucb()
ts_revenue, ts_count = thompson_sampling()

# -----------------------------
# Plot Cumulative Revenue
# -----------------------------
plt.figure()
plt.plot(eg_revenue, label="ε-Greedy")
plt.plot(ucb_revenue, label="UCB")
plt.plot(ts_revenue, label="Thompson Sampling")
plt.xlabel("Time Steps")
plt.ylabel("Cumulative Revenue")
plt.title("Cumulative Revenue Comparison")
plt.legend()
plt.show()

# -----------------------------
# Price Selection Distribution
# -----------------------------
x = np.arange(len(prices))
width = 0.25

plt.figure()
plt.bar(x - width, eg_count, width, label="ε-Greedy")
plt.bar(x, ucb_count, width, label="UCB")
plt.bar(x + width, ts_count, width, label="Thompson Sampling")

plt.xlabel("Price Points")
plt.ylabel("Selection Count")
plt.xticks(x, prices)
plt.title("Price Selection Frequency")
plt.legend()
plt.show()

# -----------------------------
# Print Numerical Summary
# -----------------------------
print("Final Revenue Summary:")
print("ε-Greedy:", eg_revenue[-1])
print("UCB:", ucb_revenue[-1])
print("Thompson Sampling:", ts_revenue[-1])
