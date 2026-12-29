
import math

# Input vector
X = [0.52, 0.12]

# Initial weights
W = [
    [0.27, 0.81],
    [0.42, 0.70],
    [0.43, 0.21]
]

# Learning rate
alpha = 0.5

# Calculate Euclidean distances
distances = []

for i in range(3):
    d = math.sqrt(
        (X[0] - W[i][0])**2 +
        (X[1] - W[i][1])**2
    )
    distances.append(d)
    print("Distance W", i+1, "=", round(d, 4))

# Find winning neuron
winner = distances.index(min(distances))

print("\nWinning Neuron: W", winner+1)

# Update winning neuron's weights
for j in range(2):
    W[winner][j] = W[winner][j] + alpha * (
        X[j] - W[winner][j]
    )

# Display updated weights
print("\nUpdated Weights:")

for i in range(3):
    print("W", i+1, "=", W[i])

print("\nKohonen Network Completed!")