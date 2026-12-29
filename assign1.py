import csv
import random

# Parameters
learning_rate = 0.1
epochs = 10
n = 8

# Read training data
training_data = []

with open("data.csv", "r") as file:
    reader = csv.reader(file)

    for row in reader:
        if len(row) == 9:
            training_data.append([int(x) for x in row])

# Initialize weights and bias
weights = [random.uniform(-0.5, 0.5) for i in range(n)]
bias = 0.0

# Training
for epoch in range(epochs):

    for row in training_data:

        inputs = row[:8]
        target = row[8]

        # Calculate output
        output = bias

        for i in range(n):
            output = output + inputs[i] * weights[i]

        # Calculate error
        error = target - output

        # Update weights
        for i in range(n):
            weights[i] = weights[i] + learning_rate * error * inputs[i]

        # Update bias
        bias = bias + learning_rate * error

    print("Epoch", epoch + 1, "completed")

# Read test data
test_data = []

with open("test.csv", "r") as file:
    reader = csv.reader(file)

    for row in reader:
        if len(row) == 8:
            test_data.append([int(x) for x in row])

# Testing
print("\nPredicted Class Labels:")

for row in test_data:

    output = bias

    for i in range(n):
        output = output + row[i] * weights[i]

    if output >= 0.5:
        prediction = 1
    else:
        prediction = 0

    print(prediction)