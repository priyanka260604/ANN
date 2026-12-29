import math
import random
import csv
import urllib.request

# Download UCI Iris dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
urllib.request.urlretrieve(url, "iris.data")

# Read dataset
X, Y = [], []
classes = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

with open("iris.data") as f:
    for row in csv.reader(f):
        if len(row) == 5 and row[4] in classes:
            X.append([float(v) for v in row[:4]])
            Y.append(classes.index(row[4]))

# Shuffle and split
random.seed(10)
data = list(zip(X, Y))
random.shuffle(data)
train, test = data[:120], data[120:]

# Initialize network: 4 input, 6 hidden, 3 output
W1 = [[random.uniform(-0.5, 0.5) for _ in range(6)] for _ in range(4)]
W2 = [[random.uniform(-0.5, 0.5) for _ in range(3)] for _ in range(6)]
b1, b2 = [0]*6, [0]*3
lr = 0.05

def sigmoid(x):
    return 1 / (1 + math.exp(-max(-500, min(500, x))))

def forward(x):
    h = [sigmoid(sum(x[i]*W1[i][j] for i in range(4)) + b1[j]) for j in range(6)]
    o = [sigmoid(sum(h[i]*W2[i][j] for i in range(6)) + b2[j]) for j in range(3)]
    return h, o

# Training using backpropagation
losses = []

for epoch in range(500):
    total = 0
    random.shuffle(train)

    for x, target in train:
        h, o = forward(x)
        t = [int(i == target) for i in range(3)]
        total += sum((t[j]-o[j])**2 for j in range(3))/3

        d2 = [(t[j]-o[j])*o[j]*(1-o[j]) for j in range(3)]
        d1 = [h[i]*(1-h[i])*sum(d2[j]*W2[i][j] for j in range(3)) for i in range(6)]

        for i in range(6):
            for j in range(3):
                W2[i][j] += lr*d2[j]*h[i]
        for j in range(3):
            b2[j] += lr*d2[j]

        for i in range(4):
            for j in range(6):
                W1[i][j] += lr*d1[j]*x[i]
        for j in range(6):
            b1[j] += lr*d1[j]

    losses.append(total/len(train))

    if (epoch+1) % 100 == 0:
        print("Epoch:", epoch+1, "Loss:", round(losses[-1], 4))

# Display final weights
print("\nFinal W1:", W1)
print("\nFinal W2:", W2)
print("\nFinal Biases:", b1, b2)

# Testing
correct = 0
print("\nActual vs Predicted")

for x, target in test:
    _, o = forward(x)
    prediction = o.index(max(o))
    print(classes[target], "->", classes[prediction])
    if prediction == target:
        correct += 1

print("\nAccuracy:", round(correct/len(test)*100, 2), "%")

# Learning curve saved as CSV for plotting
with open("learning_curve.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Epoch", "Loss"])
    writer.writerows(enumerate(losses, 1))

print("\nLearning curve data saved in learning_curve.csv")