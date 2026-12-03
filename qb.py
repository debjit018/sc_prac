# Q23 (b): Single-layer perceptron applied to XOR - training behaviour
# Works on Python 2.7 and Python 3
from __future__ import print_function
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
t = np.array([0, 1, 1, 0])                      # XOR targets

def step(net):
    if net >= 0:
        return 1
    return 0

w = np.zeros(2)
b = 0.0
eta = 1
epochs = 100
history = []                                    # (w1, w2, b, errors) after each epoch

print("Training a single-layer perceptron on XOR (eta = 1, initial w = [0, 0], b = 0)")
print("\nPattern-by-pattern trace of epoch 1:")
print("{:>3} {:>3} {:>2} | {:>4} {:>2} | {:>3} {:>3} {:>3}".format("x1", "x2", "t", "net", "y", "w1", "w2", "b"))
for epoch in range(1, epochs + 1):
    errors = 0
    for xi, ti in zip(X, t):
        net = np.dot(w, xi) + b
        y = step(net)
        if y != ti:
            w = w + eta * (ti - y) * xi         # w = w + eta (t - y) x
            b = b + eta * (ti - y)
            errors += 1
        if epoch == 1:
            print("{:>3} {:>3} {:>2} | {:>4g} {:>2} | {:>3g} {:>3g} {:>3g}".format(
                int(xi[0]), int(xi[1]), int(ti), float(net), y, float(w[0]), float(w[1]), float(b)))
    history.append((w[0], w[1], b, errors))

print("\n{:>5} | {:>3} {:>3} {:>3} | {:>15}".format("Epoch", "w1", "w2", "b", "Errors in epoch"))
print("-" * 36)
for e in range(10):
    w1, w2, bb, err = history[e]
    print("{:>5} | {:>3g} {:>3g} {:>3g} | {:>15}".format(e + 1, float(w1), float(w2), float(bb), err))
print("  ...")

errs = [h[3] for h in history]
print("\nAfter {} epochs: minimum errors in any epoch = {}, maximum = {}".format(epochs, min(errs), max(errs)))
states = [h[:3] for h in history]
for p in range(1, 10):                          # find the repeating period of the weights
    if all(states[i] == states[i - p] for i in range(len(states) - 20, len(states))):
        print("The weights repeat every {} epoch(s): they cycle and NEVER converge.".format(p))
        break

print("\nOutputs with the final weights:")
print(" x1 x2 | target | output")
for xi, ti in zip(X, t):
    print("  {}  {} |   {}    |   {}".format(int(xi[0]), int(xi[1]), int(ti), step(np.dot(w, xi) + b)))

# Best that ANY single straight line can do on XOR (search over a grid of lines)
best = 0
for w1 in np.arange(-3, 3.5, 0.5):
    for w2 in np.arange(-3, 3.5, 0.5):
        for bb in np.arange(-3, 3.5, 0.5):
            correct = 0
            for xi, ti in zip(X, t):
                if step(w1 * xi[0] + w2 * xi[1] + bb) == ti:
                    correct += 1
            best = max(best, correct)
print("\nBest accuracy of ANY single line on XOR (grid search): {}/4 = {}%".format(best, best * 25))
