# Q23 (b): Single-layer perceptron applied to XOR - training behaviour
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
t = np.array([0, 1, 1, 0])                      # XOR targets
step = lambda net: 1 if net >= 0 else 0

w, b, eta, epochs = np.zeros(2), 0.0, 1, 100
history = []                                    # (w1, w2, b, errors) after each epoch

print("Training a single-layer perceptron on XOR (eta = 1, initial w = [0, 0], b = 0)")
print("\nPattern-by-pattern trace of epoch 1:")
print(f"{'x1':>3} {'x2':>3} {'t':>2} | {'net':>4} {'y':>2} | {'w1':>3} {'w2':>3} {'b':>3}")
for epoch in range(1, epochs + 1):
    errors = 0
    for xi, ti in zip(X, t):
        net = w @ xi + b
        y = step(net)
        if y != ti:
            w += eta * (ti - y) * xi            # w = w + eta (t - y) x
            b += eta * (ti - y)
            errors += 1
        if epoch == 1:
            print(f"{xi[0]:>3} {xi[1]:>3} {ti:>2} | {net:>4g} {y:>2} | {w[0]:>3g} {w[1]:>3g} {b:>3g}")
    history.append((w[0], w[1], b, errors))

print(f"\n{'Epoch':>5} | {'w1':>3} {'w2':>3} {'b':>3} | {'Errors in epoch':>15}")
print("-" * 36)
for e, (w1, w2, bb, err) in enumerate(history[:10], 1):
    print(f"{e:>5} | {w1:>3g} {w2:>3g} {bb:>3g} | {err:>15}")
print("  ...")

errs = [h[3] for h in history]
print(f"\nAfter {epochs} epochs: minimum errors in any epoch = {min(errs)}, maximum = {max(errs)}")
states = [h[:3] for h in history]
for p in range(1, 10):                          # find the repeating period of the weights
    if all(states[i] == states[i - p] for i in range(len(states) - 20, len(states))):
        print(f"The weights repeat every {p} epoch(s): they cycle and NEVER converge.")
        break

print("\nOutputs with the final weights:")
print(" x1 x2 | target | output")
for xi, ti in zip(X, t):
    print(f"  {xi[0]}  {xi[1]} |   {ti}    |   {step(w @ xi + b)}")

# Best that ANY single straight line can do on XOR (search over a grid of lines)
best = 0
for w1 in np.arange(-3, 3.5, 0.5):
    for w2 in np.arange(-3, 3.5, 0.5):
        for bb in np.arange(-3, 3.5, 0.5):
            best = max(best, sum(step(w1 * a + w2 * c + bb) == ti for (a, c), ti in zip(X, t)))
print(f"\nBest accuracy of ANY single line on XOR (grid search): {best}/4 = {best * 25}%")
