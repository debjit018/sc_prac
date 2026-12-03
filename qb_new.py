# -*- coding: utf-8 -*-
# Python 2.7.17
# Part (b): Apply a single-layer perceptron to XOR and display training behaviour.


def step_activation(net_input):
    return 1 if net_input >= 0.0 else 0


def train_perceptron_xor(epochs=10, lr=0.1, w1=0.0, w2=0.0, bias=0.0):
    # Truth table for XOR: (x1, x2) -> target
    dataset = [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
    ]

    print "=== Single-Layer Perceptron Training on XOR (Python 2.7.17) ==="
    print "Learning rate = %.4f, Epochs = %d" % (lr, epochs)
    print "Initial weights: w1 = %.4f, w2 = %.4f, bias = %.4f\n" % (w1, w2, bias)

    for epoch in range(1, epochs + 1):
        errors_in_epoch = 0
        print "--- Epoch %d ---" % epoch
        print "%-10s %-8s %-8s %-8s %-18s %-18s" % (
            "(x1, x2)", "Target", "Net", "Pred", "Updated (w1,w2)", "Updated Bias"
        )

        for x1, x2, target in dataset:
            net = w1 * x1 + w2 * x2 + bias
            pred = step_activation(net)
            err = target - pred

            if err != 0:
                errors_in_epoch += 1
                w1 = w1 + lr * err * x1
                w2 = w2 + lr * err * x2
                bias = bias + lr * err

            print "%-10s %-8d %-8.4f %-8d (%+.2f, %+.2f)      %+.4f" % (
                "(%d, %d)" % (x1, x2), target, net, pred, w1, w2, bias
            )

        accuracy = ((4 - errors_in_epoch) / 4.0) * 100.0
        print "Epoch %d Summary: Misclassified = %d/4 | Accuracy = %.1f%%\n" % (
            epoch, errors_in_epoch, accuracy
        )


def main():
    epochs = int(raw_input("Enter number of epochs: "))
    lr = float(raw_input("Enter learning rate: "))
    w1 = float(raw_input("Enter initial w1: "))
    w2 = float(raw_input("Enter initial w2: "))
    bias = float(raw_input("Enter initial bias: "))
    print ""
    train_perceptron_xor(epochs=epochs, lr=lr, w1=w1, w2=w2, bias=bias)


if __name__ == "__main__":
    main()
