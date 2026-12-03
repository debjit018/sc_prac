# Q23 (a): Check whether a fuzzy set (ordered elements + membership values) is convex
# Works on Python 2.7 and Python 3
#
# Definition: A is convex  <=>  mu(x_j) >= min(mu(x_i), mu(x_k)) for all x_i < x_j < x_k
# Equivalent: every alpha-cut of A is an interval (contiguous); memberships rise then fall.
from __future__ import print_function

try:
    read_line = raw_input          # Python 2
except NameError:
    read_line = input              # Python 3

def read_fuzzy_set():
    xs = [float(v) for v in read_line("Enter the elements in increasing order (space separated): ").split()]
    mus = [float(v) for v in read_line("Enter the membership values (space separated): ").split()]
    if len(xs) != len(mus):
        raise ValueError("Number of elements and membership values must be equal")
    for i in range(len(xs) - 1):
        if xs[i] >= xs[i + 1]:
            raise ValueError("Elements must be in strictly increasing order")
    for m in mus:
        if m < 0 or m > 1:
            raise ValueError("Membership values must lie in [0, 1]")
    return xs, mus

def check_convex(xs, mus):
    """Return (True, None) if convex, else (False, (i, j, k)) for the first violating triple."""
    n = len(mus)
    for j in range(1, n - 1):
        left_max = max(mus[:j])                 # best mu(x_i) with i < j
        right_max = max(mus[j + 1:])            # best mu(x_k) with k > j
        if mus[j] < min(left_max, right_max):   # a "dip" below both sides
            i = mus.index(left_max)
            k = j + 1 + mus[j + 1:].index(right_max)
            return False, (i, j, k)
    return True, None

def alpha_cuts(xs, mus):
    for alpha in sorted(set(m for m in mus if m > 0)):
        members = ["{:g}".format(x) for x, m in zip(xs, mus) if m >= alpha]
        idx = [i for i, m in enumerate(mus) if m >= alpha]
        contiguous = (idx == list(range(idx[0], idx[-1] + 1)))
        if contiguous:
            status = "interval"
        else:
            status = "NOT an interval"
        print("  alpha = {:.2f}: {{{}}} -> {}".format(alpha, ", ".join(members), status))

xs, mus = read_fuzzy_set()
pairs = ["{:g}/{:g}".format(m, x) for x, m in zip(xs, mus)]
print("\nFuzzy set A = {" + ", ".join(pairs) + "}")
print("Alpha-cuts:")
alpha_cuts(xs, mus)
convex, triple = check_convex(xs, mus)
if convex:
    print("Result: A is a CONVEX fuzzy set")
else:
    i, j, k = triple
    print("Violation: x{}={:g} < x{}={:g} < x{}={:g} but mu(x{})={:g} < min({:g}, {:g}) = {:g}".format(
        i + 1, xs[i], j + 1, xs[j], k + 1, xs[k], j + 1, mus[j], mus[i], mus[k], min(mus[i], mus[k])))
    print("Result: A is a NON-CONVEX fuzzy set")
