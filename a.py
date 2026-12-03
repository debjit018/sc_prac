# Q23 (a): Check whether a fuzzy set (ordered elements + membership values) is convex
#
# Definition: A is convex  <=>  mu(x_j) >= min(mu(x_i), mu(x_k)) for all x_i < x_j < x_k
# Equivalent: every alpha-cut of A is an interval (contiguous); memberships rise then fall.

def read_fuzzy_set():
    xs = list(map(float, input("Enter the elements in increasing order (space separated): ").split()))
    mus = list(map(float, input("Enter the membership values (space separated): ").split()))
    if len(xs) != len(mus):
        raise ValueError("Number of elements and membership values must be equal")
    if any(xs[i] >= xs[i + 1] for i in range(len(xs) - 1)):
        raise ValueError("Elements must be in strictly increasing order")
    if any(m < 0 or m > 1 for m in mus):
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
        cut = "{" + ", ".join(f"{x:g}" for x, m in zip(xs, mus) if m >= alpha) + "}"
        idx = [i for i, m in enumerate(mus) if m >= alpha]
        contiguous = idx == list(range(idx[0], idx[-1] + 1))
        print(f"  alpha = {alpha:.2f}: {cut} -> {'interval' if contiguous else 'NOT an interval'}")

xs, mus = read_fuzzy_set()
print("\nFuzzy set A = {" + ", ".join(f"{m:g}/{x:g}" for x, m in zip(xs, mus)) + "}")
print("Alpha-cuts:")
alpha_cuts(xs, mus)
convex, triple = check_convex(xs, mus)
if convex:
    print("Result: A is a CONVEX fuzzy set")
else:
    i, j, k = triple
    print(f"Violation: x{i+1}={xs[i]:g} < x{j+1}={xs[j]:g} < x{k+1}={xs[k]:g} but "
          f"mu(x{j+1})={mus[j]:g} < min({mus[i]:g}, {mus[k]:g}) = {min(mus[i], mus[k]):g}")
    print("Result: A is a NON-CONVEX fuzzy set")
