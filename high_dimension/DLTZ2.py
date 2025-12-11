
import numpy as np

# ----- Define DTLZ2 components -----
def g_term(x):
    """Helper function for the g(x) term."""
    return np.sum((x[1:] - 0.5) ** 2)

def f1(x):
    """First objective of DTLZ2 (5D, 2 objectives)."""
    x = np.asarray(x)
    g = g_term(x)
    return (1 + g) * np.cos(0.5 * np.pi * x[0])

def f2(x):
    """Second objective of DTLZ2 (5D, 2 objectives)."""
    x = np.asarray(x)
    g = g_term(x)
    return (1 + g) * np.sin(0.5 * np.pi * x[0])

