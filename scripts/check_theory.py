"""Checks every formula of the analysis of the prior strength on random evidence vectors in double precision, with
2 to 20 classes and a total evidence from about 0.01 to 40,000. Prints the largest error of each formula and
stops with an error if one of them does not hold.
"""

import numpy as np

rng, worst = np.random.default_rng(0), {}


def note(name, error, limit=1e-9):
    """Keeps the largest value of error, which must not exceed limit."""
    worst[name] = max(worst.get(name, (-np.inf, 0))[0], float(np.max(error))), limit


for K in range(2, 21):
    n = 2000
    e = rng.gamma(rng.uniform(0.05, 2, (n, 1)), 10 ** rng.uniform(-1, 3, (n, 1)), (n, K)) + 1e-9
    E = e.sum(1)
    q = e / E[:, None]
    top = q.max(1)
    keep = top - 1 / K > 1e-3
    e, E, q, top = e[keep], E[keep], q[keep], top[keep]
    lam = 10 ** rng.uniform(-3, 3, len(E))
    u = K * lam / (E + K * lam)
    p = lambda k: (e + k[:, None]) / (E + K * k)[:, None]
    confidence = lambda k: (E * top + k) / (E + K * k)
    # Proposition 1
    note("p_k = (1 - u) q_k + u / K", abs(p(lam) - (1 - u[:, None]) * q - u[:, None] / K))
    c = 10 ** rng.uniform(-2, 2, len(E))
    note(
        "evidence divided by c gives the same probabilities as a prior strength times c",
        abs((e / c[:, None] + lam[:, None]) / (E / c + K * lam)[:, None] - p(c * lam)),
    )
    curve = np.array([confidence(np.full(len(E), k)) for k in 10.0 ** np.arange(-9, 10)])
    note("the confidence never rises with lambda (largest step)", np.diff(curve, axis=0))
    note("it starts at q_max", abs(confidence(E * 1e-12) - top))
    note("it ends at 1 / K", abs(confidence(E * 1e12) - 1 / K))
    note("the label changes (number of images)", (p(lam).argmax(1) != q.argmax(1)).sum(), 0)
    # Proposition 2
    a = 1 / K + rng.uniform(0.02, 0.98, len(E)) * (top - 1 / K)
    ideal = (top - a) / (top - 1 / K)
    best = E / K * ideal / (1 - ideal)
    note("the confidence at the ideal lambda equals a", abs(confidence(best) - a))
    note("the uncertainty at the ideal lambda equals u*", abs(K * best / (E + K * best) - ideal))
    note(
        "ln lambda* = ln E - ln K + ln(u* / (1 - u*))",
        abs(np.log(best) - np.log(E) + np.log(K) - np.log(ideal / (1 - ideal))),
    )
    note("a = (1 - u*) q_max + u* / K", abs((1 - ideal) * top + ideal / K - a))
    # Proposition 3. The true class has any probabilities f_k (pi_k in the article). The expected Brier score sums
    # p_k^2 - 2 p_k f_k + f_k over the classes.
    f = rng.gamma(rng.uniform(0.1, 3, (len(E), 1)), 1, (len(E), K)) + 1e-12
    f /= f.sum(1, keepdims=True)
    S = (q**2).sum(1) - 1 / K
    U = (q * (q - f)).sum(1) / S
    R = ((f - 1 / K) ** 2).sum(1) - S * (1 - U) ** 2
    score = lambda k, f: (p(k) ** 2 - 2 * p(k) * f + f).sum(1)
    note(
        "expected Brier score = S (u - U)^2 + R + 1 - sum f_k^2 for any f, relative error",
        abs(score(lam, f) - (S * (u - U) ** 2 + R + 1 - (f**2).sum(1))) / (1 + S * U**2),
    )
    note("the second part R is negative by", -R)
    note(
        "R differs from the squared distance between f and the nearest point of the line by",
        abs(R - ((f - 1 / K - (1 - U)[:, None] * (q - 1 / K)) ** 2).sum(1)) / (1 + S * U**2),
    )
    k = 10 ** rng.uniform(-3, 3, len(E))
    rest = lambda k: score(k, f) - (q * (q - 1 / K)).sum(1) * (K * k / (E + K * k) - U) ** 2
    note(
        "Proposition 3, Brier score minus S (u - U)^2 is the same for two values of lambda, relative error",
        abs(rest(lam) - rest(k)) / (1 + S * U**2),
    )
    note("and it is negative by, relative", -rest(lam) / (1 + S * U**2))
    inside = (U > 0.001) & (U < 0.999)
    low = E / K * U / (1 - U)
    s = lambda k: (score(k, f) - score(low, f))[inside]
    with np.errstate(invalid="ignore", divide="ignore"):
        note("the Brier score is lower beside its minimum by", np.maximum(-s(low * 1.01), -s(low / 1.01)))
    # the special case of Proposition 2, in which the evidence is uninformative with the probability u* and the true
    # class follows the proportions otherwise
    f = (1 - ideal[:, None]) * q + ideal[:, None] / K
    note(
        "U equals u* when the true class follows the shares with probability 1 - u*",
        abs((q * (q - f)).sum(1) / S - ideal),
    )
    note("R is then zero", abs(((f - 1 / K) ** 2).sum(1) - S * (1 - ideal) ** 2))
    note("the opinion at the ideal lambda then gives the true probability of every class", abs(p(best) - f))
    # the rule of M-EDL and its meaning
    b0, b1, N, l0 = (
        rng.normal(0, 2, len(E)),
        rng.uniform(0, 5, len(E)),
        rng.normal(0, 1, len(E)),
        10 ** rng.uniform(-1, 0, len(E)),
    )
    k = l0 * np.exp(b0 + b1 * N)
    v = K * k / (E + K * k)
    note(
        "ln(u / (1 - u)) = ln K + ln lambda0 + b0 + b1 N - ln E",
        abs(np.log(v) - np.log1p(-v) - (np.log(K * l0) + b0 + b1 * N - np.log(E))),
        1e-6,
    )

for name, (error, limit) in worst.items():
    print("ok  " if error <= limit else "FAIL", f"{error:9.1e}  {name}")
assert all(error <= limit for error, limit in worst.values())
# Numbers of the text and of Fig. 3(a)
ideal = [round(E / 10 * (u := (1 - 0.9) / (1 - 0.1)) / (1 - u), 6) for E in (80, 800, 2000)]
print("ideal values in Fig. 3(a)", ideal)
assert ideal == [1, 10, 25]
