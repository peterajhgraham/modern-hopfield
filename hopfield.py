"""Classical and modern Hopfield networks in JAX.

The central claim, due to Ramsauer et al. (2020), is that the update rule of
the modern (continuous) Hopfield network is identical to softmax attention.
Not analogous: identical. ``verify_equivalence`` is the empirical proof. It
runs both on the same inputs and reports the max absolute difference, which
sits at float64 rounding (~1e-15) when ``jax_enable_x64`` is set, and at
float32 rounding (~1e-7) otherwise.

References
----------
Hopfield (1982)        Neural networks and physical systems with emergent
                       collective computational abilities. PNAS 79(8).
Ramsauer et al. (2020) Hopfield Networks is All You Need. arXiv:2008.02217.
"""

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# 1.  CLASSICAL HOPFIELD NETWORK  (Hopfield, 1982)
# ---------------------------------------------------------------------------

def hebbian_store(patterns: jnp.ndarray) -> jnp.ndarray:
    """Store ``patterns`` via Hebbian learning: ``W = X^T X / N``, zero diagonal.

    "Neurons that fire together wire together": each pattern strengthens the
    synapse between every pair of co-active units. The whole sum is a single
    matmul, no Python loop over patterns. Zeroing the diagonal stops a unit
    from biasing itself.

    Args:
        patterns: ``(M, N)`` array of ``M`` binary (+/-1) patterns.
    Returns:
        ``(N, N)`` symmetric weight matrix with zero diagonal.
    """
    M, N = patterns.shape
    W = patterns.T @ patterns / N
    return W - jnp.diag(jnp.diag(W))


def energy(W: jnp.ndarray, state: jnp.ndarray) -> jnp.ndarray:
    """Classical Hopfield energy ``E(s) = -1/2 s^T W s``.

    Stored patterns sit at local minima (attractors) of this surface;
    retrieval is descent into the nearest basin. The gradient
    ``jax.grad(energy, 1)(W, s) = -W s`` is the local field that both update
    rules below discretize.
    """
    return -0.5 * state @ W @ state


def async_update(W, state, key, n_steps):
    """Asynchronous Glauber dynamics: ``s_i <- sign(sum_j W_ij s_j)``.

    Pick a unit at random and flip it to align with its local field. Energy
    is monotonically non-increasing, so this always converges (no two-cycles)
    -- the biologically realistic update, since neurons don't fire in
    lockstep. Indices are pre-sampled and walked with ``lax.scan``; the
    functional ``.at[i].set(...)`` traces cleanly under ``jit``.
    """
    N = state.shape[0]
    indices = jax.random.randint(key, (n_steps,), 0, N)

    def step(s, i):
        new = jnp.where(W[i] @ s >= 0, 1.0, -1.0)
        return s.at[i].set(new), None

    final, _ = jax.lax.scan(step, state, indices)
    return final


def sync_update(W, state, n_steps):
    """Synchronous update ``s_{t+1} = sign(W s_t)``.

    All units update at once: faster than the async version and a natural
    ``lax.scan``, but it can land in a length-2 limit cycle. For well-stored
    patterns it converges in one or two steps. The full trajectory is
    returned so callers can plot energy over time without re-running.
    """
    def step(s, _):
        s = jnp.sign(W @ s)
        s = jnp.where(s == 0, 1.0, s)          # break sign(0) ties to +1
        return s, s

    final, trajectory = jax.lax.scan(step, state, None, length=n_steps)
    return final, trajectory


# ---------------------------------------------------------------------------
# 2.  MODERN (CONTINUOUS) HOPFIELD NETWORK  (Ramsauer et al., 2020)
# ---------------------------------------------------------------------------

def modern_store(patterns: jnp.ndarray) -> jnp.ndarray:
    """In the modern formulation the patterns *are* the weight matrix.

    There is no Hebbian outer-product step. Instead of compressing ``M``
    patterns into one ``N x N`` matrix (and inheriting its ``0.14 N`` capacity
    ceiling), we keep all ``M`` patterns explicitly and retrieve via softmax;
    capacity becomes exponential in ``N``. The stored memories serve directly
    as the keys and values of an attention layer.

    Returns ``patterns`` unchanged. The function exists to keep the API
    parallel to ``hebbian_store`` and to mark the shift in viewpoint.
    """
    return patterns


def modern_energy(patterns, state, beta):
    """Modern Hopfield energy (Ramsauer et al. 2020, Eq. 3)::

        E(s) = -beta^{-1} log sum_mu exp(beta xi_mu^T s) + 1/2 s^T s

    The log-sum-exp ("softmax energy") replaces the classical net's ``O(N)``
    broad basins with exponentially many narrow ones. ``beta`` controls basin
    sharpness: large ``beta`` retrieves a single pattern crisply, small
    ``beta`` blends nearby memories. ``logsumexp`` is autodiff-safe, and
    ``jax.grad(modern_energy, 1)`` recovers ``state - X^T softmax(...)``, the
    residual of one ``modern_retrieve`` step.
    """
    return (-jax.scipy.special.logsumexp(beta * patterns @ state) / beta
            + 0.5 * state @ state)


def modern_retrieve(patterns, query, beta, n_steps=1):
    """Fixed-point iteration for modern Hopfield retrieval.

    Ramsauer et al. (2020), Eq. 4, with ``X = patterns``::

        s_{t+1} = X^T softmax(beta * X s_t)

    This is softmax attention. Under ``K = V = patterns``, ``Q = query``, and
    ``beta = 1 / sqrt(d)`` it becomes ``Attention(Q, K, V) = V^T softmax(K Q /
    sqrt(d))``. A Transformer head retrieving from its context is performing
    exactly one step of this iteration: the stored memories are the keys and
    values, the query is the query. One step suffices for well-separated
    memories -- which is why Transformers don't iterate -- but more steps help
    on noisy or ambiguous queries. See ``verify_equivalence`` for the check.
    """
    def step(s, _):
        attn = jax.nn.softmax(beta * patterns @ s)
        return patterns.T @ attn, None

    final, _ = jax.lax.scan(step, query, None, length=n_steps)
    return final


def capacity_classical(n_neurons):
    """Classical capacity (Amit-Gutfreund-Sompolinsky 1985): about
    ``0.138 N`` random binary patterns before retrieval collapses into
    spurious mixed states."""
    return 0.138 * n_neurons


def capacity_modern(n_neurons, beta):
    """Modern capacity (Ramsauer et al. 2020, Thm. 3): exponential in ``N``,
    roughly ``(1/2) 4^(N/2)`` patterns with well-separated attractors. This
    headroom is what makes a single attention head useful as long-term
    memory. The bound is independent of ``beta`` in the well-separated
    regime, so the argument is accepted but unused."""
    del beta
    return 0.5 * 4.0 ** (n_neurons / 2)


# ---------------------------------------------------------------------------
# 3.  VMAPPED BATCH RETRIEVAL
# ---------------------------------------------------------------------------
#
# Retrieving many queries at once needs no rewrite: compose vmap with jit.
# in_axes marks query as the batched argument; static_argnums marks n_steps
# as a compile-time constant.

batch_retrieve = jax.vmap(modern_retrieve, in_axes=(None, 0, None, None))
fast_retrieve = jax.jit(batch_retrieve, static_argnums=(3,))


# ---------------------------------------------------------------------------
# 4.  ATTENTION EQUIVALENCE
# ---------------------------------------------------------------------------

def attention(Q, K, V, scale=None):
    """Scaled dot-product attention for a single query:
    ``V^T softmax(scale * K Q)``, with ``scale = 1/sqrt(d)`` by default. With
    ``K = V`` and ``scale = beta`` this is one step of ``modern_retrieve``."""
    if scale is None:
        scale = 1.0 / jnp.sqrt(K.shape[-1])
    return V.T @ jax.nn.softmax(scale * K @ Q)


def verify_equivalence(patterns, query, beta):
    """Run one step of ``modern_retrieve`` and one ``attention`` call on the
    same inputs and return both outputs plus their max absolute difference.
    The difference is at last-bit rounding (~1e-7 in float32, ~1e-15 in
    float64) -- the entire claim of Ramsauer et al. (2020) collapsed into a
    single assertion."""
    h = modern_retrieve(patterns, query, beta, n_steps=1)
    a = attention(query, patterns, patterns, scale=beta)
    return h, a, jnp.max(jnp.abs(h - a))
