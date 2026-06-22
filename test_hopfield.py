"""The claims of this repo, asserted on every push.

The headline result -- modern Hopfield retrieval *is* softmax attention --
is a numerical statement, so it should live in CI, not just a notebook.
Run with ``pytest``.
"""

import jax
import jax.numpy as jnp

import hopfield as hp

jax.config.update("jax_enable_x64", True)


def test_retrieval_equals_attention():
    """One step of modern_retrieve matches scaled dot-product attention to
    float64 rounding. This is the whole point of the library."""
    k_p, k_q = jax.random.split(jax.random.PRNGKey(0))
    patterns = jax.random.normal(k_p, (10, 64))
    query = jax.random.normal(k_q, (64,))
    beta = 1.0 / jnp.sqrt(64)

    _, _, diff = hp.verify_equivalence(patterns, query, beta)
    assert diff < 1e-12


def test_classical_recovers_stored_pattern():
    """A stored attractor is a fixed point: a lightly corrupted cue slides
    back to the original under synchronous dynamics."""
    k_pat, k_noise = jax.random.split(jax.random.PRNGKey(1))
    xi = jnp.sign(jax.random.normal(k_pat, (3, 100)))
    W = hp.hebbian_store(xi)

    flip = jax.random.bernoulli(k_noise, 0.10, shape=(100,))
    cue = jnp.where(flip, -xi[0], xi[0])
    final, _ = hp.sync_update(W, cue, n_steps=5)

    overlap = jnp.mean(final == xi[0])
    assert overlap > 0.99


def test_modern_retrieval_is_a_fixed_point():
    """Querying with a stored pattern returns (essentially) that pattern:
    at high beta the softmax concentrates on the matching memory."""
    patterns = jax.random.normal(jax.random.PRNGKey(2), (8, 32))
    retrieved = hp.modern_retrieve(patterns, patterns[3], beta=10.0, n_steps=1)
    assert jnp.linalg.norm(retrieved - patterns[3]) < 1e-3


def test_energy_gradient_is_the_update_field():
    """The classical update rule is gradient descent on the energy:
    grad_s E(W, s) = -W s."""
    W = hp.hebbian_store(jnp.sign(jax.random.normal(jax.random.PRNGKey(3), (4, 20))))
    s = jax.random.normal(jax.random.PRNGKey(4), (20,))
    grad_E = jax.grad(hp.energy, argnums=1)(W, s)
    assert jnp.allclose(grad_E, -W @ s, atol=1e-10)


def test_batched_retrieval_matches_single():
    """vmap is a no-op on the numerics: fast_retrieve over a batch equals
    looping modern_retrieve one query at a time."""
    k_p, k_q = jax.random.split(jax.random.PRNGKey(5))
    patterns = jax.random.normal(k_p, (16, 48))
    queries = jax.random.normal(k_q, (50, 48))
    beta = 1.0 / jnp.sqrt(48)

    batched = hp.fast_retrieve(patterns, queries, beta, 1)
    looped = jnp.stack([hp.modern_retrieve(patterns, q, beta, 1) for q in queries])
    assert jnp.allclose(batched, looped, atol=1e-10)


def test_capacity_ordering():
    """Modern capacity dwarfs classical for any nontrivial N."""
    assert hp.capacity_modern(50, beta=8.0) > hp.capacity_classical(50)
