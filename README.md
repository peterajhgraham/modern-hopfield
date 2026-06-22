# modern-hopfield

Modern Hopfield networks and Transformer attention are the same operation.
This shows it, in ~150 lines of JAX.

![attention equals Hopfield retrieval](figures/attention_equivalence.png)

Two functions, one written as an associative memory and one as an attention
layer, given identical inputs. The max difference in float64 is `4e-16`, the
last bit. `test_hopfield.py` asserts it on every push.

## the equivalence

Modern Hopfield update (Ramsauer et al. 2020):

$$
\mathbf{s}_{t+1} \;=\; X^{\top}\,\mathrm{softmax}\!\bigl(\beta\, X\, \mathbf{s}_{t}\bigr)
$$

Scaled dot-product attention (Vaswani et al. 2017):

$$
\mathrm{Attention}(Q, K, V) \;=\; V^{\top}\,\mathrm{softmax}\!\bigl(K Q / \sqrt{d}\bigr)
$$

Same expression under $K = V = X$, $Q = \mathbf{s}_t$, $\beta = 1/\sqrt{d}$. A
Transformer head retrieving from its context is performing one step of Hopfield
fixed-point iteration: the stored memories are the keys and values, the query
is the query.

## the code

All in `hopfield.py`:

- **classical Hopfield**: `hebbian_store`, `energy`, `async_update`, `sync_update`
- **modern Hopfield**: `modern_store`, `modern_energy`, `modern_retrieve`
- **attention + proof**: `attention`, `verify_equivalence`
- **batched retrieval**: `fast_retrieve = jit(vmap(modern_retrieve))`, no rewrite

Both update rules are just `jax.grad` of an energy, batching is `vmap`, and
`jit` compiles the lot. That is the whole reason it is in JAX.

## run

```bash
pip install -r requirements.txt
pytest                        # check the equivalence
jupyter notebook demo.ipynb   # reproduce the figures
```

## references

- Hopfield (1982). *Neural networks and physical systems with emergent
  collective computational abilities.* PNAS 79(8).
- Ramsauer et al. (2020). *Hopfield Networks is All You Need.* arXiv:2008.02217.

MIT.
