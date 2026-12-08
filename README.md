# ivon-jax

Improved Variational Online Newton (IVON) optimizer for JAX and Optax, implementing the algorithm introduced in [*Variational Learning is Effective for Large Deep Networks*](https://arxiv.org/abs/2402.17641) (Shen et al., ICML 2024). 

## Installation

Install directly from Git using `pip`:

```bash
pip install git+https://github.com/<username>/ivon-jax.git@<branch-or-tag-or-commit>
```

## Usage

### Train step (without MC samples, `mc_steps=1`)

By default (`mc_steps=1`), each call to `tx.update` computes a single-sample IVON step and perturbs `params` for the next step automatically. Normally just one MC step gives pretty decent results (as per the paper):

```python
import jax
import optax
from ivon import ivon, ivon_mean_params, ivon_sample_params

tx = ivon(
    learning_rate=0.05,
    ess=1000.0,
    key=jax.random.key(0),
)
opt_state = tx.init(params)


@jax.jit
def train_step(params, opt_state, batch):
    loss, grads = jax.value_and_grad(loss_fn)(params, batch)
    updates, opt_state = tx.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss
```

### Train step (with MC samples, `mc_steps > 1`)

When `mc_steps > 1`, `tx.update` accumulates gradients and Hessian estimates across `mc_steps` perturbations of the same mean parameters and applies the outer IVON update on the final MC step:

```python
import jax
import jax.numpy as jnp
import optax
from ivon import ivon

mc_steps = 4
tx = ivon(
    learning_rate=0.05,
    ess=1000.0,
    key=jax.random.key(0),
    mc_steps=mc_steps,
)
opt_state = tx.init(params)


@jax.jit
def train_step(params, opt_state, batch):
    def mc_step(carry, _):
        params, opt_state = carry
        loss, grads = jax.value_and_grad(loss_fn)(params, batch)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return (params, opt_state), loss

    (params, opt_state), losses = jax.lax.scan(
        mc_step, (params, opt_state), xs=None, length=mc_steps
    )
    return params, opt_state, jnp.mean(losses)
```

### Evaluation & Posterior Sampling

Because `params` holds perturbed weights during training, use `ivon_mean_params` to recover the posterior mean or `ivon_sample_params` to draw posterior weight samples at evaluation time:

```python
mean_params = ivon_mean_params(params, opt_state)
sampled_params = ivon_sample_params(jax.random.key(1), params, opt_state)
```

## Development

```bash
uv run --python 3.12 --with-editable ".[dev]" pytest -v
```

## References & Citation

If you use IVON in your work, please cite the original paper:

```bibtex
@inproceedings{shen2024variational,
  title     = {Variational Learning is Effective for Large Deep Networks},
  author    = {Shen, Yuesong and Daheim, Nico and Cong, Bai and Nickl, Peter and Marconi, Gian Maria and Bazan, Clement and Yokota, Rio and Gurevych, Iryna and Cremers, Daniel and Khan, Mohammad Emtiyaz and M{\"o}llenhoff, Thomas},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  pages     = {44665--44686},
  year      = {2024},
  volume    = {235},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://arxiv.org/abs/2402.17641}
}
```

This library also builds on ideas from the experimental Optax implementation [`ysngshn/ivon-optax`](https://github.com/ysngshn/ivon-optax):

```bibtex
@software{shen2024ivonoptax,
  author = {Shen, Yuesong},
  title  = {ivon-optax: Experimental IVON Optimizer in Optax},
  year   = {2024},
  url    = {https://github.com/ysngshn/ivon-optax}
}
```
