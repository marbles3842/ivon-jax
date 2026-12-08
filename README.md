# ivon-jax

**Improved Variational Online Newton (IVON)** optimizer for JAX and Optax, implementing the algorithm from [*Variational Learning is Effective for Large Deep Networks*](https://arxiv.org/abs/2402.17641) (Shen et al., ICML 2024).

IVON is an Optax `GradientTransformation` that learns a diagonal Gaussian posterior over network weights at roughly the same cost as Adam:

- **Standard training loop:** works directly with `optax` and frameworks like **Flax NNX** or plain JAX pytrees — weight perturbation happens automatically inside `tx.update`.
- **Built-in uncertainty:** evaluate at the posterior mean for fast single-pass inference, or average predictions over posterior weight samples for better calibration and uncertainty estimation.
- **Flexible sampling:** supports both single-sample (`mc_steps=1`, default) and multi-sample (`mc_steps > 1`) training.

## Installation

Install directly from Git using `pip`:

```bash
pip install git+https://github.com/marbles3842/ivon-jax.git
```

Or with `uv`:

```bash
uv add "ivon-jax @ git+https://github.com/marbles3842/ivon-jax.git"
```

## Usage

Initialize `ivon` as a standard Optax `GradientTransformation` and plug it into a regular Flax NNX training step (shown below for a classification task). By default (`mc_steps=1`), each update performs a single-sample IVON step and automatically perturbs the weights for the next step.

```python
import jax
import optax
from flax import nnx
from ivon import ivon

model = SomeModel(rngs=nnx.Rngs(0))

# Initialize IVON (ess is typically set to the training set size N, or a multiple of it)
tx = ivon(
    learning_rate=0.1,
    ess=float(len(x_train)),
    weight_decay=1e-4,
    key=jax.random.key(0),
)
optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)


# Standard Flax NNX train step
@nnx.jit
def train_step(model, optimizer, x, y):
    def loss_fn(model):
        logits = model(x)
        return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss
```

For full end-to-end ResNet classification examples, see [marbles3842/ivon-jax-experiments](https://github.com/marbles3842/ivon-jax-experiments).

## Evaluation: Posterior Mean vs. Monte Carlo Averaging

During training, `model` holds **perturbed** weights ($\theta_t = m_t + \epsilon_t$) so the next gradient step evaluates a fresh posterior sample automatically. At evaluation time, avoid running `model(x_test)` directly — instead use:

- `ivon_mean_params` for fast, single-pass point predictions at the posterior mean $m_t$.
- `ivon_sample_params` to draw posterior weight samples and average predicted class probabilities (Monte Carlo posterior predictive) for improved calibration and uncertainty estimates.

**Note for Flax NNX:** `nnx.Optimizer` wraps optimizer state leaves in `OptVariable` containers while `nnx.split` wraps parameters in `Param` containers. Call `nnx.as_pure(...)` on both before passing them to `ivon_mean_params` or `ivon_sample_params`.

```python
import jax.numpy as jnp
from ivon import ivon_mean_params, ivon_sample_params

graphdef, params, rest = nnx.split(model, nnx.Param, ...)
params_pure = nnx.as_pure(params)
opt_state_pure = nnx.as_pure(optimizer.opt_state)

# Point prediction at the posterior mean (1 forward pass)
mean_params = ivon_mean_params(params_pure, opt_state_pure)
mean_model = nnx.merge(graphdef, mean_params, rest)
mean_probs = jax.nn.softmax(mean_model(x_test), axis=-1)

# Monte Carlo posterior predictive (average probabilities over S samples)
num_samples = 32


def predict_sample(key):
    sampled_params = ivon_sample_params(key, params_pure, opt_state_pure)
    sampled_model = nnx.merge(graphdef, sampled_params, rest)
    return jax.nn.softmax(sampled_model(x_test), axis=-1)


sample_keys = jax.random.split(jax.random.key(42), num_samples)
mc_probs = jax.vmap(predict_sample)(sample_keys).mean(axis=0)


def eval_metrics(probs, y):
    acc = jnp.mean(jnp.argmax(probs, axis=-1) == y)
    nll = -jnp.mean(jnp.log(probs[jnp.arange(len(y)), y] + 1e-12))
    return float(acc), float(nll)


print("Mean  -> acc: %.4f, nll: %.4f" % eval_metrics(mean_probs, y_test))
print("MC-32 -> acc: %.4f, nll: %.4f" % eval_metrics(mc_probs, y_test))
```

## Multi-Sample Training (`mc_steps > 1`)

Normally `mc_steps=1` already works well (as shown in the paper). If you want lower-variance gradient and Hessian estimates per outer update, set `mc_steps > 1` and run `mc_steps` inner steps inside `nnx.scan`. `ivon` accumulates gradients and Hessian estimates across the `mc_steps` perturbations and applies the outer update on the final step:

```python
mc_steps = 4
tx = ivon(
    learning_rate=0.1,
    ess=float(len(x_train)),
    key=jax.random.key(0),
    mc_steps=mc_steps,
)
optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)


@nnx.jit
def train_step(model, optimizer, x, y):
    def loss_fn(model):
        return optax.softmax_cross_entropy_with_integer_labels(model(x), y).mean()

    @nnx.scan(in_axes=(nnx.Carry, None), out_axes=(nnx.Carry, 0), length=mc_steps)
    def mc_step(carry, _):
        model, optimizer = carry
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return (model, optimizer), loss

    _, losses = mc_step((model, optimizer), None)
    return jnp.mean(losses)
```

## Key Hyperparameters

Practical guidance below follows Appendix A of [Shen et al. (2024)](https://arxiv.org/abs/2402.17641):

| Argument | Default | Practical guidance |
| :--- | :--- | :--- |
| `learning_rate` | *(required)* | SGD-scale (or slightly larger) for ResNets; larger values such as `0.1`–`0.2` work well for Transformers (when `rescale_lr=True`). Accepts any Optax schedule (linear or cosine decay to `0` works well). |
| `ess` | *(required)* | Effective sample size $\lambda$. Start with the training set size ($\lambda \approx N$). Larger values can help stabilize short training on very small datasets, but overly large values collapse the posterior; too small values can cause instability. |
| `key` | *(required)* | Initial `jax.random.key` used to sample weight perturbations. |
| `hessian_init` | `1.0` | Initial diagonal Hessian $h_0 > 0$. Typically `0.01`–`1` (and sometimes `0.001`) works well. Larger values give a more deterministic initial posterior and can stabilize training, but may hurt final performance. |
| `weight_decay` | `1e-4` | Prior precision $\delta > 0$. Use SGD/Adam-like values for ResNets; smaller values such as `1e-5` (finetuning) or `1e-6` (pretraining) work well for Transformers. |
| `beta1` | `0.9` | Gradient momentum decay. `0.9` works well in most cases, similar to SGD or Adam. |
| `beta2` | `0.99999` | Hessian EMA decay. Keep close to `1` (e.g. `1 - 1e-5`); smaller values like `0.999` or `0.9999` can cause instability. |
| `mc_steps` | `1` | Number of weight perturbations per outer parameter update. |
| `rescale_lr` | `True` | Scales the learning rate by `hessian_init + weight_decay` so the initial step scale matches SGD. |
| `clip_radius` | `inf` | Optional element-wise clipping radius $\xi$ applied before learning-rate scaling. Useful for stabilizing Transformer training (e.g. `1e-3`); smaller values often require a larger learning rate. |

## Distributed Training

Distributed / multi-device training has **not yet been verified** and will likely require additional support. In particular, the multi-GPU IVON formulation from [Shen et al. (2024)](https://arxiv.org/abs/2402.17641) draws independent weight perturbations on each device and averages both the per-device gradients $\hat{\mathbf{g}}$ and per-device Hessian estimates $\hat{\mathbf{h}}$ across devices — which is not yet supported out of the box (nor have sharded/FSDP setups been tested).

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
