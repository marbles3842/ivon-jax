from typing import NamedTuple
import jax
import optax
from jax import tree
import jax.numpy as jnp


class ScaleByIVONState(NamedTuple):
    hess: optax.Updates
    momentum: optax.Updates
    step: jax.Array


def scale_by_ivon(
    beta1: float = 0.9,
    beta2: float = 0.99999,
    hess_init: float = 1.0,
    weight_decay: float = 1e-4,
) -> optax.GradientTransformationExtraArgs:

    if hess_init <= 0:
        raise ValueError(f"hess_init must be positive. Got {hess_init}")

    if weight_decay <= 0:
        raise ValueError(f"weight_decay must be positive. Got {weight_decay}")

    def init(params: optax.Params) -> ScaleByIVONState:
        return ScaleByIVONState(
            hess=optax.tree.full_like(params, fill_value=hess_init),
            momentum=optax.tree.zeros_like(params),
            step=jnp.zeros([], dtype=jnp.int32),
        )

    def update(
        updates: optax.Updates,
        state: ScaleByIVONState,
        params: optax.Params,
        *,
        hess_estimate: optax.Updates,
    ) -> tuple[optax.Updates, ScaleByIVONState]:
        current_step = optax.safe_increment(state.step)
        momentum = optax.tree.update_moment(
            updates=updates, moments=state.momentum, decay=beta1, order=1
        )
        hess = _update_hessian(
            hess=state.hess,
            hess_estimate=hess_estimate,
            beta2=beta2,
            weight_decay=weight_decay,
        )

        momentum_debiased = optax.bias_correction(momentum, beta1, current_step)

        new_updates = tree.map(
            lambda p, g, h: (g + weight_decay * p) / (h + weight_decay),
            params,
            momentum_debiased,
            hess,
        )

        return new_updates, ScaleByIVONState(
            momentum=momentum, hess=hess, step=current_step
        )

    return optax.GradientTransformationExtraArgs(
        init=init,
        update=update,
    )

def _update_hessian(
    hess: optax.Updates, hess_estimate: optax.Updates, beta2: float, weight_decay: float
):
    def update(h, h_hat):
        delta = h_hat - h
        return h + (1 - beta2) * delta + 0.5 * (1 - beta2) ** 2 * delta ** 2 / (h + weight_decay)

    return tree.map(update, hess, hess_estimate)
