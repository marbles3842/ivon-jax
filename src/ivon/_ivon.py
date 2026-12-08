from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import tree


class IVONState(NamedTuple):
    inner_state: optax.OptState
    rng_key: jax.Array
    perturbation: optax.Updates
    grad_acc: optax.Updates | None
    hess_acc: optax.Updates | None
    is_perturbed: jax.Array
    ess: jax.Array
    weight_decay: jax.Array
    mc_step: jax.Array


def ivon_mean_params(params: optax.Params, opt_state: IVONState) -> optax.Params:
    if not isinstance(opt_state, IVONState):
        raise ValueError(f"Expected IVONState, got {type(opt_state)}")

    return optax.tree.sub(params, opt_state.perturbation)


def ivon_sample_params(
    key: jax.Array, params: optax.Params, opt_state: IVONState
) -> optax.Params:
    std = _compute_std(
        hess=opt_state.inner_state[0].hess,
        weight_decay=opt_state.weight_decay,
        ess=opt_state.ess,
    )
    eps = optax.tree.random_like(key, params)
    return tree.map(
        lambda p, pert, s, e: (p - pert) + s * e,
        params,
        opt_state.perturbation,
        std,
        eps,
    )


def ivon(
    learning_rate: optax.ScalarOrSchedule,
    ess: float,
    key: jax.Array,
    beta1: float = 0.9,
    beta2: float = 0.99999,
    hessian_init: float = 1.0,
    weight_decay: float = 1e-4,
    mc_steps: int = 1,
    rescale_lr: bool = True,
    clip_radius: float = float("inf"),
) -> optax.GradientTransformation:
    if ess <= 0:
        raise ValueError(f"ess must be positive. Got {ess}")
    if mc_steps < 1:
        raise ValueError(f"mc_steps must be >= 1. Got {mc_steps}")

    lr_scale = (
        (
            optax.scale_by_learning_rate(learning_rate),
            optax.scale(hessian_init + weight_decay),
        )
        if rescale_lr
        else (optax.scale_by_learning_rate(learning_rate),)
    )

    cr_transform = (optax.clip(clip_radius),) if clip_radius < float("inf") else ()

    inner_tx = optax.chain(
        scale_by_ivon(
            beta1=beta1,
            beta2=beta2,
            hess_init=hessian_init,
            weight_decay=weight_decay,
        ),
        *cr_transform,
        *lr_scale,
    )

    def init(params: optax.Params) -> IVONState:
        return IVONState(
            inner_state=inner_tx.init(params=params),
            is_perturbed=jnp.array(False, dtype=jnp.bool),
            rng_key=key,
            perturbation=optax.tree.zeros_like(params),
            grad_acc=optax.tree.zeros_like(params) if mc_steps > 1 else None,
            hess_acc=optax.tree.zeros_like(params) if mc_steps > 1 else None,
            ess=jnp.asarray(ess),
            weight_decay=jnp.asarray(weight_decay),
            mc_step=jnp.array(0, dtype=jnp.int32),
        )

    def update(
        updates: optax.Updates,
        state: IVONState,
        params: optax.Params,
    ) -> tuple[optax.Updates, IVONState]:

        perturbation = state.perturbation
        mean = optax.tree.sub(params, perturbation)

        hess_est = tree.map(
            lambda g, pert, h: jnp.where(
                state.is_perturbed,
                g * pert * (ess * (h + weight_decay)),
                h,
            ),
            updates,
            perturbation,
            state.inner_state[0].hess,
        )

        rng_key, next_noise_key = jax.random.split(state.rng_key, num=2)
        next_eps = optax.tree.random_like(rng_key=next_noise_key, target_tree=params)

        if mc_steps == 1:
            mean_update, inner_state = inner_tx.update(
                updates=updates,
                state=state.inner_state,
                params=mean,
                hess_estimate=hess_est,
            )
            
            next_perturbation = _next_perturbation(weight_decay=weight_decay, ess=ess, noise=next_eps, hess=inner_state[0].hess)
            out_updates = optax.tree.sub(
                            optax.tree.add(mean_update, next_perturbation), perturbation
                        )
        
            return out_updates, state._replace(
                inner_state=inner_state,
                rng_key=rng_key,
                perturbation = next_perturbation,
                is_perturbed=jnp.asarray(True),
            )

        current_mc_step = optax.safe_increment(state.mc_step)
        grad_acc = optax.tree.add(state.grad_acc, updates)
        hess_acc = optax.tree.add(state.hess_acc, hess_est)
        
        def update_inner_step() -> tuple[optax.Updates, IVONState]:
            next_perturbation = _next_perturbation(weight_decay=weight_decay, ess=ess, noise=next_eps, hess=state.inner_state[0].hess)
            out_updates = optax.tree.sub(next_perturbation, perturbation)
            return out_updates, state._replace(
                rng_key=rng_key,
                perturbation = next_perturbation,
                grad_acc=grad_acc,
                hess_acc=hess_acc,
                is_perturbed=jnp.asarray(True),
                mc_step=current_mc_step,
            )

        def update_outer_step() -> tuple[optax.Updates, IVONState]:
            mean_update, inner_state = inner_tx.update(
                updates=optax.tree.scale(1.0/mc_steps, grad_acc),
                state=state.inner_state,
                params=mean,
                hess_estimate=optax.tree.scale(1.0/mc_steps, hess_acc),
            )
            next_perturbation = _next_perturbation(weight_decay=weight_decay, ess=ess, noise=next_eps, hess=inner_state[0].hess)
            out_updates = optax.tree.sub(
                optax.tree.add(mean_update, next_perturbation), perturbation
            )
            return out_updates, state._replace(
                inner_state=inner_state,
                rng_key=rng_key,
                perturbation = next_perturbation,
                grad_acc=optax.tree.zeros_like(params),
                hess_acc=optax.tree.zeros_like(params),
                is_perturbed=jnp.asarray(True),
                mc_step=jnp.array(0, dtype=jnp.int32),
            )

        return jax.lax.cond(
            current_mc_step == mc_steps,
            update_outer_step,
            update_inner_step,
        )

    return optax.GradientTransformation(init=init, update=update)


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
        return (
            h
            + (1 - beta2) * delta
            + 0.5 * (1 - beta2) ** 2 * delta**2 / (h + weight_decay)
        )

    return tree.map(update, hess, hess_estimate)


def _compute_std(hess: optax.Updates, weight_decay: float, ess: float):
    return tree.map(lambda h: jax.lax.rsqrt(ess * (h + weight_decay)), hess)

def _next_perturbation(weight_decay: float, ess: float, noise: optax.Updates, hess: optax.Updates):
    std = _compute_std(hess=hess, weight_decay=weight_decay, ess=ess)
    return tree.map(lambda eps, s: eps * s, noise, std)
