from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import tree


class IVONState(NamedTuple):
    inner_state: optax.OptState
    rng_key: jax.Array
    noise_key: jax.Array
    grad_acc: optax.Updates | None
    hess_acc: optax.Updates | None
    is_perturbed: jax.Array
    ess: jax.Array
    weight_decay: jax.Array
    mc_step: jax.Array


def ivon_mean_params(params: optax.Params, opt_state: IVONState) -> optax.Params:
    if not isinstance(opt_state, IVONState):
        raise ValueError(f"Expected IVONState, got {type(opt_state)}")

    eps = jax.lax.cond(
        opt_state.is_perturbed,
        lambda _: optax.tree.random_like(opt_state.noise_key, params),
        lambda _: optax.tree.zeros_like(params),
        operand=None,
    )
    std = _compute_std(
        ivon_state=opt_state.inner_state[0],
        weight_decay=opt_state.weight_decay,
        ess=opt_state.ess,
    )
    perturbation = optax.tree.mul(eps, std)
    return optax.tree.sub(params, perturbation)


def ivon_sample_params(
    key: jax.Array, params: optax.Params, opt_state: IVONState
) -> optax.Params:
    mean = ivon_mean_params(params=params, opt_state=opt_state)
    std = _compute_std(
        ivon_state=opt_state.inner_state[0],
        weight_decay=opt_state.weight_decay,
        ess=opt_state.ess,
    )
    eps = optax.tree.random_like(key, params)
    return optax.tree.add(mean, optax.tree.mul(std, eps))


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
        rng_key, noise_key = jax.random.split(key, num=2)
        acc = optax.tree.zeros_like(params) if mc_steps > 1 else None
        return IVONState(
            inner_state=inner_tx.init(params=params),
            is_perturbed=jnp.array(False, dtype=jnp.bool),
            rng_key=rng_key,
            noise_key=noise_key,
            grad_acc=acc,
            hess_acc=acc,
            ess=jnp.array(ess, dtype=jnp.float32),
            weight_decay=jnp.array(weight_decay, dtype=jnp.float32),
            mc_step=jnp.array(0, dtype=jnp.int32),
        )

    def update(
        updates: optax.Updates,
        state: IVONState,
        params: optax.Params,
    ) -> tuple[optax.Updates, IVONState]:
        eps = jax.lax.cond(
            state.is_perturbed,
            lambda _: optax.tree.random_like(state.noise_key, params),
            lambda _: optax.tree.zeros_like(params),
            operand=None,
        )
        std = _compute_std(
            ivon_state=state.inner_state[0], weight_decay=weight_decay, ess=ess
        )
        perturbation = optax.tree.mul(eps, std)
        mean = optax.tree.sub(params, perturbation)

        hess_est = jax.lax.cond(
            state.is_perturbed,
            lambda _: tree.map(lambda g, e, s: g * e / s, updates, eps, std),
            lambda _: state.inner_state[0].hess,
            operand=None,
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
            next_std = _compute_std(
                ivon_state=inner_state[0], weight_decay=weight_decay, ess=ess
            )
            next_perturbation = optax.tree.mul(next_eps, next_std)
            out_updates = optax.tree.sub(
                optax.tree.add(mean_update, next_perturbation), perturbation
            )
            return out_updates, state._replace(
                inner_state=inner_state,
                rng_key=rng_key,
                noise_key=next_noise_key,
                is_perturbed=jnp.asarray(True),
            )

        current_mc_step = optax.safe_increment(state.mc_step)
        grad_acc = optax.tree.add_scale(state.grad_acc, 1.0 / mc_steps, updates)
        hess_acc = optax.tree.add_scale(state.hess_acc, 1.0 / mc_steps, hess_est)

        def update_inner_step() -> tuple[optax.Updates, IVONState]:
            next_perturbation = optax.tree.mul(next_eps, std)
            out_updates = optax.tree.sub(next_perturbation, perturbation)
            return out_updates, state._replace(
                rng_key=rng_key,
                noise_key=next_noise_key,
                grad_acc=grad_acc,
                hess_acc=hess_acc,
                is_perturbed=jnp.asarray(True),
                mc_step=current_mc_step,
            )

        def update_outer_step() -> tuple[optax.Updates, IVONState]:
            mean_update, inner_state = inner_tx.update(
                updates=grad_acc,
                state=state.inner_state,
                params=mean,
                hess_estimate=hess_acc,
            )
            next_std = _compute_std(
                ivon_state=inner_state[0], weight_decay=weight_decay, ess=ess
            )
            next_perturbation = optax.tree.mul(next_eps, next_std)
            out_updates = optax.tree.sub(
                optax.tree.add(mean_update, next_perturbation), perturbation
            )
            return out_updates, state._replace(
                inner_state=inner_state,
                rng_key=rng_key,
                noise_key=next_noise_key,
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


def _compute_std(ivon_state: ScaleByIVONState, weight_decay: float, ess: float):
    precision = tree.map(lambda h: ess * (h + weight_decay), ivon_state.hess)
    return tree.map(jax.lax.rsqrt, precision)
