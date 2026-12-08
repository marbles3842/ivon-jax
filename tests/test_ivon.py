import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from ivon import IVONState, ivon
from ivon._ivon import _compute_std


def _make_nested_params() -> dict:
    """Create a nested PyTree with varying shapes (0D, 1D, 2D, 3D)."""
    return {
        "encoder": {
            "weight": jnp.array(
                [[0.5, -1.2, 0.3], [2.1, 0.0, -0.7]], dtype=jnp.float32
            ),
            "bias": jnp.array([0.1, -0.2, 0.4], dtype=jnp.float32),
        },
        "decoder": {
            "conv": jnp.arange(12, dtype=jnp.float32).reshape(2, 2, 3) * 0.1 - 0.5,
            "scale": jnp.array(1.25, dtype=jnp.float32),
        },
    }


def _assert_trees_equal(actual, expected) -> None:
    assert jax.tree_util.tree_structure(actual) == jax.tree_util.tree_structure(
        expected
    )
    for a, e in zip(
        jax.tree_util.tree_leaves(actual), jax.tree_util.tree_leaves(expected)
    ):
        assert a.shape == e.shape
        assert a.dtype == e.dtype
        np.testing.assert_array_equal(np.asarray(a), np.asarray(e))


def _assert_trees_allclose(
    actual, expected, rtol: float = 1e-6, atol: float = 1e-6
) -> None:
    assert jax.tree_util.tree_structure(actual) == jax.tree_util.tree_structure(
        expected
    )
    for a, e in zip(
        jax.tree_util.tree_leaves(actual), jax.tree_util.tree_leaves(expected)
    ):
        assert a.shape == e.shape
        np.testing.assert_allclose(np.asarray(a), np.asarray(e), rtol=rtol, atol=atol)


def _assert_same_structure_and_dtypes(tree_a, tree_b) -> None:
    assert jax.tree_util.tree_structure(tree_a) == jax.tree_util.tree_structure(tree_b)
    for a, b in zip(
        jax.tree_util.tree_leaves(tree_a), jax.tree_util.tree_leaves(tree_b)
    ):
        assert a.shape == b.shape
        assert a.dtype == b.dtype


def _assert_all_finite(tree, label: str = "tree") -> None:
    for idx, leaf in enumerate(jax.tree_util.tree_leaves(tree)):
        arr = np.asarray(leaf)
        assert np.all(np.isfinite(arr)), f"Non-finite values in {label} leaf {idx}: {arr}"


def _recover_mean(
    params: optax.Params, state: IVONState, ess: float, weight_decay: float
) -> optax.Params:
    std = _compute_std(
        ivon_state=state.inner_state[0], weight_decay=weight_decay, ess=ess
    )
    eps = optax.tree.random_like(state.noise_key, params)
    return jax.tree_util.tree_map(lambda p, s, e: p - s * e, params, std, eps)


def test_step0_bootstrap() -> None:
    lr = 0.05
    ess = 100
    beta1 = 0.9
    beta2 = 0.99
    hess_init = 1.5
    wd = 1e-2

    params_0 = _make_nested_params()
    grads_0 = jax.tree_util.tree_map(lambda p: p * 0.7 - 0.3, params_0)

    tx = ivon(
        learning_rate=lr,
        ess=ess,
        key=jax.random.key(0),
        mc_steps=1,
        beta1=beta1,
        beta2=beta2,
        hessian_init=hess_init,
        weight_decay=wd,
        rescale_lr=True,
    )
    state_0 = tx.init(params_0)

    assert isinstance(state_0, IVONState)
    assert state_0.is_perturbed.dtype == jnp.bool_
    assert not bool(state_0.is_perturbed)
    assert int(state_0.inner_state[0].step) == 0

    updates_0, state_1 = tx.update(grads_0, state_0, params_0)
    params_1 = optax.apply_updates(params_0, updates_0)

    # Hessian must be an exact no-op on step 0
    expected_hess = jax.tree_util.tree_map(
        lambda p: np.full(p.shape, hess_init, dtype=p.dtype), params_0
    )
    _assert_trees_equal(state_1.inner_state[0].hess, expected_hess)

    # Step counter and perturbation flag
    assert int(state_1.inner_state[0].step) == 1
    assert bool(state_1.is_perturbed)

    m_1 = jax.tree_util.tree_map(
        lambda p, g: p - lr * (g + wd * p), params_0, grads_0
    )
    sigma_1 = 1.0 / jnp.sqrt(ess * (hess_init + wd))
    eps_1 = optax.tree.random_like(state_1.noise_key, params_0)
    expected_params_1 = jax.tree_util.tree_map(
        lambda m, e: m + sigma_1 * e, m_1, eps_1
    )

    _assert_trees_allclose(params_1, expected_params_1, rtol=1e-6, atol=1e-6)


def test_teleporting_noise_cancellation() -> None:
    ess = 100
    wd = 1e-3
    params_init = _make_nested_params()

    tx = ivon(
        learning_rate=0.0,
        ess=ess,
        key=jax.random.key(42),
        mc_steps=1,
        beta1=0.9,
        beta2=0.99,
        hessian_init=1.0,
        weight_decay=wd,
    )
    state = tx.init(params_init)
    params = params_init

    for step in range(5):
        grads = jax.tree_util.tree_map(
            lambda p, s=step: p * (1.0 + 0.3 * s) - 0.5, params
        )
        updates, state = tx.update(grads, state, params)
        params = optax.apply_updates(params, updates)

        # Live params should actually be perturbed away from params_init
        max_diff = max(
            float(jnp.max(jnp.abs(a - b)))
            for a, b in zip(
                jax.tree_util.tree_leaves(params),
                jax.tree_util.tree_leaves(params_init),
            )
        )
        assert max_diff > 1e-4, f"Params were not perturbed at step {step}"

        recovered_mean = _recover_mean(params, state, ess=ess, weight_decay=wd)
        _assert_trees_allclose(recovered_mean, params_init, rtol=1e-5, atol=1e-5)


def test_analytical_quadratic_recovery() -> None:
    d = jnp.array([2.0, 5.0, 10.0, 0.5], dtype=jnp.float32)
    b = jnp.array([1.5, -3.0, 4.0, -0.8], dtype=jnp.float32)
    wd = 0.2
    ess = 100
    lr = 0.05
    beta1 = 0.9
    beta2 = 0.999
    hess_init = 1.0

    params_init = jnp.zeros_like(d)
    tx = ivon(
        learning_rate=lr,
        ess=ess,
        key=jax.random.key(7),
        mc_steps=1,
        beta1=beta1,
        beta2=beta2,
        hessian_init=hess_init,
        weight_decay=wd,
        rescale_lr=True,
    )
    state_init = tx.init(params_init)

    def scan_step(carry, _):
        params, state = carry
        # grad of f(theta) = 0.5 * sum(d * theta^2) - sum(b * theta)
        grads = d * params - b
        updates, next_state = tx.update(grads, state, params)
        next_params = optax.apply_updates(params, updates)
        return (next_params, next_state), None

    (final_params, final_state), _ = jax.lax.scan(
        scan_step, (params_init, state_init), xs=None, length=6000
    )

    recovered_mean = _recover_mean(
        final_params, final_state, ess=ess, weight_decay=wd
    )
    expected_mean = b / (d + wd)
    final_hess = final_state.inner_state[0].hess

    np.testing.assert_allclose(
        np.asarray(recovered_mean), np.asarray(expected_mean), rtol=0.05, atol=0.02
    )
    np.testing.assert_allclose(
        np.asarray(final_hess), np.asarray(d), rtol=0.15, atol=0.15
    )


@pytest.mark.parametrize("clip_radius", [float("inf"), 0.5])
@pytest.mark.parametrize("rescale_lr", [True, False])
def test_algorithm1_parity_10_steps(clip_radius: float, rescale_lr: bool) -> None:
    lr = 0.05
    ess = 100
    beta1 = 0.9
    beta2 = 0.99
    hess_init = 1.5
    wd = 1e-2

    params_0 = _make_nested_params()
    tx = ivon(
        learning_rate=lr,
        ess=ess,
        key=jax.random.key(123),
        mc_steps=1,
        beta1=beta1,
        beta2=beta2,
        hessian_init=hess_init,
        weight_decay=wd,
        rescale_lr=rescale_lr,
        clip_radius=clip_radius,
    )
    state = tx.init(params_0)
    params = params_0

    # Pure-NumPy float64 reference state
    mean_ref = jax.tree_util.tree_map(
        lambda x: np.asarray(x, dtype=np.float64), params_0
    )
    m_ref = jax.tree_util.tree_map(np.zeros_like, mean_ref)
    h_ref = jax.tree_util.tree_map(
        lambda x: np.full_like(x, hess_init, dtype=np.float64), mean_ref
    )
    pert_ref = jax.tree_util.tree_map(np.zeros_like, mean_ref)
    params_ref = mean_ref

    clipped_any = False

    for step_idx in range(10):
        # Deterministic gradients large enough to trigger clip_radius=0.5
        grads = jax.tree_util.tree_map(
            lambda p, k=step_idx: p * 1.5 - 0.8 + 0.1 * k, params
        )
        grads_np = jax.tree_util.tree_map(
            lambda x: np.asarray(x, dtype=np.float64), grads
        )

        prev_noise_key = state.noise_key
        updates, state = tx.update(grads, state, params)
        params = optax.apply_updates(params, updates)

        # Reference step in float64 using the exact same noise realizations
        if step_idx == 0:
            h_hat_ref = h_ref
        else:
            eps_np = jax.tree_util.tree_map(
                lambda x: np.asarray(x, dtype=np.float64),
                optax.tree.random_like(prev_noise_key, params_0),
            )
            std_ref = jax.tree_util.tree_map(
                lambda h: 1.0 / np.sqrt(ess * (h + wd)), h_ref
            )
            h_hat_ref = jax.tree_util.tree_map(
                lambda g, e, s: g * e / s, grads_np, eps_np, std_ref
            )

        t = step_idx + 1
        m_ref = jax.tree_util.tree_map(
            lambda m, g: beta1 * m + (1.0 - beta1) * g, m_ref, grads_np
        )
        h_ref = jax.tree_util.tree_map(
            lambda h, hh: (
                beta2 * h
                + (1.0 - beta2) * hh
                + 0.5 * (1.0 - beta2) ** 2 * (h - hh) ** 2 / (h + wd)
            ),
            h_ref,
            h_hat_ref,
        )
        m_bar_ref = jax.tree_util.tree_map(lambda m: m / (1.0 - beta1**t), m_ref)
        raw_upd_ref = jax.tree_util.tree_map(
            lambda p, mb, h: (mb + wd * p) / (h + wd), mean_ref, m_bar_ref, h_ref
        )

        if np.isfinite(clip_radius):
            for leaf in jax.tree_util.tree_leaves(raw_upd_ref):
                if np.any(np.abs(leaf) > clip_radius):
                    clipped_any = True
            raw_upd_ref = jax.tree_util.tree_map(
                lambda u: np.clip(u, -clip_radius, clip_radius), raw_upd_ref
            )

        eff_lr = lr * (hess_init + wd) if rescale_lr else lr
        mean_upd_ref = jax.tree_util.tree_map(lambda u: -eff_lr * u, raw_upd_ref)
        mean_ref = jax.tree_util.tree_map(
            lambda m, du: m + du, mean_ref, mean_upd_ref
        )

        next_eps_np = jax.tree_util.tree_map(
            lambda x: np.asarray(x, dtype=np.float64),
            optax.tree.random_like(state.noise_key, params_0),
        )
        next_std_ref = jax.tree_util.tree_map(
            lambda h: 1.0 / np.sqrt(ess * (h + wd)), h_ref
        )
        next_pert_ref = jax.tree_util.tree_map(
            lambda s, e: s * e, next_std_ref, next_eps_np
        )
        updates_ref = jax.tree_util.tree_map(
            lambda du, np_, p_: du + np_ - p_, mean_upd_ref, next_pert_ref, pert_ref
        )
        params_ref = jax.tree_util.tree_map(
            lambda m, np_: m + np_, mean_ref, next_pert_ref
        )
        pert_ref = next_pert_ref

        assert int(state.inner_state[0].step) == t
        _assert_trees_allclose(state.inner_state[0].momentum, m_ref, rtol=1e-5, atol=1e-5)
        _assert_trees_allclose(state.inner_state[0].hess, h_ref, rtol=1e-5, atol=1e-5)
        _assert_trees_allclose(updates, updates_ref, rtol=1e-5, atol=1e-5)
        _assert_trees_allclose(params, params_ref, rtol=1e-5, atol=1e-5)

    if np.isfinite(clip_radius):
        assert clipped_any, "Expected clip_radius to be exercised during the 10 steps"


def test_large_ess_overflow_immunity() -> None:
    ess = 1e10
    wd = 1e-4
    params = _make_nested_params()

    tx = ivon(
        learning_rate=0.01,
        ess=ess,
        key=jax.random.key(99),
        mc_steps=1,
        beta1=0.9,
        beta2=0.99999,
        hessian_init=1.0,
        weight_decay=wd,
    )
    state = tx.init(params)

    large_grads = jax.tree_util.tree_map(
        lambda p: jnp.full_like(p, 1e4, dtype=jnp.float32), params
    )

    for step in range(5):
        updates, state = tx.update(large_grads, state, params)
        params = optax.apply_updates(params, updates)
        std = _compute_std(
            ivon_state=state.inner_state[0], weight_decay=wd, ess=ess
        )

        _assert_all_finite(state.inner_state[0].hess, label=f"hess@step{step}")
        _assert_all_finite(std, label=f"std@step{step}")
        _assert_all_finite(updates, label=f"updates@step{step}")
        _assert_all_finite(params, label=f"params@step{step}")



def test_jit_with_donate_argnums() -> None:
    tx = ivon(
        learning_rate=0.05,
        ess=100,
        key=jax.random.key(11),
        mc_steps=1,
        beta1=0.9,
        beta2=0.99,
        hessian_init=1.0,
        weight_decay=1e-3,
    )
    params_init = _make_nested_params()
    state_init = tx.init(params_init)

    def step_fn(params, state, grads):
        updates, next_state = tx.update(grads, state, params)
        next_params = optax.apply_updates(params, updates)
        return next_params, next_state, updates

    jit_step = jax.jit(step_fn, donate_argnums=(0, 1))

    eager_p, eager_s = params_init, state_init
    jit_p = jax.tree_util.tree_map(jnp.array, params_init)
    jit_s = jax.tree_util.tree_map(jnp.array, state_init)

    for i in range(4):
        grads = jax.tree_util.tree_map(lambda p, k=i: p * 0.4 + 0.1 * k, eager_p)
        eager_p, eager_s, eager_u = step_fn(eager_p, eager_s, grads)
        jit_p, jit_s, jit_u = jit_step(jit_p, jit_s, grads)

        _assert_same_structure_and_dtypes(jit_s, state_init)
        _assert_trees_allclose(jit_u, eager_u, rtol=1e-6, atol=1e-6)
        _assert_trees_allclose(jit_p, eager_p, rtol=1e-6, atol=1e-6)
        _assert_trees_allclose(jit_s.inner_state, eager_s.inner_state, rtol=1e-6, atol=1e-6)
        assert bool(jit_s.is_perturbed) == bool(eager_s.is_perturbed)


def test_lax_scan_pytree_and_dtype_invariance() -> None:
    tx = ivon(
        learning_rate=0.05,
        ess=100,
        key=jax.random.key(22),
        mc_steps=1,
        beta1=0.9,
        beta2=0.99,
        hessian_init=1.0,
        weight_decay=1e-3,
    )
    params_init = _make_nested_params()
    state_init = tx.init(params_init)

    num_steps = 5
    base_grads = jax.tree_util.tree_map(lambda p: p * 0.5 - 0.1, params_init)
    grads_seq = jax.tree_util.tree_map(
        lambda g: jnp.stack([g * (1.0 + 0.1 * i) for i in range(num_steps)]),
        base_grads,
    )

    def scan_body(carry, g):
        p, s = carry
        u, next_s = tx.update(g, s, p)
        next_p = optax.apply_updates(p, u)
        return (next_p, next_s), u

    (scan_params, scan_state), scan_updates = jax.lax.scan(
        scan_body, (params_init, state_init), grads_seq
    )

    # Strict PyTree structure & leaf dtype invariance between init and update
    _assert_same_structure_and_dtypes(scan_state, state_init)

    eager_p, eager_s = params_init, state_init
    eager_u_list = []
    for i in range(num_steps):
        g_i = jax.tree_util.tree_map(lambda x, idx=i: x[idx], grads_seq)
        u_i, eager_s = tx.update(g_i, eager_s, eager_p)
        _assert_same_structure_and_dtypes(eager_s, state_init)
        eager_p = optax.apply_updates(eager_p, u_i)
        eager_u_list.append(u_i)

    eager_updates_stacked = jax.tree_util.tree_map(
        lambda *xs: jnp.stack(xs), *eager_u_list
    )

    _assert_trees_allclose(scan_params, eager_p, rtol=1e-6, atol=1e-6)
    _assert_trees_allclose(
        scan_state.inner_state, eager_s.inner_state, rtol=1e-6, atol=1e-6
    )
    _assert_trees_allclose(scan_updates, eager_updates_stacked, rtol=1e-6, atol=1e-6)
    assert bool(scan_state.is_perturbed) == bool(eager_s.is_perturbed)


def test_vmap_over_batch() -> None:
    tx = ivon(
        learning_rate=0.05,
        ess=100,
        key=jax.random.key(33),
        mc_steps=1,
        beta1=0.9,
        beta2=0.99,
        hessian_init=1.0,
        weight_decay=1e-3,
    )
    batch_size = 4
    base_params = _make_nested_params()
    batched_params = jax.tree_util.tree_map(
        lambda p: jnp.stack([p * (1.0 + 0.25 * b) for b in range(batch_size)]),
        base_params,
    )
    batched_grads = jax.tree_util.tree_map(lambda p: p * 0.3 - 0.2, batched_params)

    vmap_init = jax.vmap(tx.init)
    vmap_update = jax.vmap(tx.update)

    batched_state = vmap_init(batched_params)
    vp, vs = batched_params, batched_state
    for _ in range(3):
        vu, vs = vmap_update(batched_grads, vs, vp)
        vp = optax.apply_updates(vp, vu)

    # Compare against unbatched per-element execution
    for b in range(batch_size):
        p_b = jax.tree_util.tree_map(lambda x, idx=b: x[idx], batched_params)
        g_b = jax.tree_util.tree_map(lambda x, idx=b: x[idx], batched_grads)
        s_b = tx.init(p_b)
        for _ in range(3):
            u_b, s_b = tx.update(g_b, s_b, p_b)
            p_b = optax.apply_updates(p_b, u_b)

        vp_b = jax.tree_util.tree_map(lambda x, idx=b: x[idx], vp)
        vu_b = jax.tree_util.tree_map(lambda x, idx=b: x[idx], vu)
        vs_b_inner = jax.tree_util.tree_map(lambda x, idx=b: x[idx], vs.inner_state)

        _assert_trees_allclose(vp_b, p_b, rtol=1e-6, atol=1e-6)
        _assert_trees_allclose(vu_b, u_b, rtol=1e-6, atol=1e-6)
        _assert_trees_allclose(vs_b_inner, s_b.inner_state, rtol=1e-6, atol=1e-6)


def test_optax_multisteps_wrapper() -> None:
    base_tx = ivon(
        learning_rate=0.05,
        ess=100,
        key=jax.random.key(44),
        mc_steps=1,
        beta1=0.9,
        beta2=0.99,
        hessian_init=1.0,
        weight_decay=1e-3,
    )
    tx = optax.MultiSteps(base_tx, every_k_schedule=2)

    params = _make_nested_params()
    state = tx.init(params)
    jit_update = jax.jit(tx.update)

    for micro_step in range(6):
        grads = jax.tree_util.tree_map(
            lambda p, k=micro_step: p * 0.5 + 0.1 * (k + 1), params
        )
        updates, state = jit_update(grads, state, params)
        params = optax.apply_updates(params, updates)

        _assert_all_finite(updates, label=f"multisteps_updates@{micro_step}")
        _assert_all_finite(params, label=f"multisteps_params@{micro_step}")

        inner_ivon_state = state.inner_opt_state
        expected_macro_steps = (micro_step + 1) // 2
        assert int(inner_ivon_state.inner_state[0].step) == expected_macro_steps

        if (micro_step + 1) % 2 == 1:
            # Accumulation step: updates must be zeros
            zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
            _assert_trees_equal(updates, zeros)
        else:
            # Macro-step applied: is_perturbed must be True and updates non-zero
            assert bool(inner_ivon_state.is_perturbed)
            max_upd = max(
                float(jnp.max(jnp.abs(u))) for u in jax.tree_util.tree_leaves(updates)
            )
            assert max_upd > 0.0
