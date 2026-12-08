import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from ivon import ScaleByIVONState, scale_by_ivon
from ivon._ivon import _update_hessian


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


def test_init_nested_pytrees() -> None:
    params = _make_nested_params()
    hess_init = 2.5
    tx = scale_by_ivon(hess_init=hess_init, weight_decay=1e-4)

    state = tx.init(params)

    assert isinstance(state, ScaleByIVONState)

    expected_hess = jax.tree_util.tree_map(
        lambda p: np.full(p.shape, hess_init, dtype=p.dtype), params
    )
    expected_momentum = jax.tree_util.tree_map(
        lambda p: np.zeros(p.shape, dtype=p.dtype), params
    )

    _assert_trees_equal(state.hess, expected_hess)
    _assert_trees_equal(state.momentum, expected_momentum)

    assert state.step.shape == ()
    assert state.step.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(state.step), np.int32(0))


def test_algorithm1_math_parity() -> None:
    beta1 = 0.9
    beta2 = 0.99
    hess_init = 1.5
    weight_decay = 1e-2

    params = _make_nested_params()
    grads = {
        "encoder": {
            "weight": jnp.array(
                [[-0.3, 0.8, -1.5], [0.4, 1.1, -0.2]], dtype=jnp.float32
            ),
            "bias": jnp.array([0.0, -0.6, 0.9], dtype=jnp.float32),
        },
        "decoder": {
            "conv": (jnp.arange(12, dtype=jnp.float32).reshape(2, 2, 3) - 5.5) * 0.2,
            "scale": jnp.array(-0.75, dtype=jnp.float32),
        },
    }
    hess_estimate = {
        "encoder": {
            "weight": jnp.array(
                [[2.0, -0.5, 0.0], [3.5, 1.5, -1.0]], dtype=jnp.float32
            ),
            "bias": jnp.array([1.5, 0.2, -0.8], dtype=jnp.float32),
        },
        "decoder": {
            "conv": jnp.linspace(-2.0, 4.0, 12, dtype=jnp.float32).reshape(2, 2, 3),
            "scale": jnp.array(0.5, dtype=jnp.float32),
        },
    }

    tx = scale_by_ivon(
        beta1=beta1,
        beta2=beta2,
        hess_init=hess_init,
        weight_decay=weight_decay,
    )
    state = tx.init(params)

    params_np = jax.tree_util.tree_map(
        lambda x: np.asarray(x, dtype=np.float64), params
    )
    grads_np = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float64), grads)
    h_hat_np = jax.tree_util.tree_map(
        lambda x: np.asarray(x, dtype=np.float64), hess_estimate
    )
    m_np = jax.tree_util.tree_map(
        lambda x: np.zeros_like(x, dtype=np.float64), params_np
    )
    h_np = jax.tree_util.tree_map(
        lambda x: np.full_like(x, hess_init, dtype=np.float64), params_np
    )

    for step in range(1, 4):
        updates, state = tx.update(grads, state, params, hess_estimate=hess_estimate)

        # Eq. 5: momentum update
        m_np = jax.tree_util.tree_map(
            lambda m, g: beta1 * m + (1.0 - beta1) * g, m_np, grads_np
        )
        # Eq. 6: Riemannian Hessian update
        h_np = jax.tree_util.tree_map(
            lambda h, hh: (
                beta2 * h
                + (1.0 - beta2) * hh
                + 0.5 * (1.0 - beta2) ** 2 * (h - hh) ** 2 / (h + weight_decay)
            ),
            h_np,
            h_hat_np,
        )
        # Eq. 7: debiased momentum and preconditioned update
        m_bar_np = jax.tree_util.tree_map(lambda m: m / (1.0 - beta1**step), m_np)
        upd_np = jax.tree_util.tree_map(
            lambda p, mb, h: (mb + weight_decay * p) / (h + weight_decay),
            params_np,
            m_bar_np,
            h_np,
        )

        assert int(state.step) == step
        _assert_trees_allclose(state.momentum, m_np, rtol=1e-6, atol=1e-6)
        _assert_trees_allclose(state.hess, h_np, rtol=1e-6, atol=1e-6)
        _assert_trees_allclose(updates, upd_np, rtol=1e-6, atol=1e-6)


def test_hess_noop_when_estimate_equals_state() -> None:
    beta2 = 0.99
    weight_decay = 1e-2
    params = _make_nested_params()
    grads = jax.tree_util.tree_map(jnp.ones_like, params)

    tx = scale_by_ivon(
        beta1=0.9,
        beta2=beta2,
        hess_init=1.5,
        weight_decay=weight_decay,
    )
    state = tx.init(params)
    # Perturb hess to non-trivial float32 values first
    hess_before = jax.tree_util.tree_map(lambda p: jnp.abs(p) + 1.123456, params)
    state = state._replace(hess=hess_before)

    hess_direct = _update_hessian(
        hess=hess_before,
        hess_estimate=hess_before,
        beta2=beta2,
        weight_decay=weight_decay,
    )
    _, state_after = tx.update(grads, state, params, hess_estimate=hess_before)

    _assert_trees_equal(hess_direct, hess_before)
    _assert_trees_equal(state_after.hess, hess_before)


@pytest.mark.parametrize("beta2", [0.99999, 0.99, 0.9])
def test_riemannian_positivity_stress(beta2: float) -> None:
    weight_decay = 1e-4
    params = _make_nested_params()
    grads = jax.tree_util.tree_map(jnp.ones_like, params)
    extreme_neg_hess = jax.tree_util.tree_map(lambda p: jnp.full_like(p, -1e6), params)

    tx = scale_by_ivon(
        beta1=0.9,
        beta2=beta2,
        hess_init=1.0,
        weight_decay=weight_decay,
    )
    state = tx.init(params)

    for step in range(50):
        updates, state = tx.update(grads, state, params, hess_estimate=extreme_neg_hess)
        for h_leaf in jax.tree_util.tree_leaves(state.hess):
            h_arr = np.asarray(h_leaf)
            assert np.all(np.isfinite(h_arr)), f"Non-finite hess at step {step + 1}"
            assert np.all(
                h_arr + weight_decay > 0.0
            ), f"hess + weight_decay <= 0 at step {step + 1}: min={np.min(h_arr + weight_decay)}"
        for u_leaf in jax.tree_util.tree_leaves(updates):
            assert np.all(
                np.isfinite(np.asarray(u_leaf))
            ), f"Non-finite update at step {step + 1}"


@pytest.mark.parametrize("bad_hess_init", [0.0, -1e-6, -1.0])
def test_validation_guard_hess_init(bad_hess_init: float) -> None:
    with pytest.raises(ValueError, match="hess_init"):
        scale_by_ivon(hess_init=bad_hess_init)


@pytest.mark.parametrize("bad_weight_decay", [0.0, -1e-4, -1.0])
def test_validation_guard_weight_decay(bad_weight_decay: float) -> None:
    with pytest.raises(ValueError, match="weight_decay"):
        scale_by_ivon(weight_decay=bad_weight_decay)


def test_optax_chain_jit_and_scan() -> None:
    hess_init = 1.0
    weight_decay = 1e-3
    tx = optax.chain(
        scale_by_ivon(
            beta1=0.9,
            beta2=0.999,
            hess_init=hess_init,
            weight_decay=weight_decay,
        ),
        optax.clip(1.0),
        optax.scale(hess_init + weight_decay),
        optax.scale_by_learning_rate(0.1),
    )

    params = _make_nested_params()
    init_state = tx.init(params)

    grads = jax.tree_util.tree_map(lambda p: p * 0.5 - 0.1, params)
    hess_est = jax.tree_util.tree_map(lambda p: jnp.abs(p) + 0.25, params)

    # Single step: eager vs jax.jit
    eager_updates, eager_state = tx.update(
        grads, init_state, params, hess_estimate=hess_est
    )
    jit_update = jax.jit(lambda g, s, p, h: tx.update(g, s, p, hess_estimate=h))
    jit_updates, jit_state = jit_update(grads, init_state, params, hess_est)

    _assert_same_structure_and_dtypes(jit_state, init_state)
    _assert_same_structure_and_dtypes(jit_state, eager_state)
    _assert_trees_allclose(jit_updates, eager_updates, rtol=1e-6, atol=1e-6)
    _assert_trees_allclose(jit_state, eager_state, rtol=1e-6, atol=1e-6)

    # Multi-step: eager loop vs jax.lax.scan
    num_steps = 5
    grads_seq = jax.tree_util.tree_map(
        lambda g: jnp.stack([g * (1.0 + 0.1 * i) for i in range(num_steps)]),
        grads,
    )
    hess_seq = jax.tree_util.tree_map(
        lambda h: jnp.stack([h * (1.0 + 0.2 * i) for i in range(num_steps)]),
        hess_est,
    )

    def scan_body(carry, inputs):
        p, s = carry
        g, h = inputs
        u, next_s = tx.update(g, s, p, hess_estimate=h)
        next_p = optax.apply_updates(p, u)
        return (next_p, next_s), u

    (scan_params, scan_state), scan_updates = jax.lax.scan(
        scan_body, (params, init_state), (grads_seq, hess_seq)
    )

    eager_p, eager_s = params, init_state
    eager_u_list = []
    for i in range(num_steps):
        g_i = jax.tree_util.tree_map(lambda x: x[i], grads_seq)
        h_i = jax.tree_util.tree_map(lambda x: x[i], hess_seq)
        u_i, eager_s = tx.update(g_i, eager_s, eager_p, hess_estimate=h_i)
        eager_p = optax.apply_updates(eager_p, u_i)
        eager_u_list.append(u_i)

    eager_updates_stacked = jax.tree_util.tree_map(
        lambda *xs: jnp.stack(xs), *eager_u_list
    )

    _assert_same_structure_and_dtypes(scan_state, init_state)
    _assert_same_structure_and_dtypes(scan_state, eager_s)
    _assert_trees_allclose(scan_params, eager_p, rtol=1e-6, atol=1e-6)
    _assert_trees_allclose(scan_state, eager_s, rtol=1e-6, atol=1e-6)
    _assert_trees_allclose(scan_updates, eager_updates_stacked, rtol=1e-6, atol=1e-6)
