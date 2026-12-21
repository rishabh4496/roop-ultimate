"""Deterministic CPU numerical fixtures for the isolated Stage 5 reference."""
import numpy as np
import pytest
from scipy import sparse
from roop.engine3d.surface_relight import exact_boundary_morph, estimate_surface_light, fit_sh, ggx_specular, real_sh_basis, solve_dirichlet_morph, linear_to_srgb, srgb_to_linear, transfer_uv_shadow


def test_dirichlet_pins_are_exact_and_weighted_rhs_is_separate():
    L=sparse.csr_matrix([[1.,-1.,0.],[-1.,2.,-1.],[0.,-1.,1.]])
    result=solve_dirichlet_morph(L,[0,2],[[2.],[8.]],rhs_indices=[1,1],rhs_values=[[1.],[2.]],rhs_weights=[1.,2.])
    assert result.status=="ok"; np.testing.assert_array_equal(result.values[[0,2],0],[2.,8.]); assert result.values[1,0]==pytest.approx(7.5); assert result.residual<1e-12


def test_exact_boundary_morph_adds_overlap_rhs_and_keeps_hard_pins():
    L=sparse.csr_matrix([[1.,-1.,0.],[-1.,2.,-1.],[0.,-1.,1.]])
    src=np.zeros((3,3)); tgt=np.array([[0.,0.,0.],[0.,0.,0.],[2.,0.,0.]])
    result=exact_boundary_morph(src,tgt,L,np.ones(3),[0,2],(([1],[[1.,0.,0.]],2.),([1],[[3.,0.,0.]],1.)))
    assert result.status=="ok"; np.testing.assert_array_equal(result.values[[0,2]],tgt[[0,2]]); assert result.values[1,0]==pytest.approx(11/9)


def test_morph_fails_closed_for_unanchored_and_ill_conditioned_free_components():
    src=np.zeros((4,3)); disconnected=sparse.block_diag(([[1.,-1.],[-1.,1.]],[[1.,-1.],[-1.,1.]]),format="csr")
    assert exact_boundary_morph(src,src,disconnected,np.ones(4),[0]).status=="unanchored"
    eps=1e-7
    near_singular=sparse.csr_matrix([[1.,-1.,0.],[-1.,1.+eps,-eps],[0.,-eps,eps]])
    ill=exact_boundary_morph(src[:3],src[:3],near_singular,np.ones(3),[0],condition_limit=1e10)
    assert ill.status=="ill_conditioned" and ill.condition_number>1e10


def test_dirichlet_refuses_unanchored_disconnected_component():
    L=sparse.block_diag(([[1.,-1.],[-1.,1.]],[[1.,-1.],[-1.,1.]]),format="csr")
    result=solve_dirichlet_morph(L,[0],[3.]); assert result.status=="unanchored" and result.anchored_components==1


def test_srgb_transfer_breakpoints_and_roundtrip():
    values=np.array([[0.,.04045,.04046,1.]]); encoded=np.repeat(values[...,None],3,axis=-1); linear=srgb_to_linear(encoded)
    assert linear[0,0,0]==0.; assert linear[0,1,0]==pytest.approx(.04045/12.92); assert linear[0,2,0]==pytest.approx(((.04046+.055)/1.055)**2.4); assert linear[0,3,0]==pytest.approx(1.)
    np.testing.assert_allclose(linear_to_srgb(linear.reshape(-1,3)),encoded.reshape(-1,3),atol=4e-8)
    with pytest.raises(ValueError): srgb_to_linear([[-.01,0.,0.]])


def test_sh_recovers_non_grey_rgb_coefficients_and_rejects_rank_failure():
    normals=np.random.default_rng(5).normal(size=(180,3)); basis=real_sh_basis(normals); expected=np.zeros((9,3)); expected[0]=[1.4,1.1,.8]; expected[1]=[.12,-.04,.07]; expected[3]=[-.06,.08,.03]
    fitted,rank,condition,confidence=fit_sh(normals,basis@expected)
    assert rank==9 and condition<1e8 and confidence>0; np.testing.assert_allclose(fitted,expected,atol=1e-10)
    with pytest.raises(ValueError,match="rank/condition"): fit_sh(np.tile([0.,0.,1.],(20,1)),np.ones((20,3)))


def test_sh_fit_subtracts_high_frequency_residual_before_albedo_normalization():
    normals=np.random.default_rng(12).normal(size=(160,3)); basis=real_sh_basis(normals); gamma=np.zeros((9,3)); gamma[0]=[1.3,1.1,.9]; gamma[2]=[.08,-.05,.03]
    albedo=np.random.default_rng(13).uniform(.25,.85,size=(160,3)); residual=np.random.default_rng(14).normal(0,.01,size=(160,3)); observed=albedo*(basis@gamma)+residual
    result=estimate_surface_light(normals,observed,albedo,high_frequency_residual=residual)
    assert result.status=="ok"; np.testing.assert_allclose(result.coefficients,gamma,atol=1e-9)


def test_surface_light_matches_v4_objective_with_variable_albedo_and_noise():
    rng = np.random.default_rng(27)
    normals = rng.normal(size=(260, 3))
    basis = real_sh_basis(normals)
    gamma = np.zeros((9, 3))
    gamma[0] = [3.0, 2.4, 2.0]
    gamma[1] = [0.10, -0.08, 0.05]
    gamma[3] = [-0.06, 0.04, 0.07]
    albedo = rng.uniform(0.25, 0.9, size=(260, 3))
    weights = rng.uniform(0.1, 1.0, size=260)
    noise = rng.normal(0.0, 0.04, size=(260, 3))
    observed = albedo * (basis @ gamma) + noise

    reference = np.zeros((9, 3))
    root_weights = np.sqrt(weights)
    for channel in range(3):
        design = basis * albedo[:, channel, None]
        reference[:, channel] = np.linalg.lstsq(
            design * root_weights[:, None],
            observed[:, channel] * root_weights,
            rcond=None,
        )[0]

    result = estimate_surface_light(normals, observed, albedo, weights=weights)
    assert result.status == "ok"
    np.testing.assert_allclose(result.coefficients, reference, atol=1e-9)

    naive, _, _, _ = fit_sh(normals, observed / albedo, weights=weights)
    assert np.linalg.norm(naive - reference) > 1e-3

def test_uv_shadow_neutral_fallback_and_bounded_transfer():
    mult,conf=transfer_uv_shadow([[.08,.7,2.]],[[1.,0.,1.]])
    np.testing.assert_allclose(mult,[[.15,1.,1.2]]); np.testing.assert_allclose(conf,[[1.,0.,1.]])


@pytest.mark.parametrize("normal,view,light",[([0,0,1],[0,0,1],[0,0,1]),([0,0,1],[1,0,0],[0,0,1]),([0,0,1],[0,0,1],[0,0,-1]),([0,0,1],[0,0,1],[0,0,0])])
def test_ggx_specular_branches_are_finite(normal,view,light):
    result=ggx_specular(np.asarray(normal),np.asarray(view),np.asarray(light)); assert np.isfinite(result) and result>=0.


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
