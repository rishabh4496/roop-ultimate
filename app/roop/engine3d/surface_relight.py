"""CPU reference for Stage 5 surface morphing and relighting.

Explicit-array numerical routines only; this module does not rasterize geometry.
Color arrays are RGB. sRGB conversion is for SDR code values in [0,1].
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh, spsolve
from .contracts import Diagnostics
from ..degrade import swallowed as _swallowed


@dataclass(frozen=True, slots=True)
class DirichletResult:
    values: NDArray
    residual: float
    rank: int
    anchored_components: int
    status: str
    condition_number: float | None = None


@dataclass(frozen=True, slots=True)
class SurfaceLightResult:
    coefficients: NDArray
    uv_shadow: NDArray
    specular: NDArray
    confidence: float
    status: str
    diagnostics: Diagnostics


def srgb_to_linear(rgb: object) -> NDArray:
    """IEC 61966-2-1 EOTF for normalized SDR sRGB RGB."""
    x=np.asarray(rgb,dtype=np.float64)
    if x.ndim<1 or x.shape[-1]!=3 or not np.isfinite(x).all() or np.any((x<0)|(x>1)): raise ValueError("sRGB must be finite RGB in [0,1]")
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def linear_to_srgb(rgb: object) -> NDArray:
    """IEC sRGB OETF; tone-map HDR before supplying linear RGB in [0,1]."""
    x=np.asarray(rgb,dtype=np.float64)
    if x.ndim<1 or x.shape[-1]!=3 or not np.isfinite(x).all() or np.any((x<0)|(x>1)): raise ValueError("linear RGB must be finite RGB in [0,1]; tone-map HDR first")
    return np.where(x<=.0031308,12.92*x,1.055*np.power(x,1/2.4)-.055)


def real_sh_basis(normals: object) -> NDArray:
    """Stage 5 real l<=2 SH basis in camera-frame coefficient order."""
    n=np.asarray(normals,dtype=np.float64)
    if n.ndim<1 or n.shape[-1]!=3 or not np.isfinite(n).all(): raise ValueError("normals must be finite [...,3]")
    length=np.linalg.norm(n,axis=-1)
    if np.any(length<=1e-12): raise ValueError("normals must be nonzero")
    x,y,z=np.moveaxis(n/length[...,None],-1,0)
    return np.stack((np.full_like(x,.282094792),.488602512*y,.488602512*z,.488602512*x,1.092548431*x*y,1.092548431*y*z,.315391565*(3*z*z-1),1.092548431*x*z,.546274215*(x*x-y*y)),axis=-1)


def solve_dirichlet_morph(laplacian: object,boundary_indices: object,boundary_values: object,*,rhs_indices: object|None=None,rhs_values: object|None=None,rhs_weights: object|None=None,residual_tolerance: float=1e-9)->DirichletResult:
    """Sparse Lx=b solve with exact pins and separately accumulated RHS."""
    L=sparse.csr_matrix(laplacian,dtype=np.float64)
    if L.shape[0]!=L.shape[1] or not np.isfinite(L.data).all(): raise ValueError("L must be finite square")
    n=L.shape[0]; pins=np.asarray(boundary_indices,dtype=np.int64); values=np.asarray(boundary_values,dtype=np.float64)
    if pins.ndim!=1 or values.ndim not in (1,2) or values.shape[0]!=len(pins) or np.any((pins<0)|(pins>=n)) or len(np.unique(pins))!=len(pins) or not np.isfinite(values).all(): raise ValueError("invalid pins/values")
    if values.ndim==1: values=values[:,None]
    graph=L.copy(); graph.setdiag(0); graph.eliminate_zeros(); count,labels=connected_components(graph,directed=False)
    anchored=len(np.unique(labels[pins])) if len(pins) else 0
    if anchored!=count: return DirichletResult(np.zeros((n,values.shape[1])),float("inf"),0,anchored,"unanchored")
    fixed=np.zeros(n,bool); fixed[pins]=True; free=np.flatnonzero(~fixed); out=np.empty((n,values.shape[1])); out[pins]=values
    if not len(free): return DirichletResult(out,0.,0,anchored,"ok",1.)
    A=L[free][:,free].tocsc(); b=-(L[free][:,pins]@values)
    if rhs_indices is not None:
        ids=np.asarray(rhs_indices,dtype=np.int64); vals=np.asarray(rhs_values,dtype=np.float64); weights=np.asarray(rhs_weights,dtype=np.float64)
        if vals.ndim==1: vals=vals[:,None]
        if ids.ndim!=1 or vals.shape!=(len(ids),values.shape[1]) or weights.shape!=(len(ids),) or np.any((ids<0)|(ids>=n)) or not np.isfinite(vals).all() or not np.isfinite(weights).all() or np.any(weights<0): raise ValueError("invalid weighted RHS")
        for i,v,w in zip(ids,vals,weights):
            if not fixed[i]: b[np.searchsorted(free,i)]+=w*v
    elif rhs_values is not None or rhs_weights is not None: raise ValueError("all weighted RHS arrays are required")
    try: out[free]=np.asarray(spsolve(A,b),dtype=np.float64).reshape(len(free),-1)
    except Exception as _exc:
        _swallowed("roop/engine3d/surface_relight.py:83", _exc, "dirichlet singular")
        return DirichletResult(out,float("inf"),0,anchored,"singular")
    residual=float(np.linalg.norm(A@out[free]-b)/max(np.linalg.norm(b),1.)); ok=np.isfinite(out).all() and residual<=residual_tolerance
    return DirichletResult(out,residual,int(A.shape[0]) if ok else 0,anchored,"ok" if ok else "residual_failure",None)


def exact_boundary_morph(source: object,target: object,laplacian: object,mass: object,boundary_indices: object,soft_anchors: tuple[tuple[object,object,float],...]=(),*,residual_tolerance: float=1e-9,condition_limit: float=1e12)->DirichletResult:
    """Solve the mass-weighted Laplacian morph with exact target boundary pins.

    ``soft_anchors`` contains independent (vertex_indices, positions, lambda)
    selectors. Overlaps add separately to H and b; no dense inverse is formed.
    """
    src,tgt=np.asarray(source,dtype=np.float64),np.asarray(target,dtype=np.float64); L=sparse.csr_matrix(laplacian,dtype=np.float64); mass=np.asarray(mass,dtype=np.float64)
    if src.shape!=tgt.shape or src.ndim!=2 or src.shape[1]!=3 or L.shape!=(len(src),len(src)): raise ValueError("source/target must match [N,3], L [N,N]")
    if not np.isfinite(src).all() or not np.isfinite(tgt).all() or not np.isfinite(L.data).all(): raise ValueError("morph inputs must be finite")
    if mass.ndim==0 and np.isfinite(mass) and mass>0: invmass=np.full(len(src),1/float(mass))
    elif mass.shape==(len(src),) and np.isfinite(mass).all() and np.all(mass>0): invmass=1/mass
    else: raise ValueError("mass must be positive scalar or lumped [N]")
    K=(L.T@sparse.diags(invmass)@L).tocsr(); H=K.copy(); rhs=K@src; positive_anchor=np.zeros(len(src),bool)
    for selection,anchor,strength in soft_anchors:
        ids=np.asarray(selection,dtype=np.int64); pos=np.asarray(anchor,dtype=np.float64)
        if ids.ndim!=1 or pos.shape!=(len(ids),3) or np.any((ids<0)|(ids>=len(src))) or not np.isfinite(pos).all() or not np.isfinite(strength) or strength<0: raise ValueError("invalid soft anchor")
        H+=sparse.coo_matrix((np.full(len(ids),strength),(ids,ids)),shape=H.shape).tocsr(); np.add.at(rhs,ids,strength*pos)
        if strength>0: positive_anchor[ids]=True
    pins=np.asarray(boundary_indices,dtype=np.int64)
    if pins.ndim!=1 or len(np.unique(pins))!=len(pins) or np.any((pins<0)|(pins>=len(src))): raise ValueError("invalid boundary indices")
    fixed=np.zeros(len(src),bool); fixed[pins]=True; free=np.flatnonzero(~fixed); out=np.empty_like(src); out[pins]=tgt[pins]
    if not len(free): return DirichletResult(out,0.,0,1,"ok",1.)
    graph=H.copy(); graph.setdiag(0); graph.eliminate_zeros(); _,labels=connected_components(graph,directed=False)
    free_labels=np.unique(labels[free]); supported=set(labels[pins].tolist())|set(labels[positive_anchor].tolist())
    anchored=sum(int(label in supported) for label in free_labels)
    if anchored!=len(free_labels): return DirichletResult(out,float("inf"),0,anchored,"unanchored")
    A=H[free][:,free].tocsc(); b=rhs[free]-H[free][:,pins]@tgt[pins]
    try:
        if A.shape[0] <= 3:
            spectrum=np.linalg.eigvalsh(A.toarray())
            smallest,largest=float(spectrum[0]),float(spectrum[-1])
        else:
            largest=float(eigsh(A,k=1,which="LA",return_eigenvectors=False)[0])
            smallest=float(eigsh(A,k=1,which="SA",return_eigenvectors=False)[0])
        condition=largest/smallest if smallest>0 else float("inf")
    except Exception as _exc:
        _swallowed("roop/engine3d/surface_relight.py:125", _exc, "conditioning failure")
        return DirichletResult(out,float("inf"),0,anchored,"conditioning_failure")
    if not np.isfinite(condition) or condition>condition_limit: return DirichletResult(out,float("inf"),0,anchored,"ill_conditioned",condition)
    try: out[free]=np.asarray(spsolve(A,b),dtype=np.float64).reshape(-1,3)
    except Exception as _exc:
        _swallowed("roop/engine3d/surface_relight.py:130", _exc, "morph singular")
        return DirichletResult(out,float("inf"),0,anchored,"singular",condition)
    residual=float(np.linalg.norm(A@out[free]-b)/max(np.linalg.norm(b),1.)); ok=np.isfinite(out).all() and residual<=residual_tolerance
    return DirichletResult(out,residual,int(A.shape[0]) if ok else 0,anchored,"ok" if ok else "residual_failure",condition)


def fit_sh(normals: object, irradiance: object, weights: object | None = None, *,
           lambda1: float = 0.0, lambda2: float = 0.0,
           condition_limit: float = 1e8, minimum_samples: int = 9
           ) -> tuple[NDArray, int, float, float]:
    """Weighted augmented-SVD SH fit with ridge terms excluding DC.

    ``weights`` may be shared per observation [N] or independent per channel
    [N,3], as required when albedo-normalized observations are weighted in the
    original intensity domain.
    """
    basis = real_sh_basis(normals).reshape(-1, 9)
    values = np.asarray(irradiance, dtype=np.float64)
    if values.shape != (len(basis), 3) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("irradiance must be finite nonnegative [N,3]")

    raw_weights = np.ones(len(basis), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if raw_weights.shape == (len(basis),):
        channel_weights = np.broadcast_to(raw_weights[:, None], (len(basis), 3))
    elif raw_weights.shape == (len(basis), 3):
        channel_weights = raw_weights
    else:
        raise ValueError("SH weights must be [N] or [N,3]")
    if (not np.isfinite(channel_weights).all() or np.any(channel_weights < 0)
            or not np.isfinite(lambda1) or not np.isfinite(lambda2)
            or lambda1 < 0 or lambda2 < 0 or not np.isfinite(condition_limit)
            or condition_limit <= 0):
        raise ValueError("invalid SH weights or regularization")

    ridge = np.array([0.0] + [lambda1] * 3 + [lambda2] * 5)
    gamma = np.zeros((9, 3), dtype=np.float64)
    ranks = []
    conditions = []
    confidences = []
    for channel in range(3):
        active = channel_weights[:, channel] > 0
        if active.sum() < minimum_samples:
            raise ValueError("insufficient SH samples")
        root_weight = np.sqrt(channel_weights[active, channel])
        design = np.vstack((
            basis[active] * root_weight[:, None],
            np.diag(np.sqrt(ridge)),
        ))
        target = np.concatenate((values[active, channel] * root_weight, np.zeros(9)))
        left, singular, right_t = np.linalg.svd(design, full_matrices=False)
        tolerance = np.finfo(float).eps * max(design.shape) * singular[0]
        rank = int(np.count_nonzero(singular > tolerance))
        condition = float(singular[0] / singular[-1]) if singular[-1] > tolerance else float("inf")
        if rank != 9 or condition > condition_limit:
            raise ValueError(f"SH rank/condition failure (rank={rank}, condition={condition:g})")
        gamma[:, channel] = right_t.T @ ((left.T @ target) / singular)
        prediction = basis[active] @ gamma[:, channel]
        if not np.isfinite(gamma[:, channel]).all() or np.min(prediction) < 1e-8:
            raise ValueError("SH fit has non-positive irradiance")
        ranks.append(rank)
        conditions.append(condition)
        confidences.append(float(active.mean() / (1.0 + condition / condition_limit)))

    return gamma, min(ranks), max(conditions), float(np.clip(min(confidences), 0.0, 1.0))


def transfer_uv_shadow(shadow: object,confidence: object,*,minimum: float=.15,maximum: float=1.2)->tuple[NDArray,NDArray]:
    """Bounded log-domain UV shadow transfer; unknown support is neutral."""
    s,c=np.asarray(shadow,dtype=np.float64),np.asarray(confidence,dtype=np.float64)
    if s.shape!=c.shape or not np.isfinite(s).all() or not np.isfinite(c).all() or np.any((c<0)|(c>1)) or not 0<minimum<=1<=maximum: raise ValueError("invalid shadow/confidence")
    valid=(c>1e-8)&(s>0); result=np.ones_like(s); result[valid]=np.exp(c[valid]*np.log(np.clip(s[valid],minimum,maximum)))
    return result,np.where(valid,c,0.)


def ggx_specular(normals: object,view: object,light: object,*,roughness: float=.5,f0: float=.02778,strength: float=1.)->NDArray:
    """Stable Cook-Torrance GGX response for one calibrated light weight."""
    n,v,l=(np.asarray(q,dtype=np.float64) for q in (normals,view,light))
    if any(q.shape[-1:]!=(3,) or not np.isfinite(q).all() for q in (n,v,l)): raise ValueError("GGX vectors must be finite [...,3]")
    if not 0<roughness<=1 or not 0<=f0<=1 or not np.isfinite(strength) or strength<0: raise ValueError("invalid GGX parameters")
    unit=lambda q:q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
    n,v,l=unit(n),unit(v),unit(l); nv=np.maximum(np.sum(n*v,axis=-1),0); nl=np.maximum(np.sum(n*l,axis=-1),0); summed=v+l; safe=np.linalg.norm(summed,axis=-1)>1e-12; h=unit(summed)
    nh=np.clip(np.sum(n*h,axis=-1),0,1); vh=np.clip(np.sum(v*h,axis=-1),0,1); a2=roughness**4
    D=a2/np.maximum(np.pi*(nh*nh*(a2-1)+1)**2,1e-12); F=f0+(1-f0)*(1-vh)**5; g1l=2*nl/np.maximum(nl+np.sqrt(a2+(1-a2)*nl*nl),1e-12)
    spec=strength*D*F*g1l/np.maximum(2*(nv+np.sqrt(a2+(1-a2)*nv*nv)),1e-12)
    return np.where((nv>0)&(nl>0)&safe,spec,0.)


def estimate_surface_light(normals: object, observed_linear_rgb: object, albedo: object,
                           weights: object | None = None, *,
                           high_frequency_residual: object | None = None,
                           uv_shadow: object | None = None,
                           shadow_confidence: object | None = None,
                           specular: object | None = None,
                           condition_limit: float = 1e8) -> SurfaceLightResult:
    """Fit effective diffuse SH in the observed intensity domain.

    The V4 objective fits ``albedo * SH(normal)`` against ``I - Hhat``.
    Algebraically normalized observations use per-channel weights ``W*A^2``.
    """
    n = np.asarray(normals, dtype=np.float64)
    rgb = np.asarray(observed_linear_rgb, dtype=np.float64)
    alb = np.asarray(albedo, dtype=np.float64)
    if (n.ndim != 2 or n.shape[1] != 3 or rgb.shape != alb.shape
            or rgb.shape != (len(n), 3) or not np.isfinite(rgb).all()
            or not np.isfinite(alb).all() or np.any(rgb < 0) or np.any(alb < 0)):
        raise ValueError("expected finite nonnegative RGB/albedo and normals [N,3]")

    observation_weights = np.ones(len(n), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if (observation_weights.shape != (len(n),) or not np.isfinite(observation_weights).all()
            or np.any(observation_weights < 0)):
        raise ValueError("weights must be finite nonnegative [N]")
    detail = (np.zeros_like(rgb) if high_frequency_residual is None
              else np.asarray(high_frequency_residual, dtype=np.float64))
    if detail.shape != rgb.shape or not np.isfinite(detail).all():
        raise ValueError("high_frequency_residual must be finite [N,3]")

    active = (alb.max(axis=1) > 1e-8) & (observation_weights > 0)
    coefficients = np.zeros((9, 3), dtype=np.float64)
    confidence = 0.0
    rank = 0
    status = "neutral_fallback"
    if active.sum() >= 9:
        try:
            corrected = rgb - detail
            safe_albedo = np.maximum(alb, 1e-8)
            channel_weights = np.where(
                alb > 1e-8, observation_weights[:, None] * np.square(alb), 0.0
            )
            normalized = corrected / safe_albedo
            coefficients, rank, _, confidence = fit_sh(
                n, normalized, channel_weights, condition_limit=condition_limit
            )
            status = "ok"
        except ValueError:
            status = "fit_rejected"

    shadow = np.ones(0)
    if uv_shadow is not None:
        if shadow_confidence is None:
            raise ValueError("shadow_confidence required")
        shadow, _ = transfer_uv_shadow(uv_shadow, shadow_confidence)
    spec = np.zeros(len(n)) if specular is None else np.asarray(specular, dtype=np.float64)
    if spec.shape != (len(n),) or not np.isfinite(spec).all() or np.any(spec < 0):
        raise ValueError("specular must be finite nonnegative [N]")
    diagnostics = Diagnostics(
        status=status, reason=None if status == "ok" else status, residuals={},
        rank=rank, coverage=float(active.mean()), timings_s={}, provider="numpy",
        memory_bytes={}, dtype="float64", device="cpu",
    )
    return SurfaceLightResult(coefficients, shadow, spec, confidence, status, diagnostics)


__all__=["DirichletResult","SurfaceLightResult","srgb_to_linear","linear_to_srgb","real_sh_basis","solve_dirichlet_morph","exact_boundary_morph","fit_sh","transfer_uv_shadow","ggx_specular","estimate_surface_light"]
