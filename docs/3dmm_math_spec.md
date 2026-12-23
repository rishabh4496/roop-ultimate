# 3DMM Coordinate, Data, and Precision Contract

**Stage:** Stages 1–7 have isolated CPU reference implementations. This document is normative for `app/roop/engine3d/` and does not change the active face-swap route. Production use remains blocked on qualified local assets and calibration; no production model is inferred from the synthetic tests.

## 1. Scope and compatibility

- The current application remains on its existing InsightFace 2D crop, swapper, mask, enhancer, and compositor path. There is no runtime engine selector or production `Pipeline3DMM` implementation.
- `engine3d/` contains validated data types, coordinate/projection utilities, a capability registry, cache metadata helpers, deterministic synthetic geometry, and isolated CPU references for Stages 2–7. `Pipeline3DMM` is injected, default-off, and fail-closed; none of these modules is wired into the active face-swap route.
- The archive `angle_maths.md` is explicitly an archive of deleted code. Its Euler signs, pose assumptions, or equations do not override this document.
- Existing `.fsz` files remain readable without a schema rewrite. Current V1 archives use root-level PNG references; V2 keeps those PNGs and adds deterministic `metadata.json` (`app/roop/faceset_v2.py`, `docs/FACESET_V2.md`). Calibration and 3D cache metadata must be additive/versioned and must not make old archives fail validation.
- No production mesh/model is downloaded, generated, renamed, or claimed by Stage 1. The fixture is synthetic test geometry only.

## 2. Coordinate frames and transform

Use column vectors and active rotations. Head frame `H`: `+X` subject-left, `+Y` up, `+Z` out of the face. The origin is the documented skull/neck pivot. Units are metres only when model scale has been calibrated. Camera frame `C`: `+X` image-right, `+Y` image-down, `+Z` into the scene.

\[
C = \operatorname{diag}(1,-1,-1),\qquad C^T C=I_3,\qquad \det(C)=+1.
\]

`Q` is additional rotation in camera axes and neutral is identity. The head-to-camera rotation and point transform are:

\[
R_{ch}=Q C,\qquad X_C=R_{ch}v_H+t.
\]

`R_ch` maps head coordinates into camera coordinates; `t` is the camera position of the head origin. Apply `C` once. An implementation may optimize `R_ch` directly, initialized to `C`, but must not also apply `C` a second time. Transform points as columns; row-major NumPy batches therefore use `vertices @ R_ch.T + t`.

For a selected non-origin pivot `p`, use that exact pivot in the engine and temporal filter:

\[
X_C=R_{ch}(v_H-p)+t_p,\qquad t_p=R_{ch}p+t,\qquad t=t_p-R_{ch}p.
\]

Reject nonfinite inputs, improper rotations, and zero-length vectors. Recompute normals from the actual articulated mesh before camera transformation:

\[
n_C=\operatorname{normalize}(R_{ch}n_H),\qquad
\operatorname{view\_dir}(X_C)=-X_C/\|X_C\|.
\]

A visible front-facing surface has `n_C dot view_dir > 0`; triangle winding must be consistent. `engine3d/projection.py` implements the fixed transform, pivot conversions, normal normalization, and view direction.

## 3. Camera calibration, projection, and crops

For rectified full-frame pixels:

\[
K=\begin{bmatrix} f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix},\quad f_x>0,\ f_y>0,
\quad q=KX_C,\quad \pi(X_C)=(q_x/q_z,q_y/q_z).
\]

Equivalently `u=fx*X/Z+cx`, `v=fy*Y/Z+cy`. `valid_Z` requires finite `X_C` and `Z > z_near`; the initial `0.05 m` is allowed only after metric scale is calibrated. Otherwise choose a near plane from the documented model scale and record that assumption. Clip every intersecting triangle against the near plane before projection/rasterization. Do not divide invalid Z and do not drop arbitrary triangle vertices.

Rectified axis-aligned projection Jacobian (camera-space `X,Y,Z`):

\[
J_\pi(X_C)=\begin{bmatrix} f_x/Z&0&-f_xX/Z^2\\0&f_y/Z&-f_yY/Z^2\end{bmatrix}.
\]

For a non-rectified image, either rectify image, landmarks, and masks consistently, or use the same documented distortion in fitting and rasterization. Stage 1 implements the five-coefficient Brown–Conrady model `(k1,k2,p1,p2,k3)` and its Jacobian chain. An unrectified calibration with unknown distortion is rejected, not silently treated as zero. Cross-check analytical Jacobians against finite differences.

A crop/resize maps full-frame homogeneous pixels to crop pixels with `A`:

\[
p_{crop,h}=A p_{full,h},\qquad K_{crop}=AK,
\qquad p_{full,h}=A^{-1}p_{crop,h}.
\]

Apply homogeneous divide after any general transform. For rotated, sheared, or projective crops, keep full `K_crop` and do not reinterpret diagonal entries as simple focal lengths. Store image dimensions, `K`, distortion/model, `A`, `shot_id`, rectification, and calibration/scale quality. Unknown distortion is uncertainty, not calibrated zero. Keep intrinsics fixed per shot unless a qualified zoom model is present. Initialize unknown focal length from an explicitly recorded horizontal FOV, `f=width/(2*tan(FOV_x/2))`; refine it once only after sufficient multi-frame evidence.

Monocular scale is a gauge:

\[
\pi(sR_{ch}v_H+st)=\pi(R_{ch}v_H+t),\qquad s>0.
\]

Fix scale with a calibrated model/measurement or prior. Do not claim metric translation, dimensions, or near-plane correctness without that evidence.

## 4. Near-plane raster and interpolation rules

These hold only in the **rectified pinhole** image. Lens distortion bends triangle edges, and a projective crop adds its own homogeneous divide, so neither may be interpolated linearly on screen.

For screen barycentrics `b_i`, positive camera depths `Z_i`, and valid triangle pixels:

\[
a_i=\frac{b_i/Z_i}{\sum_j b_j/Z_j},\quad
uv_{pixel}=\sum_i a_i uv_i,\quad X_{pixel}=\sum_i a_i X_i,
\]
\[
Z_{pixel}=\frac{1}{\sum_i b_i/Z_i},\qquad
n_{pixel}=\operatorname{normalize}(\sum_i a_i n_i).
\]

Use camera `Z`, not Euclidean range, for visibility and ordering. Geometry face indices and `UV_faces` are independent; UV seams are expected. Rasterize only clipped, valid triangles. `engine3d/projection.py` supplies near-plane clipping, stable camera-Z ordering, and perspective-correct attribute interpolation; the rasterizer consumes the same distortion and crop transform as fitting.

`projection.triangle_pixels` is the one implementation (surface raster, pose and UV z-buffers). It maps each pixel centre `(i+0.5, j+0.5)` back through `A K` and the lens to a ray `r=(X/Z,Y/Z,1)`, then solves `r = sum_i w_i X_i`; `Z=1/sum_i w_i` and `a_i=Z w_i`. This equals the formulas above for a pinhole image and stays exact otherwise. Images, masks and z-buffers are indexed with `floor(p)` and sampled bilinearly at `p-0.5`. The lens model is used only inside its one-to-one radius (first positive root of `1+3k1 r^2+5k2 r^4+7k3 r^6`, and a positive Jacobian determinant); points beyond it are invalid. That radius ignores the tangential terms: fuzzing found it dropping 3 of 3,072 corner pixels at `k1=-0.4, p=0.01`, and accepting points past the true fold only for far stronger lenses.

The shared utility is:

\[
r=\operatorname{clip}((x-a)/(b-a),0,1),\qquad
\operatorname{smoothstep}(a,b,x)=r^2(3-2r),\quad b>a.
\]

## 5. Shared mask, confidence, and time semantics

- `A_occ(x) in [0,1]` is foreground occluder opacity; `1` protects the target. `K_occ=1-A_occ` is eligible swap contribution.
- `V(x) in {0,1}` is geometric visibility; `C_obs in [0,1]` observed confidence; `m(x) in [0,1]` intrinsic semantic mask; `W_geo` is geometry/coverage confidence and excludes fractional `K_occ`.
- Direct blend/diagnostic weight is `W0=W_geo*K_occ`. In pyramids/Poisson, restore foreground once after candidate blending using `K_occ`; never multiply fractional opacity twice.
- Exclude invalid/nonfinite positions before multiplication (`0*NaN` remains NaN). Unknown region means no swap.
- `C_src` is confidence from an observed source atlas; `C_pose` is tracking confidence; `U_final` is final verified support.
- `d_face(px)` is robust projected frontal-equivalent neutral-face width or calibrated scale times reference width. Keep it positive and consistent across frames; do not normalize solely by raw foreshortened inter-eye distance when one eye is hidden.
- `src` means source neutral identity; `tgt` means observed target performance/identity; `swap` means retargeted geometry. Never solve pose from the swapped render.
- `PTS` is seconds and frame IDs are ordered. Require `dt>0`; reset temporal state on cuts, track changes, and long gaps. State is per track only.

## 6. Asset and tensor validation

A real model loader must validate the asset it actually reads, not an asset name or guessed convention:

| Tensor/field | Contract |
|---|---|
| `T_bar` | `[N,3]` neutral vertices; documented model units and rig origin |
| `triangles` | `[F,3]` integer geometry indices |
| `uv` / `uv_faces` | `[U,2]` coordinates and independent `[F,3]` UV indices |
| `S` / `E` | `[3N,B]` shape and `[3N,E_dim]` expression bases |
| `P` | Optional `[3N,9*(Kj-1)]` pose-corrective basis when the asset provides it |
| `J_reg` | `[Kj,N]` joint regressor; each validated row maps vertices to a joint |
| `weights` / `parents` | `[N,Kj]` normalized skinning weights and the asset's actual joint tree |
| `local_frames` | `[Kj,3,3]` validated proper local frames |
| PCA standard deviations | `[B]` for shape and `[E_dim]` for expression, finite and positive |
| landmark map | named barycentric face/weight maps, with explicit mesh-face indexing |
| regions | validated lip loops, eye geometry/clearance, scalp/neck/ear boundaries when present |

For a five-joint FLAME-like rig, validate the actual root/neck/jaw/left-eye/right-eye tree and flattening from the asset; do not infer indices from a model family name. Teeth, hair, or explicit cornea geometry are optional: disable a feature or load separately validated geometry. `engine3d/contracts.py` validates generic shapes, weights, frames, and parent connectivity without assuming five joints. `fixtures.py` creates deterministic synthetic ellipsoid and six-vertex articulation fixtures, explicitly marked as synthetic and not production.

All geometry, rotations, skinning, and fitting use FP32 minimum. Use FP64 where available for ill-conditioned small solves/factorizations and reference Jacobians. Record dtype and device in diagnostics. Invalid/nonfinite vectors are rejected before use.

## 7. Typed API, caches, and privacy

The shared types in `engine3d/contracts.py` are `Calibration`, `ModelAsset`, `BarycentricMap`, `IdentityState`, `TrackState`, `RenderBuffers`, and `Diagnostics`. Stages 2B–7 have isolated NumPy/SciPy CPU references: `uv_baker.py`, `pose_solver.py`, `oral_sync.py`, `oral_warp.py`, `oral_layer.py`, `mesh_collision.py`, `eye_kinematics.py`, `eye_clearance.py`, `rasterizer.py`, `surface_relight.py`, `flow_confidence.py`, `flow_wrinkle.py`, `blender_temporal.py`, `poisson_solver.py`, `optics_occlusion.py`, `guided_compositor.py`, `pipeline_3dmm.py`, and `checkpoint.py`. `Pipeline3DMM` is strictly ordered, injected, default-off, and fail-closed. The active swap path does not import these modules.

Cache keys hash asset and input hashes, calibration and crop transform, schema version, config, and code version. `cache.calibration_record()` serializes each shot's image size, `K`, distortion model/coefficients, crop transform, rectification flag, `shot_id`, and calibration/scale quality into a versioned cache payload. Metadata writes use a same-directory temporary file, flush/fsync, then atomic replace. Existing `.fsz` V1/V2 archives are not rewritten or populated with invented calibration; a future additive archive field must remain optional and versioned. Diagnostics may contain status, reason, residuals, rank, coverage, timings, provider, and memory; never include raw identity imagery. Keep source and target instances independent. The current `.fsz` schema is not mutated to hold unversioned calibration data.

`capabilities.py` accepts explicit application-preflight records and validated assets. A provider appearing in a runtime list is not proof that a model loads, supports the 3D path, or meets quality/performance. No provider or production asset is inferred, downloaded, or enabled at import time.

## 8. Existing integration evidence

- `app/roop/face_util.py` performs five-point `SimilarityTransform` crop alignment with `cv2.warpAffine`; `ProcessMgr.process_face` calls it. This is the current swapper crop hook, not a 3D camera solver.
- `ProcessMgr.initialize` requests InsightFace `landmark_2d_106` by default and optionally adds `landmark_3d_68` when `refine_landmarks` is enabled; `_refine_kps_from_68` updates the five crop keypoints in the shared face-enrichment path. No 98- or 468-point model was found. Iris location is a pixel-darkness heuristic, not an iris mesh/landmark model.
- `ProcessMgr.reshape_jaw_frame` is 2D thin-plate-spline shaping. Masks, occlusion, color transfer, and enhancement are crop/image-space operations; there is no z-buffered mesh compositor in the active path.
- `app/config.yaml` contains legacy `use_3d_recon: true`, but the active `ProcessMgr` path does not consume it. `app/setup_3drecon.py` is a stale installer-like script and is not run by this stage.
- The current V1/V2 face-set and queue/video/live paths stay untouched. The isolated package is not imported from `ProcessMgr`, routes, workers, queue, or UI.

Detailed actual baseline, assets, test collection state, and handoff blockers are in `3dmm_stage_status.md`.


## 9. Stage 2 topology and kinematics

### 9.1 SO(3) numerics

`engine3d/kinematics.py` uses column-vector active rotations. For any finite vector `a`, use `s=max_i|a_i|` and `||a||=s*sqrt(sum_i((a_i/s)^2))` for `s>0`. For independent columns `a1,a2`, compute `b1=a1/||a1||`, `u2=a2-(b1ᵀa2)b1`, `b2=u2/||u2||`, `b3=b1×b2`, and `R=[b1 b2 b3]` (columns). The six-dimensional representation concatenates `R[:,0]` and `R[:,1]`, never a row-major reshape. Reject when `||a1||<=1e-8` or `||u2||<=max(1e-8,1e-6||a2||)`. `Rotation6DResult.valid` distinguishes an observation from fallback. Invalid input returns the last validated rotation or identity. Optional repair projects the least-aligned canonical axis orthogonal to `b1` and exactly normalizes it; it is marked `repaired=True`, remains `valid=False`, and is not a recovered observation.

For `W=[w]x`, `q=wᵀw`, and `theta=sqrt(q)`, the exponential is:
\[
\exp(W)=I+A W+B W^2,\quad A=\sin(\theta)/\theta,\quad
B=(1-\cos(\theta))/\theta^2=\tfrac12\left(\frac{\sin(\theta/2)}{\theta/2}\right)^2.
\]
For `q<1e-6`, use `A=1-q/6+q²/120` and `B=1/2-q/24+q²/720`. Select `q_safe=1` on the small branch before taking square roots in vectorized/autograd code. Then `exp(0)=I` and `d exp(w)/dw_i|_0=[e_i]x`.

For a validated rotation, let `k=0.5*vee(R-Rᵀ)`, `s=||k||`, `c=clip((trace(R)-1)/2,-1,1)`, and `theta=atan2(s,c)`. Away from zero and pi, `log(R)=(theta/s)k`. For `theta<1e-3`, use `(1+s²/6+3s⁴/40)k`. For `pi-theta<1e-3`, form
\[
H=\frac{(R+R^\mathsf{T})/2-cI}{1-c},\quad
j=\arg\max_i H_{ii},\quad axis=\operatorname{normalize}(H_{:,j}),
\]
orient the axis to agree with `k` when informative, otherwise use a deterministic sign, and verify `exp(log(R))=R`; use a validated eigenaxis fallback if needed. The logarithm is principal in `[0,pi]`; axis sign is ambiguous at pi. Do not differentiate through the pi cut. Geodesic error uses `R_err=R_refᵀR_est` and `atan2(||0.5*vee(R_err-R_errᵀ)||, clip((trace(R_err)-1)/2,-1,1))`, not `acos`.

`J_l(w)=I+B W+C_jW²`, with `C_j=(theta-sin(theta))/theta³` and small-q series `1/6-q/120+q²/5040`; `J_r(w)=J_l(-w)`. Convention: `log(exp(w+dw) @ exp(w).T) ~= J_l(w) @ dw`; finite differences verify this sign/side. `so3_update(..., side='left'|'right')` uses `exp(delta)@Q` or `Q@exp(delta)` consistently. For a near rotation `R_raw=U diag(sigma) Vᵀ`, `project_to_so3()` applies `U diag(1,1,det(UVᵀ)) Vᵀ` only after checking the input is close and proper; arbitrary matrices and reflections are rejected. Optimize local Lie increments rather than redundant 6D parameters in a later solver.

### 9.2 Topology, hierarchy, and LBS

`ModelAsset` remains authoritative for joint order and parent tree. The fixture deliberately has root index 1 and a child whose parent index is later in the array; no FLAME order is assumed. `local_frames[k]` map joint-rest coordinates into parent coordinates. Supplied local rotations are conjugated by those frames for hierarchy transforms; pose correctives use the original rest-frame rotations. Root rotation must be identity because global pose belongs in `Q`.

With raw PCA coefficients, `T_base=T_bar+reshape(S@beta+E@psi,[N,3])` and `T_P=T_base+reshape(P@rho,[N,3])`. Prior coordinates are `beta_i/std_beta_i` and `psi_i/std_psi_i`; already-standardized values are not divided twice (`pca_prior_coefficients()`). `rho=concat(vec_F(R_k-I))` for non-root joints in asset-array order; `P` is optional `[3N,9*(K-1)]`. Regress `J=J_reg@(T_bar+reshape(S@beta,[N,3]))`; add `E@psi` only through an explicit asset-qualified option. The root transform is `G_root=[I,j_root;0ᵀ,1]`; for each child in topological order, `G_k=G_parent@[R_k,j_k-j_parent+d_k;0ᵀ,1]`, where `d_k` is a parent-coordinate local offset applied once (zero by default and zero at root). Then `Gprime_k=G_k@[I,-j_k;0ᵀ,1]` and `vtilde_i=sum_k(weight[i,k]*Gprime_k@[T_P[i];1])`; the first three components are the posed vertex. `articulate()` requires `model_units='m'`; this prevents an unqualified fixture or scale from being reported as metric. It recomputes face and area-weighted vertex normals from the articulated mesh. No jaw slide is enabled by default.

For triangle edge `(i,j)` opposite angle `alpha`, add `0.5*cot(alpha)` with `cot(alpha)=dot(a,b)/||cross(a,b)||`; an interior edge sums the two adjacent half-terms, a boundary edge has one. The stiffness has `L_ij=-w_ij` for neighbors and `L_ii=sum_j w_ij`, hence is symmetric with zero row sums. `analyze_topology()` validates geometry indices, independent UV face indices, nonzero face areas, manifold edge incidence, consistent winding, connected components, and normalized area-weighted normals. `build_cotangent_laplacian()` retains negative cotangents for geometry stiffness. Degenerate faces may be removed only for the mask bake; the default topology audit rejects them.

### 9.3 Harmonic semantic mask

`harmonic_mask()` clamps cotangent weights to nonnegative values and solves `L_II m_I=-L_IB m_B` with FP64 SciPy sparse factorization; disjoint `B0` and `B1` are restored exactly and the returned mask is FP32. If clamping disconnects free vertices from a fixed vertex within a mesh component, it switches to positive symmetric normalized uniform graph weights `1/sqrt(deg_i*deg_j)`. Any component still lacking pins remains protected (`m=0`). Nonfinite values, out-of-range solutions beyond round-off, or relative residual above `1e-8` fail rather than being hidden. UV seams do not alter geometry-mask topology.

### 9.4 Qualification boundary

The tests use deterministic synthetic geometry only (`fixtures.py`); it is not a production asset and has no production rights claim. No installed head mesh, qualified GPU execution provider, actual-model rigid landmark set, or production deformation sweep was available. Stage 2 math is isolated and does not connect to the active swap path. Asset-specific support, metric scale, calibration, and any GPU claims remain unqualified until independently verified.

## 10. Isolated Stage 3B–7 reference contracts

These modules extend the contracts above but remain independent CPU references. They do not change the active 2D swap route, and their synthetic tests do not qualify a production asset, calibration, GPU backend, or rendered 3DMM output.

### 10.1 Stage 3B: oral synchronization and collision gate

- Lip contact is confidence-weighted and transfers only qualified oral motion. Backward TPS uses the radial kernel \(\phi(r^2)=\frac{1}{2}r^2\log(r^2)\); control degeneracy, singular solves, invalid loop domains, and folded Jacobians fail closed.
- Oral-layer sampling requires valid source support for every nonzero bilinear neighbor and composites in premultiplied form.
- A deterministic AABB hierarchy prunes triangle-pair checks. Stage B commits jaw/expression only when explicit lip/teeth collision and orientation checks pass; otherwise it rolls back to the rigid pose. Missing oral geometry is reported as unchecked, not as a pass.

### 10.2 Stage 4: binocular gaze and eye clearance

- Eye rotations are fitted from calibrated pupil reprojection with robust residual weighting and directional priors. Fixation is reported only for two observed rays with positive closest-approach parameters, valid camera-space depth, sufficient confidence, and gap within tolerance. Near-parallel, divergent/backward, skew, hidden, and low-confidence observations retain distinct statuses.
- Eye/lid clearance uses the explicit ellipsoid rig. If either eye violates lid clearance or self/cross-eye collision constraints, both geometry updates roll back together.

### 10.3 Stage 5: rasterization and surface relighting

- Rasterization clips triangles at the camera near plane, orders by camera-space \(Z\), and perspective-corrects positions, normals, and attributes; it uses the same calibration/crop contract as projection.
- Surface relighting operates in linear light with a fixed-reference SH gauge, preserves the high-frequency residual, and rejects unanchored free components rather than inventing an illumination solution.

### 10.4 Stage 5B: flow confidence and wrinkle transfer

- Forward/backward flow confidence is crop-aware and kept separate from geometric support. Wrinkle transfer uses \(R_t=\log(S_t)-\log(S_{\mathrm{low}})-H_0\) and applies that residual to the shadow-blended base, preventing the transferred wrinkle field from duplicating low-frequency illumination or shadow changes.

### 10.5 Stage 6: temporal blending and screened Poisson solve

- Temporal pose filtering operates on raw-observation SO(3) increments and pivot translation, per track. Multiband blending uses protected compositing for the target region.
- For each active pixel edge \((u,v)\), the Poisson objective is
  \[
  E(I)=\sum_{(u,v)}\|(I_v-I_u)-g_{uv}\|^2+
  \sum_p \mu_p\|I_p-I_{s,p}\|^2,
  \]
  where \(g_{uv}=g^t_{uv}+c_{uv}(g^s_{uv}-g^t_{uv})\) and \(c_{uv}\) is the average geometry confidence when both endpoints are supported, otherwise zero. Fixed target pixels provide Dirichlet boundaries. Unscreened components without a fixed boundary are rejected.

### 10.6 Stage 6B: optics and protected compositor

Exposure, blur, defocus, and intensity-noise deltas are evaluated in float-linear color. Noise seeds include project, shot, track, frame index, PTS, and config identity, so rerenders are deterministic while distinct sequence identities do not reuse a PTS-only sample. Target-protection and guided filtering remain part of the composite contract.

### 10.7 Stage 7: fail-closed orchestration

`Pipeline3DMM` validates the injected asset/capabilities, float-linear `[0,1]` render buffers, and strict per-track history order before advancing stages. Checkpoints are atomic and keyed to project/shot/track/frame/PTS/cache/model identity. The pipeline is default-off and fails closed; no production loader, app runtime selector, or UI control was added.
