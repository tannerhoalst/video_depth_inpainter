# Geometry contract

This document is the single source of truth for coordinate frames, transforms, projection, depth,
range, visibility, masks, and stereo rendering. The production target is immersive stereoscopic
VR180. Rectilinear stereo remains a diagnostic and compatibility mode.

## 1. Coordinate system and units

Camera coordinates follow the computer-vision convention:

- $+x$: image right;
- $+y$: image down;
- $+z$: forward from the camera;
- translation and depth: metres;
- focal length and principal point: pixels;
- rotation: right-handed.

A pixel is $p=(u,v)$, with homogeneous form $\tilde p=(u,v,1)^\top$. Pixel centers use the
same convention everywhere; implementations must not mix corner-aligned and center-aligned grids.

## 2. Projection models and intrinsics

Every image artifact declares a projection model. A matrix $K$ is valid only for a pinhole image;
it must never be attached to a spherical image as if it described that image's rays. Projection
models expose paired pixel-to-ray and ray-to-pixel operators under the pixel-center convention in
Section 1.

### 2.1 Pinhole projection

The pinhole intrinsic matrix is

$$
K=
\begin{bmatrix}
f_x&s&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}.
$$

The default assumes zero skew, but does not assume $f_x=f_y$ or an exactly centered principal
point when calibration is available.

For a resize from $(W,H)$ to $(W',H')$, with $a_x=W'/W$ and $a_y=H'/H$, update

$$
f_x'=a_xf_x,\quad f_y'=a_yf_y,\quad c_x'=a_xc_x,\quad c_y'=a_yc_y
$$

under the repository's fixed pixel-center convention. Cropping by offset $(o_x,o_y)$ changes
$c_x\leftarrow c_x-o_x$ and $c_y\leftarrow c_y-o_y$.

### 2.2 Canonical VR180 projection

The canonical internal VR180 image for each eye is a $180^\circ\times180^\circ$
half-equirectangular map of the front hemisphere. For a per-eye image of size $(W,H)$, pixel center
$(u,v)$ maps to longitude $\lambda$ and latitude $\phi$ as

$$
\lambda=\pi\left(\frac{u+\tfrac12}{W}-\frac12\right),
\qquad
\phi=\pi\left(\frac12-\frac{v+\tfrac12}{H}\right).
$$

Latitude is positive upward even though image $+y$ points downward. The unit ray in eye-camera
coordinates is

$$
\hat r(\lambda,\phi)=
\begin{bmatrix}
\cos\phi\sin\lambda\\
-\sin\phi\\
\cos\phi\cos\lambda
\end{bmatrix}.
$$

For a finite nonzero direction $q$, let $\hat q=q/\lVert q\rVert_2$. Its inverse projection is

$$
\lambda=\operatorname{atan2}(\hat q_x,\hat q_z),
\qquad
\phi=\operatorname{atan2}
\left(-\hat q_y,\sqrt{\hat q_x^2+\hat q_z^2}\right),
$$

followed by the inverse pixel-center map. The front-hemisphere validity condition is
$\hat q_z\ge0$ with $|\lambda|,|\phi|\le\pi/2$. Longitude is undefined at an exact vertical pole;
serialization uses the canonical value $\lambda=0$, while rasterization treats all longitudes at
that pole as the same direction.

The internal projection is independent of container packing. Export may use Spherical Video V2
mesh metadata, half-equirectangular signaling, or another explicitly validated VR180 profile, but
the manifest must record the exact sphere-to-texture mapping.

### 2.3 Other source projections

Calibrated fisheye, dual-fisheye, and vendor mesh inputs use their declared ray functions. They are
not first treated as pinhole images. A conventional rectilinear source covers only the angular
footprint of its calibrated field of view; reprojecting it onto a VR180 canvas leaves the remaining
hemisphere unsupported. Stretching a rectilinear frame to $180^\circ\times180^\circ$ is forbidden.

## 3. Depth and range conventions

All stored pinhole `depth` arrays represent optical-axis depth

$$
Z=X_z>0
$$

in metres. They do not represent Euclidean distance from the camera center.

Backprojection and projection are

$$
X=ZK^{-1}\tilde p,
\qquad
\pi_K(X)=
\begin{bmatrix}
f_xX_x/X_z+sX_y/X_z+c_x\\
f_yX_y/X_z+c_y
\end{bmatrix}.
$$

If an imported dataset stores ray distance $R=\lVert X\rVert_2$, convert it before saving:

$$
Z=\frac{R}{\lVert K^{-1}\tilde p\rVert_2}.
$$

Every dataset preparation path must include an analytic test that projects a known plane and
recovers the expected depth. The manifest should record the source depth convention and conversion.

A spherical camera has no single optical axis suitable for a dense depth image. Spherical
artifacts therefore store `range`, never `depth`:

$$
R=\lVert X\rVert_2>0,
\qquad
X=R\hat r(u,v).
$$

Visibility competition in a spherical target uses the smallest positive target-eye range. When a
pinhole source point is rendered into a spherical target, transform its 3D point first and compute
target range afterward. A numeric array must not change between optical-axis depth and range merely
because a projection mode changed; the field name, unit, and representation tag change together.

Inverse depth is

$$
\rho=\frac{1}{\max(Z,\varepsilon_Z)}.
$$

Invalid, nonfinite, nonpositive, and out-of-range depths are represented by a separate validity
mask. A numeric fill value is never itself a validity signal.

## 4. Poses and transform direction

$T_{ab}$ maps coordinates from frame $b$ into frame $a$:

$$
\bar X_a=T_{ab}\bar X_b,
\qquad
T_{ab}=\begin{bmatrix}R_{ab}&t_{ab}\\0&1\end{bmatrix}.
$$

Dataset poses are world-from-camera transforms $T_{wc,t}$. Therefore

$$
T_{t\leftarrow s}=T_{wc,t}^{-1}T_{wc,s}.
$$

Artifact names may use `src_to_tgt`, but mathematical notation always includes the arrow or both
frame labels. Unit tests must verify identity, pure translation, pure rotation, inverse
composition, and round-trip projection.

## 5. Temporal forward warp

To forward-warp source depth into target frame $t$:

1. Backproject every valid source pixel:
   $X_s=Z_sK_s^{-1}\tilde p_s$.
2. Transform: $X_t=R_{t\leftarrow s}X_s+t_{t\leftarrow s}$.
3. Reject $X_{t,z}\le0$.
4. Project with $K_t$.
5. Rasterize into the target using a z-buffer in target-camera $Z$.

The operator returns target depth, source coordinates, and a binary coverage mask. For multiple
samples at one target pixel, the smallest positive target $Z$ wins.

Nearest-pixel splatting is acceptable for tests but creates cracks. Production rendering uses a
subpixel footprint with depth-aware competition. Color and every source-attached attribute must
use the same winning sample or normalized visible-surface weights.

## 6. Temporal pull warp

For differentiable target-grid sampling, use a target reference depth $Z_t$:

$$
X_t=Z_tK_t^{-1}\tilde p_t,
\quad
X_s=T_{s\leftarrow t}X_t,
\quad
p_s=\pi_{K_s}(X_s).
$$

Sample the source with bilinear interpolation. Pull validity requires:

- valid target reference depth;
- positive source-camera depth;
- source coordinate inside the strict sampling bounds;
- visibility agreement when a source depth test is available.

`grid_sample` normalized-coordinate settings are part of the operator contract. The repository
must use one `align_corners` convention and test the identity warp at pixel centers.

## 7. Visibility and covisibility

A target-frame point is covisible in source frame $s$ when:

1. its projection lies in bounds;
2. its transformed depth is positive;
3. its projected depth agrees with the visible source depth within a tolerance.

For source depth $Z_s$ sampled at projected coordinate $p_s$, a symmetric robust test is

$$
|Z_{\mathrm{proj}}-Z_s(p_s)|
\le \tau_{\mathrm{abs}}+\tau_{\mathrm{rel}}Z_s(p_s).
$$

A one-sided test may be used for a clearly defined z-buffer query, but its semantics must be named
and tested. A zero absolute tolerance is not robust to quantization, interpolation, or noisy depth.

Temporal covisibility and stereo visibility are different artifacts. Never use one as an alias for
the other.

## 8. Masked reductions

Directional temporal quantities always travel with masks. Given values $x_i$ and validity
$m_i$, masked minimum and maximum reduce only entries with $m_i=1$. When all directions are
invalid, they return a finite storage fill and `valid_any=0`.

For downsampling a sentinel-filled dense quantity:

$$
x_{\mathrm{low}}=
\frac{\operatorname{avgpool}(mx)}
{\operatorname{avgpool}(m)+\varepsilon},
\qquad
m_{\mathrm{low}}=\mathbf 1[\operatorname{maxpool}(m)>0].
$$

Consumers must reapply $m_{\mathrm{low}}$ before normalization, pooling, loss reduction, or
channel mixing. The fill value does not mean perfect agreement.

## 9. Rectilinear stereo rig

The monocular input is the left view. For a rectified virtual right camera whose center is
$B>0$ metres to the right of the left camera,

$$
R_{R\leftarrow L}=I,
\qquad
t_{R\leftarrow L}=(-B,0,0)^\top.
$$

For equal rectified intrinsics:

$$
u_R=u_L-\frac{f_xB}{Z_L},
\qquad
v_R=v_L,
\qquad
d=u_L-u_R=\frac{f_xB}{Z_L}.
$$

The implementation should still call the general 3D projector rather than embedding this scalar
formula into unrelated modules. The formula is the analytic test oracle.

The baseline is a creative and comfort control, not guaranteed physical recovery of the camera
that originally filmed the scene. Its sign must be reversed for right-to-left training examples.

## 10. Spherical VR180 stereo rig

The source camera is the left eye unless a separate cyclopean-to-eye calibration is declared. The
default parallel-eye rig retains

$$
R_{R\leftarrow L}=I,
\qquad
t_{R\leftarrow L}=(-B,0,0)^\top.
$$

The two output textures use the same angular grid but different eye origins. For a source point
$X_L$, the right-eye point and output ray are

$$
X_R=R_{R\leftarrow L}X_L+t_{R\leftarrow L},
\qquad
\hat r_R=\frac{X_R}{\lVert X_R\rVert_2}.
$$

Project $\hat r_R$ with the spherical operator in Section 2.2 and z-buffer by
$R_R=\lVert X_R\rVert_2$. Per-eye ray origins are part of the geometry; shifting an already
projected texture horizontally is not stereo rendering.

For a conventional rectilinear source, map each valid source pixel to 3D. Reproject it from the
original left-eye origin for the left spherical target, and transform it with
$T_{R\leftarrow L}$ for the synthesized right spherical target. Pixels outside the source camera's angular footprint are
`unsupported_periphery`, not stereo disocclusions. They require separately declared peripheral
completion for both eyes. Pixels inside the source footprint that are hidden only by the eye
translation are stereo disocclusions.

### 10.1 Pole, boundary, and atlas handling

The half-equirectangular left and right boundaries are distinct rear-hemisphere boundaries; they
must not use periodic padding or wraparound blending. The north and south poles are coordinate
singularities where longitude collapses. Production rendering and learned processing should use
overlapping spherical tangent tiles or a cubemap-like internal atlas, then resample once to the
canonical VR180 texture.

Atlas requirements are:

- tiles/faces share the same analytic per-eye rays;
- overlap blending is solid-angle-aware and depth-aware;
- a nearer surface wins consistently on both sides of every atlas seam;
- no convolution, optical-flow sample, or temporal blend crosses an eye-packing boundary or the
  rear boundary of the front hemisphere;
- losses and aggregate metrics weight an equirectangular pixel by its solid angle, proportional to
  $\cos\phi$ away from the discretized pole cap;
- pole-cap values are fused in direction space rather than independently for every duplicated
  longitude sample.

Seams introduced only by temporal windows or model tiles remain separate from spherical atlas
seams and are reported independently.

## 11. Stereo renderer outputs

For each target-eye pixel, the renderer emits:

- `rgb_warp`: visible source color;
- `depth_target`: z-buffered right-camera optical-axis depth for a pinhole target only;
- `range_target`: z-buffered target-eye range for a spherical target only;
- `source_uv`: winning left-eye coordinate;
- `coverage`: at least one source footprint contributed;
- `disocclusion`: no source surface covers the target pixel;
- `collision`: multiple materially different depths competed;
- `edge_uncertainty`: proximity to a depth discontinuity or unstable footprint;
- `warp_confidence`: confidence in the winning geometry;
- `provenance`: categorical source-supported/blended/generated status.

VR180 additionally distinguishes `unsupported_periphery` from `stereo_disocclusion`, records the
immutable target projection descriptor, and tracks which atlas tile supplied each sample. Exactly
one of `depth_target` and `range_target` is present.

The canonical hard inpaint seed is

$$
M_{\mathrm{seed}}
=\neg\mathrm{coverage}
\lor \mathrm{invalid\_geometry}
\lor \mathrm{unresolved\_collision}.
$$

The editable mask may add a narrow, resolution-scaled band around uncertain geometry:

$$
M_{\mathrm{edit}}
=\operatorname{dilate}(M_{\mathrm{seed}},r)
\lor[\mathrm{edge\_uncertainty}>\tau_e]
\lor[\mathrm{warp\_confidence}<\tau_w].
$$

Temporal reprojection risk may modulate $M_{\mathrm{edit}}$, but cannot define disocclusion.

## 12. Stereo strength and convergence control

### 12.1 Rectilinear output

Raw disparity is computed from the final refined depth and a single physical transform. The
exporter selects one effective baseline $B_{\mathrm{eff}}\le B_{\mathrm{requested}}$ per shot from
robust angular-parallax statistics. It does not clamp individual disparities or shift the rendered
texture for convergence; either operation would make output pixels inconsistent with the declared
right-eye origin.

### 12.2 VR180 output

Equirectangular pixel displacement is not a globally valid disparity measure. Even with parallel
eye orientations, corresponding pixels follow spherical epipolar great circles and need not have
zero vertical texture displacement near the poles. For corresponding unit directions
$\hat r_L,\hat r_R$, measure binocular angular parallax

$$
\delta_{\mathrm{ang}}=\arccos
\left(\operatorname{clamp}(\hat r_L^\top\hat r_R,-1,1)\right)
$$

and decompose the correspondence into horizontal and vertical components in the viewer's local
tangent plane. Comfort gates operate on these angular components after the declared headset/player
projection, not on raw equirectangular pixels or a fraction of encoded width.

The production default is a parallel-eye rig with zero parallax at infinity. A global texture
shift or toe-in rotation is forbidden as a convergence control because it creates direction-
dependent vertical error. Stereo strength is reduced by a shot-smoothed effective baseline or a
validated, order-preserving depth remap. Any finite-convergence transform requires its own
spherical derivation, metadata, and headset validation.

## 13. Dynamic motion

Camera-pose warping explains only rigid background motion. For a moving point, use a separate
correspondence field $F_{s\to t}$ or scene flow. Dynamic support is valid only when correspondence
passes forward/backward consistency and occlusion checks.

Without reliable dynamic correspondence:

- mark rigid residuals as unsupported rather than geometrically wrong depth;
- do not impose temporal equality losses on the moving point;
- retain per-frame metric anchoring;
- allow the video inpainter to use appearance motion, not camera SE(3), for generated pixels.

## 14. Required analytic tests

Geometry changes are incomplete until these pass:

1. identity warp reproduces coordinates and depth;
2. pure rectified stereo translation matches $d=f_xB/Z$;
3. nearer samples win the z-buffer independent of input order;
4. forward and inverse transforms compose to identity;
5. resize/crop intrinsics preserve projected coordinates;
6. ray-distance conversion recovers constant plane $Z$;
7. invalid directions never win masked min/max;
8. validity-aware pooling cannot turn unsupported pixels into low residual;
9. left-to-right and right-to-left training directions have opposite disparity signs;
10. projected vertical disparity is zero for the rectified rig within numerical tolerance.
11. every VR180 pixel-center ray has unit norm and lies in the front hemisphere;
12. spherical pixel-to-ray-to-pixel round trips away from the exact poles;
13. all longitudes converge to one direction at each exact pole;
14. spherical z-buffer competition selects the nearest target-eye range;
15. a point at infinity has zero binocular angular parallax for the parallel-eye rig;
16. atlas rendering agrees across overlapping face seams without foreground/background reversal;
17. no sample wraps across the two rear boundaries or across packed eye images;
18. solid-angle-weighted reductions are invariant within tolerance to equivalent VR180 raster
    resolutions.
