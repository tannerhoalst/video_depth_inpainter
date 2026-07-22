# Geometry contract

This document is the single source of truth for coordinate frames, transforms, projection, depth,
visibility, masks, and stereo rendering.

## 1. Coordinate system and units

Camera coordinates follow the computer-vision convention:

- \(+x\): image right;
- \(+y\): image down;
- \(+z\): forward from the camera;
- translation and depth: metres;
- focal length and principal point: pixels;
- rotation: right-handed.

A pixel is \(p=(u,v)\), with homogeneous form \(\tilde p=(u,v,1)^\top\). Pixel centers use the
same convention everywhere; implementations must not mix corner-aligned and center-aligned grids.

## 2. Intrinsics

The pinhole intrinsic matrix is

\[
K=
\begin{bmatrix}
f_x&s&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}.
\]

The default assumes zero skew, but does not assume \(f_x=f_y\) or an exactly centered principal
point when calibration is available.

For a resize from \((W,H)\) to \((W',H')\), with \(a_x=W'/W\) and \(a_y=H'/H\), update

\[
f_x'=a_xf_x,\quad f_y'=a_yf_y,\quad c_x'=a_xc_x,\quad c_y'=a_yc_y
\]

under the repository's fixed pixel-center convention. Cropping by offset \((o_x,o_y)\) changes
\(c_x\leftarrow c_x-o_x\) and \(c_y\leftarrow c_y-o_y\).

## 3. Depth convention

All stored `depth` arrays represent optical-axis depth

\[
Z=X_z>0
\]

in metres. They do not represent Euclidean distance from the camera center.

Backprojection and projection are

\[
X=ZK^{-1}\tilde p,
\qquad
\pi_K(X)=
\begin{bmatrix}
f_xX_x/X_z+sX_y/X_z+c_x\\
f_yX_y/X_z+c_y
\end{bmatrix}.
\]

If an imported dataset stores ray distance \(R=\lVert X\rVert_2\), convert it before saving:

\[
Z=\frac{R}{\lVert K^{-1}\tilde p\rVert_2}.
\]

Every dataset preparation path must include an analytic test that projects a known plane and
recovers the expected depth. The manifest should record the source depth convention and conversion.

Inverse depth is

\[
\rho=\frac{1}{\max(Z,\varepsilon_Z)}.
\]

Invalid, nonfinite, nonpositive, and out-of-range depths are represented by a separate validity
mask. A numeric fill value is never itself a validity signal.

## 4. Poses and transform direction

\(T_{ab}\) maps coordinates from frame \(b\) into frame \(a\):

\[
\bar X_a=T_{ab}\bar X_b,
\qquad
T_{ab}=\begin{bmatrix}R_{ab}&t_{ab}\\0&1\end{bmatrix}.
\]

Dataset poses are world-from-camera transforms \(T_{wc,t}\). Therefore

\[
T_{t\leftarrow s}=T_{wc,t}^{-1}T_{wc,s}.
\]

Artifact names may use `src_to_tgt`, but mathematical notation always includes the arrow or both
frame labels. Unit tests must verify identity, pure translation, pure rotation, inverse
composition, and round-trip projection.

## 5. Temporal forward warp

To forward-warp source depth into target frame \(t\):

1. Backproject every valid source pixel:
   \(X_s=Z_sK_s^{-1}\tilde p_s\).
2. Transform: \(X_t=R_{t\leftarrow s}X_s+t_{t\leftarrow s}\).
3. Reject \(X_{t,z}\le0\).
4. Project with \(K_t\).
5. Rasterize into the target using a z-buffer in target-camera \(Z\).

The operator returns target depth, source coordinates, and a binary coverage mask. For multiple
samples at one target pixel, the smallest positive target \(Z\) wins.

Nearest-pixel splatting is acceptable for tests but creates cracks. Production rendering uses a
subpixel footprint with depth-aware competition. Color and every source-attached attribute must
use the same winning sample or normalized visible-surface weights.

## 6. Temporal pull warp

For differentiable target-grid sampling, use a target reference depth \(Z_t\):

\[
X_t=Z_tK_t^{-1}\tilde p_t,
\quad
X_s=T_{s\leftarrow t}X_t,
\quad
p_s=\pi_{K_s}(X_s).
\]

Sample the source with bilinear interpolation. Pull validity requires:

- valid target reference depth;
- positive source-camera depth;
- source coordinate inside the strict sampling bounds;
- visibility agreement when a source depth test is available.

`grid_sample` normalized-coordinate settings are part of the operator contract. The repository
must use one `align_corners` convention and test the identity warp at pixel centers.

## 7. Visibility and covisibility

A target-frame point is covisible in source frame \(s\) when:

1. its projection lies in bounds;
2. its transformed depth is positive;
3. its projected depth agrees with the visible source depth within a tolerance.

For source depth \(Z_s\) sampled at projected coordinate \(p_s\), a symmetric robust test is

\[
|Z_{\mathrm{proj}}-Z_s(p_s)|
\le \tau_{\mathrm{abs}}+\tau_{\mathrm{rel}}Z_s(p_s).
\]

A one-sided test may be used for a clearly defined z-buffer query, but its semantics must be named
and tested. A zero absolute tolerance is not robust to quantization, interpolation, or noisy depth.

Temporal covisibility and stereo visibility are different artifacts. Never use one as an alias for
the other.

## 8. Masked reductions

Directional temporal quantities always travel with masks. Given values \(x_i\) and validity
\(m_i\), masked minimum and maximum reduce only entries with \(m_i=1\). When all directions are
invalid, they return a finite storage fill and `valid_any=0`.

For downsampling a sentinel-filled dense quantity:

\[
x_{\mathrm{low}}=
\frac{\operatorname{avgpool}(mx)}
{\operatorname{avgpool}(m)+\varepsilon},
\qquad
m_{\mathrm{low}}=\mathbf 1[\operatorname{maxpool}(m)>0].
\]

Consumers must reapply \(m_{\mathrm{low}}\) before normalization, pooling, loss reduction, or
channel mixing. The fill value does not mean perfect agreement.

## 9. Rectified stereo rig

The monocular input is the left view. For a rectified virtual right camera whose center is
\(B>0\) metres to the right of the left camera,

\[
R_{R\leftarrow L}=I,
\qquad
t_{R\leftarrow L}=(-B,0,0)^\top.
\]

For equal rectified intrinsics:

\[
u_R=u_L-\frac{f_xB}{Z_L},
\qquad
v_R=v_L,
\qquad
d=u_L-u_R=\frac{f_xB}{Z_L}.
\]

The implementation should still call the general 3D projector rather than embedding this scalar
formula into unrelated modules. The formula is the analytic test oracle.

The baseline is a creative and comfort control, not guaranteed physical recovery of the camera
that originally filmed the scene. Its sign must be reversed for right-to-left training examples.

## 10. Stereo renderer outputs

For each right-eye target pixel, the renderer emits:

- `rgb_warp`: visible source color;
- `depth_target`: z-buffered right-camera depth;
- `source_uv`: winning left-eye coordinate;
- `coverage`: at least one source footprint contributed;
- `disocclusion`: no source surface covers the target pixel;
- `collision`: multiple materially different depths competed;
- `edge_uncertainty`: proximity to a depth discontinuity or unstable footprint;
- `warp_confidence`: confidence in the winning geometry;
- `provenance`: categorical source-supported/blended/generated status.

The canonical hard inpaint seed is

\[
M_{\mathrm{seed}}
=\neg\mathrm{coverage}
\lor \mathrm{invalid\_depth}
\lor \mathrm{unresolved\_collision}.
\]

The editable mask may add a narrow, resolution-scaled band around uncertain geometry:

\[
M_{\mathrm{edit}}
=\operatorname{dilate}(M_{\mathrm{seed}},r)
\lor[\mathrm{edge\_uncertainty}>\tau_e]
\lor[\mathrm{warp\_confidence}<\tau_w].
\]

Temporal reprojection risk may modulate \(M_{\mathrm{edit}}\), but cannot define disocclusion.

## 11. Disparity and convergence control

Raw disparity is computed from the final refined depth. A global horizontal convergence shift
\(c\) produces display disparity

\[
d_{\mathrm{display}}(x)=d(x)-c.
\]

The exporter selects effective baseline \(B_{\mathrm{eff}}\le B_{\mathrm{requested}}\) and convergence
shift from robust valid-depth statistics. Limits are expressed both in pixels and as a fraction of
display width. The exact comfort policy is a product configuration validated by user testing; it
must not be hidden inside a learned model.

Local disparity limiting, if enabled, must be spatially and temporally smooth and must preserve
depth ordering. Abrupt clipping creates cardboard layers and temporal pumping.

## 12. Dynamic motion

Camera-pose warping explains only rigid background motion. For a moving point, use a separate
correspondence field \(F_{s\to t}\) or scene flow. Dynamic support is valid only when correspondence
passes forward/backward consistency and occlusion checks.

Without reliable dynamic correspondence:

- mark rigid residuals as unsupported rather than geometrically wrong depth;
- do not impose temporal equality losses on the moving point;
- retain per-frame metric anchoring;
- allow the video inpainter to use appearance motion, not camera SE(3), for generated pixels.

## 13. Required analytic tests

Geometry changes are incomplete until these pass:

1. identity warp reproduces coordinates and depth;
2. pure rectified stereo translation matches \(d=f_xB/Z\);
3. nearer samples win the z-buffer independent of input order;
4. forward and inverse transforms compose to identity;
5. resize/crop intrinsics preserve projected coordinates;
6. ray-distance conversion recovers constant plane \(Z\);
7. invalid directions never win masked min/max;
8. validity-aware pooling cannot turn unsupported pixels into low residual;
9. left-to-right and right-to-left training directions have opposite disparity signs;
10. projected vertical disparity is zero for the rectified rig within numerical tolerance.

