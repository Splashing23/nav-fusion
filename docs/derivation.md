# Error-state derivation

Notation follows Solà, *Quaternion kinematics for the error-state Kalman filter*
(2017), which is worth reading in full if any of this is unclear. Everything here
is implemented in `src/eskf.rs`; the numbered blocks map onto
`continuous_jacobian` and `process_noise`.

## Frames and conventions

Two frames, and getting these wrong is the single most common way to waste a
weekend on a filter like this:

- **n**, the navigation frame: a local tangent plane, x north, y east, z **down**.
  Gravity is therefore `g_n = (0, 0, +9.80665)`.
- **b**, the body frame: x forward, y right, z down.

Every quaternion is `q_nb`, taking body-frame vectors into the navigation frame,
`v_n = q_nb * v_b`. `R` denotes the equivalent rotation matrix. `[a]_x` is the
skew-symmetric matrix with `[a]_x b = a × b`.

Euler angles, where they appear at all, are the aerospace 3-2-1 sequence and are
used only for setting up trajectories and for reporting.

## Nominal kinematics

The strapdown equations, driven by the measured specific force `a_m` and angular
rate `w_m` with the current bias estimates removed:

```
p_dot = v
v_dot = R (a_m - b_a) + g_n
q_dot = 0.5 * q ⊗ [0, w_m - b_g]
b_a_dot = 0            (random walk, no deterministic dynamics)
b_g_dot = 0
```

Note the sign convention on the accelerometer: it measures specific force, the
reaction to gravity, not gravity. A level stationary unit reads `(0, 0, -g)` in
a z-down body frame. Adding `g_n` after rotating into the navigation frame is
what recovers zero acceleration at rest. `src/strapdown.rs` implements this with
the exact exponential map for attitude and the midpoint attitude for the velocity
integral, which keeps velocity second-order accurate.

## The error state

Split the true state into a nominal part and a small error. Position, velocity
and the biases split additively; attitude cannot, so it splits multiplicatively:

```
p = p_hat + dp
v = v_hat + dv
q = q_hat ⊗ exp(dtheta)          <-- right multiplication
b_a = b_a_hat + db_a
b_g = b_g_hat + db_g
```

The error state is the 15-vector

```
dx = [ dp  dv  dtheta  db_a  db_g ]'
```

**The right multiplication matters.** Applying `exp(dtheta)` on the right makes
`dtheta` a rotation expressed in the *body* frame. Applying it on the left would
make it a navigation-frame error and change several Jacobian blocks below. Both
conventions are correct and both appear in the literature; mixing them is how you
get a filter that almost works.

In code, this pair of operations is `boxplus` and `boxminus` in `src/eskf.rs`.

## Error dynamics

Substituting the split into the nominal kinematics and dropping second-order
terms gives the continuous error dynamics. The attitude one is the only one that
takes real work; here is velocity, which shows the mechanism.

From `q = q_hat ⊗ exp(dtheta)` and `exp(dtheta) ≈ I + [dtheta]_x`:

```
R = R_hat (I + [dtheta]_x)
```

Substituting into `v_dot`, with `a = a_m - b_a_hat` the bias-corrected
measurement:

```
v_dot = R_hat (I + [dtheta]_x)(a - db_a) + g_n
      ≈ R_hat a + R_hat [dtheta]_x a - R_hat db_a + g_n
```

The nominal propagation already accounts for `R_hat a + g_n`, so what is left is
the error:

```
dv_dot = R_hat [dtheta]_x a - R_hat db_a
       = -R_hat [a]_x dtheta - R_hat db_a
```

using `[a]_x b = -[b]_x a` to move `dtheta` to the right. Collecting all five:

```
dp_dot     =  dv
dv_dot     = -R [a]_x dtheta - R db_a          + noise
dtheta_dot = -[w]_x dtheta - db_g              + noise
db_a_dot   =                                     noise
db_g_dot   =                                     noise
```

with `a = a_m - b_a_hat` and `w = w_m - b_g_hat`. So the non-zero blocks of `F`
are:

| block | value |
| --- | --- |
| `d(dp)/d(dv)` | `I` |
| `d(dv)/d(dtheta)` | `-R [a]_x` |
| `d(dv)/d(db_a)` | `-R` |
| `d(dtheta)/d(dtheta)` | `-[w]_x` |
| `d(dtheta)/d(db_g)` | `-I` |

The bias rows are entirely zero. Biases are random walks: no deterministic
dynamics, only process noise.

The `-R [a]_x` block is the physically interesting one. It says an attitude error
converts specific force into velocity error, at a rate proportional to how much
force you are pulling. It is also why the biases only become observable when the
trajectory manoeuvres, and why the parked case in the README goes overconfident.

### Discretisation

```
Phi = I + F dt + (F dt)^2 / 2
```

First order is the usual choice and is fine at 200 Hz. The second-order term
costs one 15×15 product and tightens the agreement with a numerically computed
transition matrix from about `1e-3` to `1e-6`, which is what makes
`analytic_transition_matrix_matches_numerical` a sharp test rather than a
formality.

## Process noise

Four continuous-time densities: accelerometer white noise `sigma_a`, gyro white
noise `sigma_g`, and the two bias random walks `sigma_ba`, `sigma_bg`. Discretised
over `dt`:

```
Q_pp = sigma_a^2 dt^3 / 3  I
Q_pv = Q_vp = sigma_a^2 dt^2 / 2  I
Q_vv = sigma_a^2 dt  I
Q_tt = sigma_g^2 dt  I
Q_ba = sigma_ba^2 dt  I
Q_bg = sigma_bg^2 dt  I
```

The `dt^3/3` and `dt^2/2` terms in the position/velocity block are the exact
integrals for white acceleration driving a double integrator, not fudge factors.

Two simplifications: no rotation appears, because the accelerometer noise is
isotropic and `R sigma^2 I R' = sigma^2 I`; and the attitude/gyro-bias
cross-covariance is dropped, being several orders of magnitude below the diagonal
over a 5 ms step.

## GNSS update

Loosely coupled, so the measurement is already-resolved position and velocity:

```
z = [ p_gnss ; v_gnss ]
```

Which makes the measurement model linear in the error state — the entire reason
loose coupling is easy:

```
H = [ I 0 0 0 0 ]      (6 x 15)
    [ 0 I 0 0 0 ]
```

with residual `y = z - [p_hat ; v_hat]` and `R = diag(sigma_p^2, sigma_v^2)`.
Standard Kalman update:

```
S  = H P H' + R
K  = P H' S^-1
dx = K y
```

Two details in the implementation worth calling out.

**Chi-square gate.** `NIS = y' S^-1 y` is chi-square distributed with 6 degrees
of freedom under the hypothesis that the fix is good. Fixes above the 99.9th
percentile (22.458) are rejected. On a clean run this throws away about 0.1–0.2%
of fixes, which is the expected false-rejection rate.

**Joseph form.** The covariance update is

```
P = (I - K H) P (I - K H)' + K R K'
```

rather than `(I - K H) P`. The two are algebraically identical, but the short
form loses symmetry to round-off after a few thousand updates and eventually
stops being positive definite. The long form does not.

## Injection and reset

The correction is folded into the nominal state through `boxplus`, using the
exact exponential map so the quaternion stays unit-norm without an explicit
renormalisation:

```
p_hat += dp,   v_hat += dv,   q_hat = q_hat ⊗ exp(dtheta),
b_a_hat += db_a,   b_g_hat += db_g
```

Then the error state is zero again by definition. But the covariance was
expressed about the *old* linearisation point, and folding `dtheta` into the
quaternion moved it. To first order the change of variables is

```
G = blkdiag(I, I, I - [dtheta/2]_x, I, I)
P = G P G'
```

This is a small effect — `dtheta` is on the order of `1e-4` rad in steady state,
so `G` differs from the identity by about the same — and plenty of
implementations skip it. It is the difference between a filter that is properly
consistent and one that is very slightly optimistic, and since the whole point of
the exercise was to measure consistency, it is here.

## Why the error state at all

Three reasons, in the order they became convincing while building this:

1. **The covariance is non-singular.** Three parameters for three degrees of
   freedom. A quaternion in the covariance gives a rank-3 matrix in a 4×4 slot,
   and every Cholesky downstream has to be defended against it.
2. **The linearisation point is always good.** The error state is zero after
   every update, so `F` is evaluated where the approximation is tightest. A
   total-state EKF linearises about an estimate that may be far from truth.
3. **The nominal state is never linearised.** It runs through the full nonlinear
   strapdown integrator at IMU rate. Only the small error is approximated, and
   small is exactly where a first-order approximation is valid.
