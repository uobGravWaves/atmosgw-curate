# Relations used by the code

Each relation has an ID, cited in code and documents as `[R1]` and so on, its assumptions, and its status. "New derivation" means derived for this package (not taken from a publication); it stays UNVERIFIED until checked by a second person, and the numerical check named under it is the only check so far. No published value or equation number is used here.

Conventions: lengths in km, wavenumbers in rad/km, angles in degrees unless a formula says radians, pressure in hPa, altitude in km (US Standard Atmosphere, via `atmosgw.curate.atmosphere`). The Earth is a sphere of radius 6371 km (`atmosgw.curate.geodesy`).

## R1 Gaussian response of a plane wave

A plane wave T' = a cos(k_x E + k_y N + m (z - z0) + phi) in local east (E), north (N) and altitude (z), sampled with a three-dimensional Gaussian weight centred at the point where E = N = 0, z = z0, has the value

    a R cos(phi),    R = exp( -( (k_along s_along)^2 + (k_across s_across)^2 + (m s_vertical)^2 ) / 2 )

with k_along = k_x sin A + k_y cos A, k_across = -k_x cos A + k_y sin A, where A is the line-of-sight azimuth and s are the Gaussian standard deviations (R3). The weighted mean of the sine part is zero because the weight is even. A blob displaced from the reference point sees the same wave with phase phi + k . (E, N) of its centre.

- Assumptions: infinite Gaussian (no truncation, no discretisation); the wave is plane in the local tangent coordinates (on the sphere the plane-wave and the blob geometry differ by of order k d L / R for a centre d from the reference point and a blob node distance L).
- Status: new derivation (the Fourier transform of a Gaussian). Checked numerically by `tests/test_engine_analytic.py::test_plane_wave_at_its_reference_point` (largest error 1.9e-8 of the amplitude over 5 azimuths and 4 waves), `test_oblique_wave_distinguishes_the_true_geometry` and `test_displaced_blob_gets_the_phase_of_its_centre`.

## R2 Uniform-node alias bound and node-count rule

The weighted mean of exp(i k x) over n evenly spaced nodes with spacing h and weights proportional to a Gaussian density of standard deviation s is, by the Poisson summation formula, the sum over integers q of the Gaussian response at k + 2 pi q / h. The q = 0 term is R1; the nearest alias is about exp( -(s (2 pi / h - k))^2 / 2 ). Requiring it to be below eps gives

    h <= 2 pi / ( k + c / s ),    c = sqrt( 2 ln(1 / eps) ),

and n is the smallest odd number with h = 2 e s / (n - 1) not above this, for nodes spanning +/- e s (`quadrature.fine_grid_required`; at least 3). Truncating the nodes at +/- e s changes the response by up to about the Gaussian tail mass 2 Q(e): 6.3e-5 for e = 4, 3.8e-8 for e = 5.5, 2e-9 for e = 6 (the weights are renormalised over the nodes kept, so the effect is of that order, not exactly that).

- Assumptions: one axis at a time; weights not renormalised after the alias is counted; the bound is for the amplitude of a single wave of wavenumber at most k.
- Status: new derivation. Checked numerically by `tests/test_templates.py::test_nodes_required_follows_the_bound` and `test_discretised_response_is_close_to_gaussian_where_helper_says`, and indirectly by the plane-wave tests of R1, which use node counts from the rule with eps = 1e-7 and e = 6 and find errors of 2e-8 or less.

## R3 FWHM to standard deviation

    sigma = FWHM / (2 sqrt(2 ln 2)) = FWHM / 2.35482...

- Assumptions: the instrument's stated width is the full width at half maximum of a Gaussian weighting function (whether it is, for each instrument, is a question for `docs/characterisations.md`).
- Status: standard identity. Checked numerically by `tests/test_templates.py::test_fwhm_sigma_relation`.

## R4 Blob frame, rotation and great-circle placement

The blob frame has X along the horizontal line of sight, Y across it (to the left of +X) and z vertical; the azimuth A of +X is in degrees clockwise from north. An offset (X, Y) is

    east = X sin A - Y cos A,    north = X cos A + Y sin A

(for A = 0, +X is north and +Y is west), which is the matrix [cos(90-A) -sin(90-A); sin(90-A) cos(90-A)] applied to [X; Y]. A node is placed at great-circle distance hypot(east, north) and bearing atan2(east, north) from the measurement position. The centre altitude is the altitude of the measurement pressure in the US Standard Atmosphere and a node at vertical offset dz has the pressure of altitude z_c + dz.

- Assumptions: spherical Earth; vertical distances are standard-atmosphere kilometres (the altitude of the pressure in the US Standard Atmosphere, as MATLAB's `p2h`), true kilometres only where the model's scale height matches the standard atmosphere's; the line-of-sight azimuth stored by each loader is the bearing of +X (UNVERIFIED for each instrument: see `docs/characterisations.md`).
- Status: new derivation of the rotation; the matrix form is the MATLAB code's (`sampling_core_v3.m`, see `docs/quirks.md`). Checked numerically by `tests/test_templates.py::test_plus_x_is_at_bearing_a_and_plus_y_at_a_minus_90` (bearings to 1e-6 degree at 100 km) and `test_zero_offset_is_the_centre_and_matlab_matrix`.

## R5 The factored identity

On a grid whose pressure levels are the same in every column, trilinear interpolation at a point is the product of a bilinear (horizontal) stencil b_c over four columns and a linear-in-log-pressure (vertical) stencil l_k over two levels, and whether a node is on the grid is the product of a horizontal and a vertical condition. The horizontal nodes of a blob (indexed n, weight w_n) are the same at every height and the vertical nodes (indexed j, weight u_j) are the same in every column, so the sum over all nodes is

    sum_{n,j} w_n u_j sum_{c,k} b_{nc} l_{jk} T[k,c] = sum_{c,k} H[c] V[k] T[k,c],
    H[c] = sum_n w_n b_{nc},    V[k] = sum_j u_j l_{jk}

with sums over the on-grid nodes. The valid weight is (sum of w_n over on-grid n)(sum of u_j over on-grid j). It is the same discrete sum as the direct route, not an approximation.

- Assumptions: no missing values (otherwise R6 applies node by node); fixed pressure levels (for levels that vary between columns see R7 and R8); view zenith angle zero (the horizontal nodes do not depend on height).
- Status: new derivation (algebra). Checked numerically by `tests/test_routes.py` (the direct, factored and table routes agree to 1e-10 K on non-constant global and regional fields) and, on a day of HIRDLS geometry, by the milestone run in `docs/validation.md` (differences of about 1e-12 K).

## R6 The missing-data rule

A node has no value if it is off the grid or if any of its interpolation neighbours that carries non-zero weight is NaN. The sampled value is the sum of w T over nodes with a value divided by the sum of w over those nodes; if there is none the result is NaN. `on_grid_fraction` is the sum of w over nodes on the grid and `valid_weight_fraction` the sum over nodes with a value. A measurement whose centre pressure is outside the model's vertical range has no value whatever part of the blob is inside.

- Assumptions: nodes are never weighted down for being near a missing value, and no minimum `valid_weight_fraction` is imposed; the caller applies any threshold.
- Status: as MATLAB (`IncludeNaNs`, `sampling_core_v3.m` lines 735-738; centre rule lines 585-588), with the neighbour rule stated. Checked numerically against `scipy.interpolate.RegularGridInterpolator` in `tests/test_gridded.py::test_nan_cell_drops_the_nodes_that_use_it`, and between the three routes in `tests/test_weights.py`.

## R7 The per-column operator (levels that vary between columns)

Where the pressure of level k depends on the column c (hybrid levels, p[k, c] = a[k] + b[k] ps[c, t]; or a stored pressure variable), the field at (lon, lat, p) is defined as follows. Let b_c be the bilinear weights of the (up to four) columns of the horizontal stencil. In each column with b_c > 0, find the two levels k, k + 1 of that column whose pressures bracket p and interpolate T linearly in ln p between them,

    T_c(p) = (1 - w_c) T[k, c] + w_c T[k + 1, c],    w_c = ln(p / p[k, c]) / ln(p[k + 1, c] / p[k, c]),

then combine, T(lon, lat, p) = sum_c b_c T_c(p). The point has a value only if EVERY column with b_c > 0 supports p (p[0, c] <= p <= p[last, c]) and the values used (with non-zero weight) are finite; otherwise it has none, as a node with a missing neighbour (R6). A measurement has no value if its centre point has no vertical support (some weighted column does not contain the centre pressure), whatever part of the blob has. `on_grid_fraction` counts the nodes inside the horizontal grid and the field's nominal `pressure_range` (default: all), so the nodes the columns do not support show as `valid_weight_fraction` below `on_grid_fraction`.

- Assumptions: level pressures increase with level index in each column used (checked); T is linear in ln p between a column's levels; the horizontal interpolation of R6 is unchanged. The alternative order, interpolating horizontally on model levels first and then vertically in the interpolated column, is a different operator when the level pressures differ between the columns of a stencil; it is not used.
- Status: new derivation (a definition, chosen so that each column is interpolated where its own data are). Checked numerically by `tests/test_hybrid.py::test_point_operator_matches_the_closed_form_and_the_alternative_does_not` (T exactly linear in ln p with column-dependent intercept and slope, surface pressure alternating between 550 and 1050 hPa in neighbouring columns: the closed form sum_c b_c (alpha_c + beta_c ln p) is matched to 6e-14 K, and the alternative order differs from it by 0.057 to 0.471 K, median 0.273 K, over 40 random points) and `test_blob_value_matches_the_closed_form_in_every_route`. The choice itself is UNVERIFIED against any published convention.

## R8 The factored form on levels that vary between columns

Let the distinct columns that a blob touches be c, with horizontal weight H[c] = sum over horizontal nodes n and stencil entries with column c of w_n b_{n,c}, and let V[c, k] = sum over vertical nodes j of u_j l^c_{j,k}, where l^c_{j,k} are the vertical weights of node j in column c (R7). Then, summing the operator of R7 over all nodes,

    sum_{n, j} w_n u_j T(n, j) = sum_c H[c] sum_k V[c, k] T[k, c].

V depends on the column, so the sum is not the product of one horizontal and one vertical vector (R5); a weight-table row is the sparse vector H[c] V[c, k] over (level, column). The identity needs every column to support every vertical node with non-zero weight and no missing values under a weight: then it is the same discrete sum as the direct route, and the weights of the nodes with a value sum to (sum_n w_n)(sum_j u_j). Measurements for which some column does not support a node (near the surface or the model top), or with a NaN under a weight, are computed with the direct route (the node-level rule of R6 and R7).

- Assumptions: as R5, with the nominal `pressure_range` (default none) as the only vertical range condition outside the columns.
- Status: new derivation (algebra). Checked numerically by `tests/test_hybrid.py` (direct, factored and table-applied results agree to 2.3e-13 K on a fully supported case with noise, and to 2.8e-13 K on a case in which one measurement is partly below the lowest level of some columns; fractions to 6e-16).

## R9 Dependence of table rows on the surface pressure

On hybrid levels a weight-table row (R8) depends on the surface pressure through the level pressures, which fix the brackets and the vertical weights, and through which nodes the columns support. Let n_fixed be the number of leading levels (top first) with b = 0; there p[k, c] = a[k] in every column. A vertical node of pressure p has an outcome (value or none, and weights) independent of the surface pressure when p is above the first level (the node is outside every column) or between two of the n_fixed levels (every column brackets it by the same two levels, with the same weights); for any other p, the bracket reaches a level with b != 0 or lies below the lowest level, and the outcome depends on ps. A row is stored separably (R5) only if all its vertical nodes with weight are independent in this sense and the validity of its nodes is an outer product; any other supported row is stored as a sparse row over (level, column), and every row with a dependent node is flagged. A stored pressure variable has no leading levels: every row is flagged. For each model time step used by flagged rows the table stores the columns they use and a SHA-256 of the vertical description (the coefficients and the surface pressure or pressure at those columns); `apply_weights` recomputes it for the field it is given and refuses the whole application if it differs. Rows that are not flagged give the same result for any surface pressure.

- Assumptions: b == 0 levels are at the same pressure in every column and increase upward in pressure; a level pressure that is a constant a[k] is the same for every time step.
- Status: new derivation. Checked numerically by `tests/test_hybrid.py::test_rows_on_fixed_levels_are_reusable_and_the_others_refuse_a_new_ps` and `test_a_reused_row_on_another_time_step_with_different_surface_pressure` (a separable row applied to a field with another surface pressure equals the direct route to 1e-10 K; a flagged row differs by 1.05 K when the surface pressure changes, and is refused).

## R10 Linear interpolation in time

With model steps t_0 < t_1 < ... and an observation at t, t_i <= t <= t_{i+1}, each of the two steps is sampled completely (R5-R9, with that step's own vertical geometry and missing values) and the sampled values S_i and S_{i+1} are combined, S = (1 - f) S_i + f S_{i+1}, f = (t - t_i) / (t_{i+1} - t_i). S has no value if either step gives none, and no value is given for t outside [t_0, t_last]. This is the interpolation of the sampled value, not of the model field: for a field linear in time it is exact, and it equals the interpolation of the field only where the sampling operator is linear (it is, except for the node-dropping rule of R6).

- Assumptions: nothing about the model between steps; linear interpolation smears the phase fronts of waves that move by a fraction of a wavelength between steps (the reason "nearest" is the default).
- Status: new derivation (definition). Checked numerically by `tests/test_time_linear.py` (equal to the hand blend of two single-step samplings to 1e-12 relative in every route; exact at a step; outside the span no value; hybrid fields with different surface pressure at the two steps).
