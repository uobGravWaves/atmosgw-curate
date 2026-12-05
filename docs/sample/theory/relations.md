# Relations used by the code

Cited in code as `[S-R1]` etc. (the S- prefix keeps them apart from atmosgw-curate's `[C-R1]`, ...). "Derived here" means unpublished, and stays UNVERIFIED until a second person checks it. Results: `docs/validation.md`.

Conventions: km, rad/km, degrees (unless radians stated), hPa; US Standard Atmosphere altitude (`atmosgw.curate.atmosphere`); spherical Earth, radius 6371 km (`atmosgw.curate.geodesy`).

## S-R1 Gaussian response of a plane wave

A plane wave T' = a cos(k_x E + k_y N + m (z - z0) + phi) in local east (E), north (N) and altitude (z), weighted by a 3-D Gaussian centred at E = N = 0, z = z0, has the value

    a R cos(phi),    R = exp( -( (k_along s_along)^2 + (k_across s_across)^2 + (m s_vertical)^2 ) / 2 )

with k_along = k_x sin A + k_y cos A, k_across = -k_x cos A + k_y sin A, where A is the line-of-sight azimuth and s are the standard deviations (S-R3). A displaced blob sees phase phi + k . (E, N) of its centre.

- Assumptions: infinite Gaussian; local tangent plane (error of order k d L / R for centre offset d, node distance L).
- Source: derived here (Fourier transform of a Gaussian).
- Checked: `tests/sample/test_engine_analytic.py`.

## S-R2 Uniform-node alias bound and node-count rule

By Poisson summation, the weighted mean of exp(i k x) over n evenly spaced nodes (spacing h, Gaussian s) is the sum over integers q of the Gaussian response at k + 2 pi q / h; q = 0 is S-R1 and the nearest alias is about exp( -(s (2 pi / h - k))^2 / 2 ). Requiring it below eps gives

    h <= 2 pi / ( k + c / s ),    c = sqrt( 2 ln(1 / eps) ),

and n is the smallest odd number (at least 3) with h = 2 e s / (n - 1) not above this, for nodes spanning +/- e s (`blob.fine_grid_required`). Truncation at +/- e s changes the response by about the tail mass 2 Q(e): 6.3e-5 for e = 4, 3.8e-8 for e = 5.5, 2e-9 for e = 6.

- Assumptions: one axis at a time; no renormalisation in the alias count; one wave of wavenumber at most k.
- Source: derived here.
- Checked: `tests/sample/test_blob.py` (`test_nodes_required_follows_the_bound`, `test_discretised_response_is_close_to_gaussian_where_helper_says`).

## S-R3 FWHM to standard deviation

    sigma = FWHM / (2 sqrt(2 ln 2)) = FWHM / 2.35482...

- Assumptions: the stated instrument width is the FWHM of a Gaussian weighting function (`docs/characterisations.md`).
- Source: standard identity.
- Checked: `tests/sample/test_blob.py::test_fwhm_sigma_relation`.

## S-R4 Blob frame, rotation and great-circle placement

X is along the horizontal line of sight, Y across it (left of +X), z vertical; the azimuth A of +X is in degrees clockwise from north. An offset (X, Y) is

    east = X sin A - Y cos A,    north = X cos A + Y sin A

(for A = 0, +X is north and +Y is west), i.e. the matrix [cos(90-A) -sin(90-A); sin(90-A) cos(90-A)] applied to [X; Y]. A node lies at great-circle distance hypot(east, north) and bearing atan2(east, north) from the measurement. A node at vertical offset dz has the pressure of altitude z_c + dz, z_c being the altitude of the measurement pressure.

- Assumptions: spherical Earth; standard-atmosphere kilometres (as MATLAB's `p2h`); each loader's azimuth is the bearing of +X (UNVERIFIED per instrument: `docs/characterisations.md`).
- Source: rotation derived here; matrix form from MATLAB (`sampling_core_v3.m`).
- Checked: `tests/sample/test_blob.py` (`test_plus_x_is_at_bearing_a_and_plus_y_at_a_minus_90`, `test_zero_offset_is_the_centre_and_matlab_matrix`).

## S-R5 The factored identity

With the same pressure levels in every column, trilinear interpolation is a bilinear horizontal stencil b_c over four columns times a linear-in-log-pressure vertical stencil l_k over two levels, and being on the grid is a horizontal condition times a vertical one. A blob's horizontal nodes (n, weight w_n) are the same at every height and its vertical nodes (j, weight u_j) the same in every column, so

    sum_{n,j} w_n u_j sum_{c,k} b_{nc} l_{jk} T[k,c] = sum_{c,k} H[c] V[k] T[k,c],
    H[c] = sum_n w_n b_{nc},    V[k] = sum_j u_j l_{jk}

with sums over on-grid nodes. The valid weight is (sum of w_n over on-grid n)(sum of u_j over on-grid j). It is the direct method's sum, not an approximation.

- Assumptions: no missing values (else S-R6 node by node); fixed pressure levels (else S-R7, S-R8); view zenith angle zero.
- Source: derived here (algebra).
- Checked: `tests/sample/test_methods.py`; milestone run in `docs/validation.md`.

## S-R6 The missing-data rule

A node has no value if it is off the grid or any interpolation neighbour with non-zero weight is NaN. The sampled value is the sum of w T over nodes with a value divided by the sum of w over them; with none, NaN. `on_grid_fraction` is the sum of w over on-grid nodes; `valid_weight_fraction` the sum over nodes with a value. A measurement whose centre pressure is outside the model's vertical range has no value.

- Assumptions: no down-weighting near a missing value; no minimum `valid_weight_fraction` (the caller thresholds).
- Source: MATLAB (`IncludeNaNs`, `sampling_core_v3.m` lines 735-738; centre rule 585-588); neighbour rule stated here.
- Checked: `tests/sample/test_gridded.py::test_nan_cell_drops_the_nodes_that_use_it`; `tests/sample/test_weights.py`.

## S-R7 The per-column operator (levels that vary between columns)

Where the pressure of level k depends on column c (hybrid levels, p[k, c] = a[k] + b[k] ps[c, t]; or a stored pressure variable), take the bilinear weights b_c of the (up to four) stencil columns. In each column with b_c > 0, find the levels k, k + 1 bracketing p and interpolate linearly in ln p,

    T_c(p) = (1 - w_c) T[k, c] + w_c T[k + 1, c],    w_c = ln(p / p[k, c]) / ln(p[k + 1, c] / p[k, c]),

then T(lon, lat, p) = sum_c b_c T_c(p). A point has a value only if EVERY column with b_c > 0 supports p (p[0, c] <= p <= p[last, c]) and the values used are finite. A measurement whose centre point lacks vertical support has no value. Nodes outside the horizontal grid or the nominal `pressure_range` (default: all) are off the grid; unsupported nodes show as `valid_weight_fraction` below `on_grid_fraction`.

- Assumptions: level pressures increase with level index in each column (checked); T linear in ln p between levels. Horizontal-first interpolation on model levels is a different operator when level pressures differ within a stencil; not used.
- Source: derived here (a definition). The choice is UNVERIFIED against any published convention.
- Checked: `tests/sample/test_hybrid.py` (`test_point_operator_matches_the_closed_form_and_the_alternative_does_not`, `test_blob_value_matches_the_closed_form_in_every_route`).

## S-R8 The factored form on levels that vary between columns

For the columns c a blob touches, let H[c] = sum over horizontal nodes n and stencil entries in column c of w_n b_{n,c}, and V[c, k] = sum over vertical nodes j of u_j l^c_{j,k}, with l^c_{j,k} the vertical weights of node j in column c (S-R7). Then

    sum_{n, j} w_n u_j T(n, j) = sum_c H[c] sum_k V[c, k] T[k, c].

V depends on the column, so a weight-table row is the sparse vector H[c] V[c, k] over (level, column), not a product (S-R5). A row is valid when every column supports every vertical node with non-zero weight and nothing under a weight is missing; it then equals the direct method, and the weights of nodes with a value sum to (sum_n w_n)(sum_j u_j). Other measurements use the direct method (S-R6, S-R7).

- Assumptions: as S-R5, with the nominal `pressure_range` (default none) the only vertical range condition outside the columns.
- Source: derived here (algebra).
- Checked: `tests/sample/test_hybrid.py`.

## S-R9 Dependence of table rows on the surface pressure

A weight-table row (S-R8) depends on the surface pressure through the level pressures and through which nodes the columns support. Let n_fixed be the number of leading levels (top first) with b = 0, where p[k, c] = a[k] in every column. A vertical node is independent of ps when p is above the first level or between two of the n_fixed levels; otherwise it depends on ps. A row is stored separably (S-R5) only if all its weighted vertical nodes are independent and the validity of its nodes is an outer product; every row with a dependent node is flagged. A stored pressure variable has no leading levels: every row is flagged. For each model time step used by flagged rows the table stores their columns and a SHA-256 of the vertical description; `apply_weights` recomputes it for the field given and refuses the whole application if it differs. Unflagged rows give the same result for any surface pressure.

- Assumptions: b == 0 levels have the same pressure in every column and increase upward in pressure; a constant a[k] is the same for every time step.
- Source: derived here.
- Checked: `tests/sample/test_hybrid.py` (`test_rows_on_fixed_levels_are_reusable_and_the_others_refuse_a_new_ps`, `test_a_reused_row_on_another_time_step_with_different_surface_pressure`).

## S-R10 Linear interpolation in time

For model steps t_0 < t_1 < ... and an observation at t_i <= t <= t_{i+1}, each step is sampled completely (S-R5-R9) and the results combined, S = (1 - f) S_i + f S_{i+1}, f = (t - t_i) / (t_{i+1} - t_i). S has no value if either step gives none, or for t outside [t_0, t_last]. This interpolates the sampled value, not the field: exact for a field linear in time, equal to field interpolation wherever the sampling operator is linear (all but the node-dropping rule of S-R6).

- Assumptions: nothing about the model between steps; linear interpolation smears the phase fronts of waves moving a fraction of a wavelength between steps (why "nearest" is the default).
- Source: derived here (definition).
- Checked: `tests/sample/test_time_linear.py`.
