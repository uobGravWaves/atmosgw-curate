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

and n is the smallest odd number with h = 2 e s / (n - 1) not above this, for nodes spanning +/- e s (`quadrature.nodes_required`; at least 3). Truncating the nodes at +/- e s changes the response by up to about the Gaussian tail mass 2 Q(e): 6.3e-5 for e = 4, 3.8e-8 for e = 5.5, 2e-9 for e = 6 (the weights are renormalised over the nodes kept, so the effect is of that order, not exactly that).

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

- Assumptions: no missing values (otherwise R6 applies node by node); fixed pressure levels (no hybrid levels); view zenith angle zero (the horizontal nodes do not depend on height).
- Status: new derivation (algebra). Checked numerically by `tests/test_routes.py` (the direct, factored and table routes agree to 1e-10 K on non-constant global and regional fields) and, on a day of HIRDLS geometry, by the milestone run in `docs/validation.md` (differences of about 1e-12 K).

## R6 The missing-data rule

A node has no value if it is off the grid or if any of its interpolation neighbours that carries non-zero weight is NaN. The sampled value is the sum of w T over nodes with a value divided by the sum of w over those nodes; if there is none the result is NaN. `on_grid_fraction` is the sum of w over nodes on the grid and `valid_weight_fraction` the sum over nodes with a value. A measurement whose centre pressure is outside the model's vertical range has no value whatever part of the blob is inside.

- Assumptions: nodes are never weighted down for being near a missing value, and no minimum `valid_weight_fraction` is imposed; the caller applies any threshold.
- Status: as MATLAB (`IncludeNaNs`, `sampling_core_v3.m` lines 735-738; centre rule lines 585-588), with the neighbour rule stated. Checked numerically against `scipy.interpolate.RegularGridInterpolator` in `tests/test_gridded.py::test_nan_cell_drops_the_nodes_that_use_it`, and between the three routes in `tests/test_weights.py`.
