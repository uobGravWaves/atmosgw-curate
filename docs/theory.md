# Physical relations

Each relation is cited in the code by its ID: `[C-R1]`... (curate: loaders and analysis) and `[S-R1]`... (sampler). Checks: [`validation.md`](validation.md). "Derived here" means unpublished and UNVERIFIED until a second person has reviewed it. UNVERIFIED here and in the other documents says which kind of uncertainty applies where it is not obvious: a source not read, an implementation choice the sources do not state, an empirical assumption, or an unpublished derivation. Numerical tests show the code does what is written here; they do not verify the science. General background on gravity-wave theory (dispersion and polarisation relations, momentum flux): Fritts, D. C., and Alexander, M. J.: [Gravity wave dynamics and effects in the middle atmosphere](https://doi.org/10.1029/2001RG000106), Rev. Geophys., 2003.

Conventions: km, km^-1 (1/wavelength), degrees unless radians are stated, hPa; frequencies are 1/period (s^-1) except the intrinsic, Coriolis and buoyancy frequencies, which are angular (rad s^-1). Heights are U.S. Standard Atmosphere altitude where converted from pressure (`atmosgw.curate.atmosphere`, [C-R1]). Great-circle geometry on a sphere of radius 6371 km (`atmosgw.curate.geodesy`). Wavenumbers in the analysis are 1/wavelength in km^-1 (no 2 pi); only their ratios enter the flux.

## Curate relations

### C-R1 U.S. Standard Atmosphere 1976

Up to 149 km: geopotential altitude (eqs 18, 19); seven layers of molecular-scale temperature linear in geopotential height (eq 23, Table 4); hydrostatic pressure equations (33a, 33b) up to 86 km; tabulated pressures (Table I) from 86 to 149 km, interpolated in log(pressure) (the group's choice; the standard's pressure there comes from a diffusion model, eq 33c). The equations reproduce Table I between -5 and 86 km to its 5 digits.

- Source: U.S. Standard Atmosphere, 1976, NOAA-S/T 76-1562 / NASA-TM-X-74335, U.S. Government Printing Office, Washington, D.C., 1976 ([NASA Technical Reports Server 19770009539](https://ntrs.nasa.gov/citations/19770009539)): constants Table 2 (p. 2) and M0 (p. 9); layers Table 4 (p. 3); eqs (18), (19) p. 8, (23) p. 10, (33a), (33b) p. 12; Table I p. 68.
- Used in: `atmosphere.py`; MATLAB `h2p.m`, `p2h.m`.

### C-R2 HIRDLS geolocation

Profile positions are given at 30 km; the measurement point moves about 0.6 km along track per 1 km of vertical scan, so each point is moved by 0.6 (z - 30 km) along track. The opposite sign for upward and downward scans is C. Wright's geometry (from the MATLAB loader), not the paper's. The retrieval's vertical regridding does not already move the positions.

- Source: Wright, C. J., Osprey, S. M., and Gille, J. C.: [Global distributions of overlapping gravity waves in HIRDLS data](https://doi.org/10.5194/acp-15-8459-2015), Atmos. Chem. Phys., 15, 8459-8477, 2015, Sect. 4.3.
- Used in: `obs/_limb_hirdls.py`.

### C-R3 Log-pressure interpolation

In a hydrostatic layer of constant molecular-scale temperature, pressure falls exponentially with geopotential altitude H:

    P = P_b exp[ -g0' M0 (H - H_b) / (R* T_M,b) ]

so log(pressure) is linear in H, and linear interpolation of log(pressure) between levels is exact within such a layer.

- Source: U.S. Standard Atmosphere 1976 (as C-R1), eq (33b), p. 12 (layers with zero gradient L_M,b; from eq (5) with g dZ = g0' dH and M/T = M0/T_M).
- Used in: the gridders (`grid/`, pressure on the height grid), `data/convert.py`.
- Approximations (derived here): the code interpolates in geometric height z, where g decreases with height; the largest relative pressure error between levels h apart is about h^2 / (4 H_s (r0 + z)), H_s = R* T / (g0' M0), r0 = 6356.766 km: up to 6.6e-6 for h = 1 km, 6.0e-5 for h = 3 km (30-80 km). Where temperature varies between levels the result is approximate, but much closer than interpolation linear in height.

### C-R4 Geometric height from geopotential height (Mahoney)

Geometric height z above the geoid from geopotential height H (scaled by g0 = 9.80665 m s^-2). Gravity at the geoid (WGS84 ellipsoidal gravity):

    g(phi) = ge (1 + g1 sin^2 phi) / (1 - g2 sin^2 phi)^(1/2)

decreasing with height as g(phi) r^2 / (r + z)^2, where r(phi) = 2 / (k1 - k2 sin^2 phi) matches the first-order decrease of the WGS84 formula's altitude term (-ge F alpha, F the first factor, alpha = k1 - k2 sin^2 phi). Then

    H = (g(phi) / g0) r z / (r + z),    inverted as    z = r h / (r - h),  h = H g0 / g(phi)

Constants: ge = 9.780327 m s^-2, g1 = 0.001931851, g2 = 0.006694380, k1 = 3.1570428706e-07 m^-1, k2 = 2.1026896504e-09 m^-1. The inversion is algebra done here.

- Source: A. Cooper, [Recommendation re a geopotential-height variable](https://ncar.github.io/aircraft_ProcessingAlgorithms/www/RecommendationReGEOPHT.pdf), NCAR/EOL Research Aviation Facility Algorithm Memorandum, 7 December 2017: eq. (2) (WGS84 normal gravity with a second-order height series, g(h) = g(phi) (1 - (k1 - k2 sin^2 phi) h + k3 h^2), k3 = 7.3745167729e-14 m^-2) and its constants (p. 2), eq. (5) and the section "Alternate approach - MJ Mahoney" (p. 4), which defines r from the first-order term and notes that the method ignores k3. The method is M. J. Mahoney's, "A Discussion of Various Measures of Altitude" (JPL Microwave Temperature Profiler notes, 2001, revised 2008; archived copy https://corpora.tika.apache.org/base/docs/govdocs1/299/299898.html, equations not rendered there): Somigliana/WGS84 gravity and a fictitious radius; his own series inversion is stated for 0-25 km (20 cm accuracy). The constants used here are Cooper's, checked against his eq. (2).
- Used in: `obs/_limb_mls_height.py` (`geopotential_to_geometric`); MATLAB `module_load_MLS.m`.
- Used here up to 100 km, beyond what either source covers (checked: [validation](validation.md), MLS heights); r is 6335 km at the equator to 6377 km at the poles (a parameter, not the Earth's radius).
- MLS geopotential height is above the EGM96 geoid (MLS v6 data quality document, section 3.9.2, p. 73), so no geoid undulation is applied. The MLS documents give no conversion; the latitude-dependent form is chosen over USSA's z = r0 H / (r0 - H) (C-R1, eq. 19).

### C-R5 Hypsometric relation

Geopotential-height difference between two pressure levels; no local gravity is needed:

    dH = -(R / g0) T d ln p

with R / g0 = R* / (M0 g0) = 29.2713 m K^-1 (constants of C-R1: R* = 8.31432e3, M0 = 28.9644, g0 = 9.80665). Dry air, T the retrieved temperature (no humidity correction: negligible above 100 hPa); trapezoid rule in ln p between MLS levels, integrated from 100 hPa.

- Source: footnote on p. 3 of the memorandum of C-R4 (radiosonde sounding, virtual temperature); MLS v6 data quality document, section 3.9 (the GPH product is the hydrostatic integral of temperature from 100 hPa).
- Used in: `obs/_limb_mls_height.py` (`hydrostatic_thickness`); MATLAB `module_load_MLS.m`.

### C-R6 Momentum flux, mid-frequency approximation

For N >> omega >> f:

    F_ph = 1/2 rho (k_h / m) (g / N)^2 (T^ / T)^2 = (k_h / m) E_pot,    E_pot = 1/2 rho (g / N)^2 (T^ / T)^2

with T^ the temperature amplitude, T the background temperature, rho the background density, k_h and m the horizontal and vertical wavenumbers, E_pot the potential energy per unit volume. With k_h the wavenumber projected on the line joining two profiles (k_H = dphi / (2 pi dr), in cycles per km) the absolute value underestimates the true flux. The code's Ep = E_pot / rho (per unit mass). Fluxes are in mPa.

- Source: Ern, M., Preusse, P., Alexander, M. J., and Warner, C. D.: [Absolute values of gravity wave momentum flux derived from satellite data](https://doi.org/10.1029/2004JD004752), J. Geophys. Res., 109, D20103, 2004, eq. (7), p. 7 (mid-frequency form of eq. (6), p. 4; typically within 10 % for CRISTA). Alexander, M. J., et al.: [Global estimates of gravity wave momentum flux from High Resolution Dynamics Limb Sounder observations](https://doi.org/10.1029/2007JD008807), J. Geophys. Res., 113, D15S18, 2008, eqs. (5), (6), p. 4 (T there includes zonal wavenumbers 0-3).
- Used in: `parameters/engine.py`; MATLAB `gwanalyse_limb.m`, `wave_properties.m`.

### C-R7 Signed flux components

    [M_z, M_m] = rho/2 ((k, l) / |m|) (g / N_B)^2 (T' / T)^2

with (k, l) the zonal and meridional wavenumbers. The 180-degree ambiguity of a measured wavevector is broken by assuming upward propagation (m negative), which fixes the signs of k and l. k and l come from the geographic azimuths of the along- and cross-track directions at each location; taking each grid direction from the neighbouring points (centred, step-weighted) is the code's implementation of "at each location".

- Source: [Ern et al. (2004)](https://doi.org/10.1029/2004JD004752) (full reference under C-R6): the flux derivation, of which this is the mid-frequency form with the horizontal wavevector split into (k, l). [Wright et al. (2017)](https://doi.org/10.5194/acp-17-8553-2017) state it as their eq. (7) and attribute it to [Ern et al. (2004)](https://doi.org/10.1029/2004JD004752) (Sect. 4.6); [Chen et al. (2022, AMT 15, 7071, Sect. 4.1, eq. 10)](https://doi.org/10.5194/amt-15-7071-2022) give the same form, attributed to [Ern et al. (2004)](https://doi.org/10.1029/2004JD004752), with the factor (1 - f^2 / omega^2)^-1 that the mid-frequency approximation drops. The per-location direction and the upward-propagation sign rule are from Wright, C. J., Hindley, N. P., Hoffmann, L., Alexander, M. J., and Mitchell, N. J.: [Exploring gravity wave characteristics in 3-D using a novel S-transform technique: AIRS/Aqua measurements over the Southern Andes and Drake Passage](https://doi.org/10.5194/acp-17-8553-2017), Atmos. Chem. Phys., 17, 8553-8575, 2017, Sects. 4.3, 4.6, 4.7.1, pp. 8558-8559.
- Neglected terms: Ern, M., Hoffmann, L., and Preusse, P.: [Directional gravity wave momentum fluxes in the stratosphere derived from high-resolution AIRS temperature data](https://doi.org/10.1002/2016GL072007), Geophys. Res. Lett., 44, 475-485, 2017, discuss two correction terms (supporting material) and find errors typically below 30 % where m/k > 1.5 (as quoted by [Wright et al. 2017](https://doi.org/10.5194/acp-17-8553-2017)).
- Used in: `parameters/engine.py`; MATLAB `wave_properties.m`.

### C-R8 Dry-air density

    rho = p / (R_d T),    R_d = R* / M0 = 8314.32 / 28.9644 = 287.05 J kg^-1 K^-1

(constants of C-R1; dry air well mixed below about 86 km). `matlab_compat=True` uses MATLAB's 286.9 (`cjw_airdensity.m`, origin unknown; densities 0.05 % larger). A placeholder until density is supplied from elsewhere.

- Source: ideal-gas law.
- Used in: `parameters/background.py`.

### C-R9 Background in fixed height bands

In each band, u, v and T are fitted with a second-order polynomial in height; the perturbation is the profile minus the fit. Bands: 2-8.9 and 18-24.9 km (`"wang05"`; 2-7.4 km for Alaskan stations in the paper), or 2-9 and 17-24 km (`"allen95"`). [Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1) found linear to fourth-order fits and a low-pass filter gave almost the same wave parameters.

- Source: Wang, L., Geller, M. A., and Alexander, M. J.: [Spatial and temporal variations of gravity wave parameters. Part I](https://doi.org/10.1175/JAS-3364.1), J. Atmos. Sci., 62, 125-142, 2005, Sect. 2b, pp. 127-128. Allen, S. J., and Vincent, R. A.: [Gravity wave activity in the lower atmosphere: seasonal and latitudinal variations](https://doi.org/10.1029/94JD02688), J. Geophys. Res., 100, 1327-1350, 1995, Sect. 3, p. 1331.
- Used in: `analysis/detrend.py` (band windows).

### C-R10 Hodograph quantities from Stokes parameters

With U, V the one-sided height spectra of u', v' (wavenumber 0 excluded):

    I = sum(|U|^2 + |V|^2),  D = sum(|U|^2 - |V|^2),  P = 2 sum Re(U V*),  Q = 2 sum Im(U V*)
    d = sqrt(D^2 + P^2 + Q^2) / I,   theta = 1/2 atan2(P, D),   xi = 1/2 asin(Q / (d I)),   axial ratio = 1 / |tan xi|

theta is the major-axis direction (anticlockwise from east; the propagation direction is theta or theta + 180 degrees). Q > 0: the wind turns anticlockwise with height. The rotary variances split the spectrum of u' + i v' into positive (anticlockwise with height) and negative (clockwise) wavenumbers. The dominant vertical wavenumber is the energy-weighted mean wavenumber of the T'/T spectrum. For a monochromatic wave the axial ratio is |omega/f - (1/N) dV_T/dz| ([Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1) eq. 3, V_T the background wind across the propagation direction); upward energy is clockwise with height in the north (anticlockwise in the south), so the upward fraction is CW / (CW + AW) in the north.

- Source: [Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1) (under C-R9), Sect. 2b, eqs. (1)-(4), pp. 128-129, citing Eckermann, S. D., and Vincent, R. A.: [Falling sphere observations of anisotropic gravity wave motions in the upper stratosphere over Australia](https://doi.org/10.1007/BF00874472), Pure Appl. Geophys., 130, 509-532, 1989 (Stokes parameters) and Vincent, R. A.: [Gravity-wave motions in the mesosphere](https://doi.org/10.1016/0021-9169(84)90137-5), J. Atmos. Terr. Phys., 46, 119-128, 1984 (rotary spectra); references as listed by Wang et al., the papers themselves not read. Normalisation and signs here are the code's, checked with synthetic hodographs (`tests/test_sonde_bands.py`).
- Used in: `analysis/sonde_bands.py` (`analyse_waves(..., "sonde_bands")`).

### C-R11 Wave parameters from hodograph records

    Ep = g^2 / (2 N^2) mean((T'/T)^2),   Ek = 1/2 mean(u'^2 + v'^2)
    omega/|f| = axial ratio;  with shear_correction  omega/|f| = sign(f) / (r - s),   s = (1/N) dV_T/dz

r is the signed minor/major ratio, positive when the wind turns clockwise with height (rotary CW variance > ACW); a negative result has no upward solution and is NaN.
    K^2 = (m^2 + alpha^2)(omega^2 - f^2) / (N^2 - omega^2),   alpha = 1 / (2 H_rho),   H_rho = R T / g

m, K angular. Direction: the major axis, plus 180 degrees where mean(u_par H[T'/T]) < 0 (H the Hilbert transform in height, cos -> sin). From the linear polarisation relations (b = i N^2 k u / (m omega), T'/T ~ b/g), T'/T leads u_par by 90 degrees in height for both signs of m, so the rule holds for upward and downward energy; checked on synthetic waves (`tests/test_sonde_parameters.py`). V_T is the background wind 90 degrees anticlockwise of the direction, its slope the least-squares slope of the band's background fit. Upward fraction: CW / (CW + AW) north, AW / (CW + AW) south; it underestimates the upward share when omega >> f ([Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1): one upward wave splits (1 + f/omega)/2 up; for an elliptical hodograph with r = minor/major this rotary split is (1 + r)^2 / (2 (1 + r^2))). omega/f above 10 is flagged, not removed ([Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1) drop it from means of omega and lambda_h). Ep here is the variance form: for one sinusoid of amplitude A it is half the amplitude form 1/2 (g/N)^2 (A/T)^2 of C-R6.

- Source: [Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1) (under C-R9), Sect. 2b, eqs. (1)-(4) and the 10f exclusion (citing [Vincent and Alexander 2000](https://doi.org/10.1029/2000JD900196)), pp. 128-129. Direction: [Vincent, R. A., and Alexander, M. J.](https://doi.org/10.1029/2000JD900196), J. Geophys. Res., 105(D14), 17971-17982, 2000, Sect. 3.2: major axis with a 180 degree ambiguity, removed by the phase between the wind along the direction and T' (+90 degrees without strong shear or dissipation), from the quadrature spectrum or a Hilbert transform. Which variable leads in height is derived here from the polarisation relations (above). Shear: [Hines, C. O.](https://doi.org/10.1175/1520-0469(1989)046%3C0476:TMWOAA%3E2.0.CO;2), J. Atmos. Sci., 46, 476-488, 1989, eqs. (4)-(9): v = -zeta (dV/dz + f N / omega), zeta the vertical displacement, |zeta| = |u/N|, v the axis 90 degrees anticlockwise of k (his Fig. 2), so minor/major = |f/omega + (1/N) dV_T/dz| with f signed. This confirms the V_T convention used here; shear_correction uses this form. Wang et al. eq. (3), |omega/f - s|, differs from it and agrees only when s x axial ratio is small. shear_correction is off by default; Vincent and Alexander found the correction minor. Checked on synthetic waves distorted as eq. (9), both hemispheres (`tests/test_sonde_parameters.py`). H_rho = R T / g is an isothermal approximation (alpha^2 / m^2 ~ 0.05 % at lambda_z = 2 km).
- Used in: `parameters/hodograph.py` (`wave_parameters` on records with `axial_ratio`).

### C-R12 Wavelet packets in radiosonde profiles

u', v', T'/T: Butterworth band-pass (order 5, cut-offs 0.45 and 11 km, or the data extent if less; run forwards and backwards) from 12 km up. Analytic Morlet transform (ZV eqs. 8-9, omega0 = 5.4) at wavelengths 0.45 x 2^(i/8) km, i = 0-39, by ndst at c = 5.4 / (2 pi), normalised so a sinusoid of amplitude A gives |W| = A (ZV's eq. 2 gives sqrt(2 pi)/2 A, so power in ZV units is pi/2 |W|^2). Packets: local maxima of S = |W_u|^2 + |W_v|^2 above 0.01 m^2 s^-2 (ZV units); edges where S falls to 1/4 of the maximum or rises again; u, v, T reconstructed over that box (ZV eq. 5), W summed in ln(wavelength) / c_delta, c_delta = integral of exp(-(x - 5.4)^2/2) / x dx = 0.4821; coefficients shared by k packets weighted 1/sqrt(k), splitting their variance equally. Stokes, rotary and ambiguity quantities as C-R10, C-R11 but from the analytic reconstructions U, V over the box: I = mean(|U|^2 + |V|^2)/2, D likewise, P = mean Re(U V*), Q = mean Im(U V*), covariance mean(Re(U_par) Im(T)). Upward energy: Q < 0 north, Q > 0 south (ZV: all of a packet's variance counts one way; here upward_fraction > 0.5 is the same test). Vertical wavenumber: the voice at the maximum. Extent: FWHM of |U|^2 + |V|^2. lambda_h from C-R11 (non-Boussinesq; ZV use Boussinesq, ~0.05 % apart).

- Source: Zink, F., and Vincent, R. A.: [Wavelet analysis of stratospheric gravity wave packets over Macquarie Island 1. Wave parameters](https://doi.org/10.1029/2000JD900847), J. Geophys. Res., 106(D10), 10275-10288, 2001, Sects. 2.1-2.3, 3.2, eqs. (2), (5)-(9), Appendix A (A10, A12). ZV give the 0.01 threshold as "0.1 m s-1"; by their eq. 2 it is 0.08 m s^-1 for one sinusoid.
- Also stated: rectangular boxes ("the boxes used to reconstruct the wave packets") and Stokes parameters as spatial averages of the profiles reconstructed over z1 to z2, the FWHM being only the extent (Zink, F.: Gravity waves and turbulence in the lower atmosphere, PhD thesis, University of Adelaide, 2000, [hdl:2440/19619](https://hdl.handle.net/2440/19619), Sect. 3.5); shared variance split equally (ZV Sect. 2.3, thesis Sect. 3.5), hence 1/sqrt(k); flat padding (drawn in thesis Fig. 3.8a); vertical wavelength at the local maximum ([Moffat-Griffin and Colwell](https://doi.org/10.1002/2017JD027079), J. Geophys. Res. Atmos., 122, 2017, Sect. 3.2; [Murphy et al.](https://doi.org/10.1002/2014JD022448), J. Geophys. Res. Atmos., 119, 2014, Table 1, instead average it around the peak, and do not state any of the choices below).
- UNVERIFIED (implementation choices not stated in these sources): a maximum inside a stronger packet's box is dropped; box edges found along the two axes through the maximum; no cone-of-influence rejection; zero phase by filtering forwards and backwards (so 0.45 and 11 km are quarter-power points); linear fit removed first; filtering from 12 km only. Sensitivities: [validation](validation.md). ZV's lambda = 1.14 a ([Meyers et al. 1993](https://doi.org/10.1175/1520-0493(1993)121%3C2858:AITWAI%3E2.0.CO;2)) differs from the Fourier wavelength of their eq. 9 voice (1.164 a) by 2 %; wavelengths here are Fourier wavelengths.
- Used in: `analysis/sonde_packets.py`, `analysis/detrend.py` ("zink01").

### C-R13 Frequency from adjacent time steps (grid_3dp1)

    V_s(t) = 3-D S-transform voice of scale s at step t, phase 2 pi (k x + l y + m z - f t)
    C_s(t) = sum_j w_tj V_s(j) conj(V_s(j+1)),   w_tj ~ exp(-((j + 1/2 - t) / (sqrt(2) sigma))^2),   sigma = 1 / (2.355 c_t) steps
    f = -arg(conj(C_s*(t))) / (2 pi dt),   s* = argmax_s |C_s(t)|
    f_hat = f - (k u + l v) / 1000,   omega_hat = 2 pi f_hat,   c = 1000 f / |k_h|,   c_hat = 1000 f_hat / |k_h|   (k, l in km^-1; u, v, c in m s^-1)

f is 1/period (ground-based), unambiguous for |f| < 1/(2 dt); k, l, m are 1/wavelength with m > 0 (the half-spectrum ndst keeps), so (k, l, m, f) is one plane wave. Weights at or below link_weight_min are dropped and the rest normalised. wave_parameters flips (k, l, m, f) together where m > 0 (upward energy assumed, as C-R7); omega_hat < 0 (wave_flag 2048) then marks points where that assumption fails, or where f is aliased or the background winds are wrong. The flux, k_h/|m| after the flip, equals -k_h/m before it, so its sign does not depend on the assumption. Option link = "level", "x" or "y" links that dimension instead (its component dphi / (2 pi step), unambiguous below 1/(2 step)) and transforms the other three (f = minus the time-axis Fourier frequency; zero f allowed, k = l = 0 not), the whole wave's sign then set so that m >= 0.

- Source: new (Corwin, 2026-12-09: adjacent steps rather than swath_2dp1's levels i - 1, i + 1); the S-transform voices and the Gaussian averaging follow swath_2dp1 (`nph_2dst_plus1.m`) with time for height. Doppler shift: the standard dispersion-free relation omega_hat = omega - k . U.
- Used in: `analysis/_grid_3dp1.py`, `parameters/engine.py` (`_add_frequency`).
- Also swath_2dp1 with `link="along_track"` or `"cross_track"`: the same adjacent-step cospectra along that dimension, with 2-D transforms over the other two, give its wavenumber (unambiguous below 1/(2 step)).

### C-R14 Buoyancy frequency from the background temperature

    N^2 = (g / T) (dT/dz + g / c_p)                         (height form)
    N^2 = g^2 / (R_d T) (kappa - d ln T / d ln p)           (pressure form)

kappa = R_d / c_p = 2/7, R_d 287.05 J kg^-1 K^-1, g 9.81 m s^-2. The pressure form is the height form with the hydrostatic dz = -R_d T / (g p) dp, so it needs no geometric height: used where pressure is measured or retrieved, or the heights are pressure altitudes (grid_4d); the height form where pressure was estimated from height or is absent. T is the detrender's background (the same T as in Ep). Centred differences, one-sided at ends and gaps. N^2 (not N, since Ep goes as 1/N^2) is averaged over 5 km (point records; UNVERIFIED choice: cuts the N ripple from a 10 km wave left in the background to about 0.6 of its size), or over the band ([Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1): N "calculated directly from the data", band-averaged) or packet; N < 0.005 rad s^-1 (N^2 <= 0 or near-neutral, where Ep ~ 1/N^2 has no bound; the floor of the unit check) gives NaN and wave_flag 4096. Given N is used as given.

- Source: practice in [Wang et al. (2005)](https://doi.org/10.1175/JAS-3364.1), Sect. 2b (from the data, band-averaged); [Tsuda et al. (2000)](https://doi.org/10.1029/1999jd901005) (each GPS/MET profile, three-point differences); [Wright et al. (2016)](https://doi.org/10.5194/amt-9-877-2016), Sect. 4 (instrument temperature and pressure, ECMWF in gaps). Formula: standard dry-air static stability (e.g. [Fritts and Alexander, 2003](https://doi.org/10.1029/2001RG000106)).
- Used in: `parameters/background.py` (`buoyancy_frequency`), `parameters/engine.py` (`_background_n`).

### C-R15 Lapse-rate tropopause

The lowest height (searched 5-20 km) at which -dT/dz falls to 2 K/km and the mean lapse rate from there to every level within 2 km above stays at or below 2 K/km (the WMO 1957 definition). The crossing is interpolated linearly between half levels; the 2-km test uses the levels present. UNVERIFIED implementation (ours; [Reichler et al. (2003)](https://doi.org/10.1029/2003GL018240) give a gridded-data version in pressure).

- Used in: `parameters/background.py` (`find_tropopause`); `wave_parameters` adds `tropopause_altitude` and wave_flag 8192 to sonde band records.

### C-R16 Horizontal wavevector from groups of profiles (limb_triplets)

Each member i of a group, at local east/north position (x_i, y_i) (km, from the members' centroid at that level), has the phase phi_i of the voice chosen for the group. For one plane wave

    phi_j - phi_i = 2 pi (k (x_j - x_i) + l (y_j - y_i))   (mod 2 pi)

Three members fix (k, l) up to whole cycles on each baseline; the code takes the smallest |k| of those solutions, so in a triplet no member is a preferred reference (Faber et al. instead solve from each member in turn and discard inconsistent results, which arise for obtuse triangles). Four or more: of the subsets' solutions whose rms phase misfit over all pairs is at most 72 deg (three phase errors, a judgement; all solutions if none is), the one with the fewest pairs wrapped past pi, then the smallest misfit, refined by least squares on the phase differences to the first member, so (k, l) depend slightly on which member is listed first (synthetic groups of 4: median change about 0.2 of the reported 1-sigma; 95th percentile 0.5-1.1, depending on the geometries); `fit_residual` is the rms misfit over all pairs. With one shared voice the three differences of a triplet close exactly, so a triplet has no internal consistency check; groups of 4+ do (one degree of freedom for 4). Uncertainty: an independent phase error sigma_p = phase_error_deg / sqrt(2) per member (in radians in the covariance) (phase_error_deg 24 by default: Schmidt et al. 2016 give 17 for RO, but the 3-member subsets of real groups of 4 scatter about 1.2 times more than 17 plus the mixed term predicts; validation.md), cov = sigma_p^2 (A^T A)^-1 with rows of A [1, 2 pi x_i, 2 pi y_i]. For groups of 4+ this is the covariance of a fit with a free phase offset, not of the fit to differences used (synthetic scatter 1.03 times the reported sigma). A group of more than one instrument uses sqrt(phase_error_deg^2 + mixed_phase_error_deg^2) instead: the instruments' heights disagree by a fraction of a vertical wavelength (validation.md: HIRDLS about +170 m and SABER about +250 m against GNSS at 20-35 km in 2007, MLS +50 to +200 m), which enters each cross-instrument phase difference as 2 pi dz / lambda_z. The offset is systematic, not random, so this is an allowance, not a correction; the heights themselves are not changed. As for pairs, a wavelength shorter than twice a baseline aliases. (k, l) are relative to a positive vertical wavenumber; `wave_parameters` applies C-R7.

- Source: [Faber, A., Llamedo, P., Schmidt, T., de la Torre, A., and Wickert, J.: On the determination of gravity wave momentum flux from GPS radio occultation data](https://doi.org/10.5194/amt-6-3169-2013), Atmos. Meas. Tech., 6, 3169-3180, 2013, Sects. 2-3, eq. 4; [Schmidt, T., Alexander, P., and de la Torre, A.: Stratospheric gravity wave momentum flux from radio occultations](https://doi.org/10.1002/2015JD024135), J. Geophys. Res., 121, 4443-4467, 2016, Sects. 2-4, eqs. 4, 9-10 (limits 250 km, 15 min; minimum spacing; 17 deg phase budget); [Alexander, M. J.: Global and seasonal variations in three-dimensional gravity wave momentum flux from satellite limb-sounding temperatures](https://doi.org/10.1002/2015GL065234), Geophys. Res. Lett., 42, 6860-6867, 2015, Sect. 2.3 (one RO and two adjacent HIRDLS profiles; 300 km, 20 min). The smallest-|k| rule, the group-of-4+ fit and the uncertainty are derived here (UNVERIFIED).
- Used in: `analysis/_groups.py`.

### C-R17 Momentum flux from wavelet cospectra along a trajectory (trajectory_wavelet)

    <u'w'>_+ = sum_j max(Re(W_u,j W_w,j*), 0) dln / (2 K2),   <u'w'>_- likewise with min
    K2 = integral of exp(-(x - omega0)^2) / x dx,   omega0 = 4,   dln = ln(2) / 8
    flux_east = rho <u'w'>_+,   flux_west = rho <u'w'>_-   (v for north, south)

W are analytic Morlet coefficients (ndst at c = omega0 / (2 pi), normalised so a sinusoid of amplitude A has |W| = A at its voice); for u = A cos, w = B cos(+phi) the sum gives A B cos(phi) / 2 (tests, within 5 %). Balloons: scales from 10 min to min(1 day, 2 pi / |f|), per sample; w is the isopycnal velocity times C-R18's factor; rho is the segment mean of p / (R_d T) (C-R8). Positive coefficients are eastward (northward) flux, negative westward (southward), assuming upward propagation. Sub-bands: equal steps in ln(period) between the sample's limits ([Green et al. (2024)](https://doi.org/10.1029/2023JD039927) Sect. 6). Aircraft: wavelengths 5-200 km along straight and level legs, measured w, no factor, cone of influence 0.93 wavelengths from leg ends set to NaN.

- Source: [Green, B., Sheshadri, A., Alexander, M. J., Bramberger, M., and Lott, F.: Gravity wave momentum fluxes estimated from Project Loon balloon data](https://doi.org/10.1029/2023JD039927), J. Geophys. Res. Atmos., 129, e2023JD039927, 2024, Sect. 2 (read in the revised manuscript on the author's site; Morlet omega0 = 4, periods, positive/negative split, 3x noise screen, 2-minute cubic regrid, 2 h edges, segment-mean density); sign split first in [Corcos et al. (2021)](https://doi.org/10.1029/2021JD035165), Sect. 5.3; weighted scale sum as [Torrence and Compo (1998)](https://doi.org/10.1175/1520-0477(1998)079<0061:APGTWA>2.0.CO;2), eq. 24. K2 for this normalisation is derived here (checked by the tests). Segment rules (manoeuvres, 1000 m in 4 h jump rule, 20 % missing, PCHIP, detrending of u, v, altitude) as their notebooks (Google Drive folder in their Open Research section); their 78 hand cuts and u, v noise screen not repeated; they normalise by an empirical per-segment C_delta instead of K2, which raises their fluxes by 12-15 % where part of a segment's variance lies outside the scales transformed (validation.md). UNVERIFIED: the aircraft leg and band choices (`analysis/trajectory_wavelet.py`).
- Used in: `analysis/trajectory_wavelet.py`, `parameters/trajectory.py`.

### C-R18 Balloon vertical motion to isentrope displacement

    F = zeta_theta / zeta_rho = (g / R_d + dT/dz) / (g / c_p + dT/dz)

An adiabatic displacement zeta_theta of isentropes changes density by rho' = zeta_theta rho N^2 / g; a superpressure balloon follows isopycnals, displaced by zeta_rho = -rho' / (d rho / dz) with (1/rho) d rho / dz = -(g / (R_d T) + (dT/dz) / T) (hydrostatic ideal gas). Hence F above; for an isothermal layer F = c_p / R_d = 3.5. The balloon's w (from linearly detrended GPS altitude) is multiplied by the segment mean of F. dT/dz from nearby profiles (`colocated_profiles`, e.g. GNSS RO within 1 day, 2.5 degrees latitude and 60 degrees longitude, as [Green et al. (2024)](https://doi.org/10.1029/2023JD039927) with COSMIC).

- Source: Green et al. (2024, above), Sect. 2 ("typically 3-4"); their notebook calculate_segment_fluxes uses Z_EDS = (g/c_p + dT/dz) / (g/R + dT/dz) = 1/F, citing [Vincent and Alexander (2020)](https://doi.org/10.1029/2020JD032779) eq. 7 (not read). The derivation here is ours and agrees.
- Used in: `parameters/trajectory.py`.

## Sampler relations

### S-R1 Gaussian response of a plane wave

A plane wave T' = a cos(k_x E + k_y N + m (z - z0) + phi) in local east (E), north (N) and altitude (z), weighted by a 3-D Gaussian centred at E = N = 0, z = z0, has the value

    a R cos(phi),    R = exp( -( (k_along s_along)^2 + (k_across s_across)^2 + (m s_vertical)^2 ) / 2 )

with k_along = k_x sin A + k_y cos A, k_across = -k_x cos A + k_y sin A, A the line-of-sight azimuth and s the standard deviations (S-R3). A displaced blob sees phase phi + k . (E, N) of its centre.

- Assumptions: infinite Gaussian; local tangent plane (error of order k d L / R for centre offset d, node distance L).
- Source: derived here (Fourier transform of a Gaussian).

### S-R2 Uniform-node alias bound and node-count rule

By Poisson summation, the weighted mean of exp(i k x) over n evenly spaced nodes (spacing h, Gaussian s) is the sum over integers q of the Gaussian response at k + 2 pi q / h; q = 0 is S-R1 and the nearest alias is about exp( -(s (2 pi / h - k))^2 / 2 ). Requiring it below eps gives

    h <= 2 pi / ( k + c / s ),    c = sqrt( 2 ln(1 / eps) )

and n is the smallest odd number (at least 3) with h = 2 e s / (n - 1) not above this, for nodes spanning +/- e s (`blob.fine_grid_required`). Truncation at +/- e s changes the response by about the tail mass 2 Q(e): 6.3e-5 for e = 4, 3.8e-8 for e = 5.5, 2e-9 for e = 6.

- Assumptions: one axis at a time; no renormalisation in the alias count; one wave of wavenumber at most k.
- Source: derived here.

### S-R3 FWHM to standard deviation

    sigma = FWHM / (2 sqrt(2 ln 2)) = FWHM / 2.35482...

- Assumption: the stated instrument width is the FWHM of a Gaussian weighting function ([`instruments.md`](instruments.md)).
- Source: standard identity. (`matlab_compat=True` uses 2.355.)

### S-R4 Blob frame, rotation and great-circle placement

X is along the horizontal line of sight, Y across it (left of +X), z vertical; the azimuth A of +X is in degrees clockwise from north. An offset (X, Y) is

    east = X sin A - Y cos A,    north = X cos A + Y sin A

(for A = 0, +X is north and +Y is west), i.e. the matrix [cos(90-A) -sin(90-A); sin(90-A) cos(90-A)] applied to [X; Y]. A node lies at great-circle distance hypot(east, north) and bearing atan2(east, north) from the measurement. A node at vertical offset dz has the pressure of altitude z_c + dz, z_c being the altitude of the measurement pressure.

- Assumptions: spherical Earth; standard-atmosphere kilometres (as MATLAB's `p2h`); each loader's azimuth is the bearing of +X (HIRDLS and MLS checked against the orbit geometry; SABER computed; GNSS symmetric: [`instruments.md`](instruments.md)).
- Source: rotation derived here; matrix form from MATLAB (`sampling_core_v3.m`).

### S-R5 The factored identity

With the same pressure levels in every column, trilinear interpolation is a bilinear horizontal stencil b_c over four columns times a linear-in-log-pressure vertical stencil l_k over two levels, and being on the grid is a horizontal condition times a vertical one. A blob's horizontal nodes (n, weight w_n) are the same at every height and its vertical nodes (j, weight u_j) the same in every column, so

    sum_{n,j} w_n u_j sum_{c,k} b_{nc} l_{jk} T[k,c] = sum_{c,k} H[c] V[k] T[k,c],
    H[c] = sum_n w_n b_{nc},    V[k] = sum_j u_j l_{jk}

with sums over on-grid nodes. The valid weight is (sum of w_n over on-grid n)(sum of u_j over on-grid j). It is the direct method's sum, not an approximation.

- Assumptions: no missing values (else S-R6 node by node); fixed pressure levels (else S-R7, S-R8); view zenith angle zero.
- Source: derived here (algebra).

### S-R6 The missing-data rule

A node has no value if it is off the grid or any interpolation neighbour with non-zero weight is NaN. The sampled value is the sum of w T over nodes with a value divided by the sum of w over them; with none, NaN. `on_grid_fraction` is the sum of w over on-grid nodes; `valid_weight_fraction` the sum over nodes with a value. A measurement whose centre pressure is outside the model's vertical range has no value.

- Assumptions: no down-weighting near a missing value; no minimum `valid_weight_fraction` (the caller thresholds).
- Source: MATLAB (`IncludeNaNs`, `sampling_core_v3.m` lines 735-738; centre rule 585-588); neighbour rule stated here.

### S-R7 The per-column operator (levels that vary between columns)

Where the pressure of level k depends on column c (hybrid levels, p[k, c] = a[k] + b[k] ps[c, t]; or a stored pressure variable), take the bilinear weights b_c of the (up to four) stencil columns. In each column with b_c > 0, find the levels k, k + 1 bracketing p and interpolate linearly in ln p,

    T_c(p) = (1 - w_c) T[k, c] + w_c T[k + 1, c],    w_c = ln(p / p[k, c]) / ln(p[k + 1, c] / p[k, c])

then T(lon, lat, p) = sum_c b_c T_c(p). A point has a value only if EVERY column with b_c > 0 supports p (p[0, c] <= p <= p[last, c]) and the values used are finite. A measurement whose centre point lacks vertical support has no value. Nodes outside the horizontal grid or the nominal `pressure_range` (default: all) are off the grid; unsupported nodes show as `valid_weight_fraction` below `on_grid_fraction`.

- Assumptions: level pressures increase with level index in each column (checked at run time); T linear in ln p between levels. Horizontal-first interpolation on model levels is a different operator when level pressures differ within a stencil; not used.
- Source: derived here (a definition).

### S-R8 The factored form on levels that vary between columns

For the columns c a blob touches, let H[c] = sum over horizontal nodes n and stencil entries in column c of w_n b_{n,c}, and V[c, k] = sum over vertical nodes j of u_j l^c_{j,k}, with l^c_{j,k} the vertical weights of node j in column c (S-R7). Then

    sum_{n, j} w_n u_j T(n, j) = sum_c H[c] sum_k V[c, k] T[k, c]

V depends on the column, so a weight-table row is the sparse vector H[c] V[c, k] over (level, column), not a product (S-R5). A row is valid when every column supports every vertical node with non-zero weight and nothing under a weight is missing; it then equals the direct method, and the weights of nodes with a value sum to (sum_n w_n)(sum_j u_j). Other measurements use the direct method (S-R6, S-R7).

- Assumptions: as S-R5, with the nominal `pressure_range` (default none) the only vertical range condition outside the columns.
- Source: derived here (algebra).

### S-R9 Dependence of table rows on the surface pressure

A weight-table row (S-R8) depends on the surface pressure through the level pressures and through which nodes the columns support. Let n_fixed be the number of leading levels (top first) with b = 0, where p[k, c] = a[k] in every column. A vertical node is independent of ps when p is above the first level or between two of the n_fixed levels; otherwise it depends on ps. A row is stored separably (S-R5) only if all its weighted vertical nodes are independent and the validity of its nodes is an outer product; every row with a dependent node is flagged. A stored pressure variable has no leading levels: every row is flagged. For each time step used by flagged rows the table stores a SHA-256 of the vertical description of their columns; `apply_weights` refuses the field if it differs. Unflagged rows hold for any surface pressure.

- Assumptions: b = 0 levels have the same pressure in every column and increase upward in pressure; a constant a[k] is the same for every time step.
- Source: derived here.

### S-R10 Linear interpolation in time

For model steps t_0 < t_1 < ... and an observation at t_i <= t <= t_{i+1}, each step is sampled completely (S-R5 to S-R9) and the results combined:

    S = (1 - f) S_i + f S_{i+1},    f = (t - t_i) / (t_{i+1} - t_i)

S has no value if either step gives none, or for t outside [t_0, t_last]. This interpolates the sampled value, not the field: exact for a field linear in time, and equal to field interpolation wherever the sampling operator is linear (all but the node-dropping rule of S-R6).

- Assumptions: nothing about the model between steps; linear interpolation smears the phase fronts of waves that move a fraction of a wavelength between steps (why "nearest" is the default).
- Source: derived here (definition).
