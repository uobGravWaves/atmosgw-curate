"""
Measure waves in detrended limb profiles and nadir swaths with the Stockwell
transform (preliminary).

``analyse_waves(ds, preset)`` takes the output of ``analysis.detrend`` and
S-transforms each profile along ``level`` with the ``ndst`` package, then
measures the dominant wave at every level: its amplitude and its vertical
wavenumber and, for the adjacent-profile pairs of Alexander et al. (2008), the
horizontal wavenumber along the line between the two profiles. For nadir swaths
(``swath_3d``, ``swath_2dp1``, ``swath_2d``, see "Nadir swaths" below) it
transforms each along-track segment over (along_track, cross_track, level) or
level by level and measures the dominant wave at every point. It is signal
processing only: no gravity, buoyancy frequency, density, east/north rotation
or upward-propagation sign flip. Wavenumbers are reported as measured, as
1/wavelength in km^-1; turning them into wavelengths, directions, energy and
momentum flux is the job of ``atmosgw.curate.parameters.wave_parameters``.

Inputs and outputs
------------------
``analyse_waves(ds, preset, var=None, *, verbose=False, **options)`` -> a new
``xarray.Dataset`` (the input is not altered).

``verbose`` (bool, False): print progress: what is analysed, about every 10 %
of the profiles, pairs or swath segments with the elapsed seconds, and the
total time; for ``swath_2d`` and ``swath_2dp1`` with five segments or fewer,
also the levels within each segment. Not an option of the sets below and not
recorded in the output.

Limb presets. ``ds``: a "profile" Dataset (dimensions ``profile``, ``level``) holding
``<var>_perturbation`` and its flag from ``detrend`` (``fill_nan="zero",
fill_ends=True`` reproduces what MATLAB does before its transform), and
``altitude``. ``limb_pairs`` also needs ``latitude``, ``longitude``, ``time``.
Levels must be evenly spaced (spacing spread below 1 %,
``REGULAR_GRID_TOLERANCE``, as ``grid_limb_sounders`` gives them) and
ascending, or a ValueError is raised; nothing is regridded.
``var`` (None: ``temperature``): the variable that was detrended.

``preset``:

- ``"limb_1d"``: per profile, 1-D S-transform along ``level``; at each level
  the voice (scale) with the largest amplitude is the wave. Outputs on
  (profile, level).
- ``"limb_pairs"``: PRELIMINARY LAYOUT. Links are adjacent profile pairs
  (profile i, i+1). The cospectrum ``S_a conj(S_b)`` of the two spectra is
  taken at each level and its largest peak is the wave. Outputs live on their
  own ``pair`` dimension, (pair, level), length ``profile - 1``, with the
  midpoint of the pair as coordinates.

``options``: ``options="legacy"`` reproduces the group's earlier analysis
(``gwanalyse_limb.m``) as exactly as the data format allows;
``options="default"`` (or none) is the clean set. Any other keyword overrides
the set chosen. Defaults (clean | legacy):

=====================  =====================  ==================================
option                 clean | legacy         meaning
=====================  =====================  ==================================
``c``                  1 | 1                  Gaussian window parameter (STc)
``pad``                20 | 20                zero levels added at each end
                                              before the transform (STPadSize)
``scales``             "all" | "unpadded"     "all": 1 ... half the padded
                                              length (cycles over the padded
                                              profile); "unpadded": 1 ... half
                                              the unpadded (with ``taper``: the
                                              tapered) length; or an array
``min_wavelength_km``  None | None            shortest / longest vertical
``max_wavelength_km``  None | None            wavelength kept (MinLz, MaxLz)
``boost``              True | True            ``limb_1d``: also report the boosted
                                              amplitude (``amplitude_boosted``, see
                                              "Amplitudes" below); False omits it.
                                              No effect on ``limb_pairs``
``drop_first_scale``   False | pairs: True;   ignore the first (longest) scale,
                       limb_1d: True if       as MATLAB's "drop modal
                       n_waves is above 1     frequency": ``limb_pairs``, and
                                              ``limb_1d`` with n_waves above 1
``min_valid_levels``   5 | 5                  profiles with fewer non-zero
                                              levels are not analysed
``max_distance_km``    300 | 300              ``limb_pairs``: a pair level
``max_time_s``         900 | 900              further apart in space or time
                                              is flagged (MaxdX, Maxdt)
``min_fraction``       0.5 | 0.5              a pair with a larger share of
                                              flagged levels than 1 - this is
                                              flagged as a whole (MinFracInProf)
``min_phase_cycles``   0.025 | 0.025          phase differences below this are
                                              flagged (MindPhi)
``check_link``         True | True            False: no distance or time
                                              checks (NoDistDiscard)
``n_waves``            1 | 1                  waves per point (NPeaks); above 1
                                              adds a ``wave`` dimension (below)
``peak_rule``          "consistent" |         how waves 1 ... n_waves are chosen
                       "findpeaks"            when n_waves is above 1 (below)
``taper``              False | False          True: zero levels down to 0 km and
                                              up to 100 km (widened to the data),
                                              or (bottom_km, top_km); the first
                                              of them ramp linearly from the
                                              edge value to 0 (PadandTaper)
``taper_length_km``    5 | 5                  length of the ramp (TaperLength)
``full_spectrum``      False | False          also return each profile's whole
                                              transform (FullST, below)
=====================  =====================  ==================================

Several waves (``n_waves`` above 1). The outputs that describe a wave gain a
last dimension ``wave`` (coordinate 1 ... n_waves, 1 the strongest):
``amplitude_voice``, ``amplitude_voice_b``, ``amplitude_covarying``,
``wavenumber_level``, ``phase``, ``phase_difference``, ``wavenumber_link`` and
``wave_flag``. Geometry (``separation``, ``time_difference``, position) and
``amplitude_boosted`` / ``boost_factor`` (boosting is defined for the dominant
voice only: the largest voice, whatever ``peak_rule`` is) keep their
dimensions. Where a point has fewer waves than n_waves the rest are NaN and
flagged ``no_peak``. A level whose dominant amplitude (unboosted or boosted) is
0 or NaN is flagged ``no_peak`` in every wave. ``peak_rule`` (amplitudes:
``abs(S)`` for ``limb_1d``, ``abs(S_a conj(S_b))`` for pairs, the first scale
left out with ``drop_first_scale``):

- ``"consistent"``: wave 1 is the largest voice, exactly the single-wave
  result (for ``limb_1d`` unless ``drop_first_scale`` is set, which the
  single-wave ``limb_1d`` ignores); waves 2 ... are the other local maxima over
  scale, largest first.
- ``"findpeaks"`` (MATLAB, NPeaks above 1): MATLAB ``findpeaks`` local maxima
  only, largest first (stable on ties): never the first or last scale nor a
  scale next to a left-out one, a flat peak gives its first scale. Wave 1 can
  then differ from the single-wave result. In the ``legacy`` set ``limb_1d``
  also leaves out the first scale when n_waves is above 1 (MATLAB's Analysis 1
  does so only then), and pairs search ``sqrt(abs(S_a conj(S_b)))`` in single
  precision, as MATLAB. With n_waves 1 the largest voice is taken in both rules.

Taper (``taper``, PRELIMINARY). Its purpose: profiles of different height
ranges (two instruments, say) tapered to the same limits are transformed over
the same length, so they share the same voices (scale frequencies) and their
spectra can be compared voice by voice. The tapered profile spans the limits:
``floor((top - bottom) / dz) + 1`` levels (to 1e-6 of a step), with ``dz`` the
mean level step (altitudes filled linearly along each profile first); the data
sit at the nearest of them and the rest are zero. So the voices are the same
whenever the level step and the limits are: pass the same explicit
``(bottom_km, top_km)``, covering every instrument, and the same ``pad`` and
``scales``. ``taper=True`` (0 to 100 km) does the same only if every
instrument lies within 0-100 km: it widens the limits to data beyond them,
differently for each; so does an explicit limit within the data. The
voices being the same does not make the values at a shared height the same:
the windows of the longer voices also reach heights only one instrument covers
(in a test, two ranges of one plane wave differed by up to 10 % in amplitude
8 km inside the shorter range). The first ``round(taper_length_km / dz)``
added levels on each side, made odd, ramp linearly from the edge level's value
to 0 (weights ``linspace(1, 0, ramp + 2)`` without its ends); the very top
level is never ramped. The ``pad`` zero levels are added outside this, and the
scales (``"all"`` or ``"unpadded"``) are those of the tapered length. All
outputs are on the original levels. A profile is analysed if it has
``min_valid_levels`` non-zero levels among its original ones; the ``legacy``
set counts the ramp levels too. The ``analysis`` attribute records the levels
added (below, above, ramp).

Full spectrum (``full_spectrum``): ``spectrum_real`` and ``spectrum_imag``
(float32, units of the input) on (profile, level, scale): each profile's
transform on its original levels, ``spectrum_wavenumber`` (km^-1, on scale)
the frequency of each scale. Two real variables, so that the record can be
saved to netCDF. The voices are ndst's, not conjugated, as ``phase``; MATLAB's
FullST is the same (nph_ndst.m's conjugating transpose is undone by
gwanalyse_limb.m's ``ST'``). The voices are never boosted (boosting changes
only ndst's dominant voice). With wavelength limits only the scales kept are
returned. Pairs: each profile's own spectrum, on the input's
``profile`` dimension. Values are kept at missing levels (MATLAB: NaN); a
profile that is not analysed is NaN. As MATLAB, all profiles must share one
frequency grid (to 1e-6 relative), or a ValueError is raised.

Output variables, on (profile, level) for ``limb_1d`` and (pair, level) for
``limb_pairs`` (with ``n_waves`` above 1 also ``wave``, see above). Data types
(computed in float64 and, as ndst, partly single precision): the wave
quantities, including ``time_difference``, are float32; ``separation``,
``latitude``, ``longitude`` and ``altitude`` are float64; ``time`` is
datetime64[us]; ``profile_a`` and ``profile_b`` are int64; ``wave_flag`` is
uint16.

- ``latitude``, ``longitude``, ``time``, ``altitude``: the input's (pairs:
  midpoint of the two profiles, by the mean of the unit vectors, and time
  halfway between; ``altitude`` the mean of the two). The midpoint longitude
  is returned in (-180, 180] whatever range the input uses (inputs 350 and 355
  give -7.5).
- ``amplitude_voice`` (units of the input): ``abs(S)`` of the dominant voice, never
  boosted, in every preset and option set. Pairs: of the first profile of the pair;
  ``amplitude_voice_b``: of the second.
- ``amplitude_boosted`` (``limb_1d`` with ``boost``; not in ``limb_pairs``) and
  ``boost_factor`` (``amplitude_boosted / amplitude_voice``; NaN where the voice
  amplitude is 0 or NaN): the boosted amplitude of the same voice. See
  "Amplitudes" below. Their attributes ``amplitude_kind`` ("voice", "boosted") and
  ``comment`` say what each is.
- ``amplitude_covarying`` (pairs): ``sqrt(abs(S_a conj(S_b)))``, the geometric
  mean of the two voice amplitudes (never boosted).
- ``wavenumber_level`` (km^-1): the voice's frequency, 1/(vertical
  wavelength). ndst keeps the positive half of the spectrum, so it is always
  positive: the vertical sign is not measured, and the horizontal sign below
  is relative to a vertical wavenumber taken as positive.
- ``phase`` (``limb_1d``, rad): the phase of the voice; ``ndst`` is not
  conjugated in 1-D, so the phase increases with height for a wave with
  positive wavenumber.
- ``phase_difference`` (pairs, rad, in (-pi, pi]): phase of member b minus
  phase of member a, ``angle(conj(S_a) S_b)`` at the peak.
- ``separation`` (pairs, km): great-circle distance between the two profiles at
  each level; ``time_difference`` (s): time of b minus time of a.
- ``wavenumber_link`` (pairs, km^-1): ``phase_difference / (2 pi separation)``,
  the horizontal wavenumber projected on the line from a to b. PRELIMINARY
  sign: as measured, positive when the phase increases from member a to
  member b. ``1/abs(wavenumber_link)`` is MATLAB's ``Lh``. A true phase
  difference of exactly +-pi (and anything beyond it) is aliased, so the sign
  of ``wavenumber_link`` is not determined there.
- ``profile_a``, ``profile_b`` (pairs, per pair): 1-based positions of the
  members along the input's ``profile`` dimension.
- ``wave_flag`` (uint16): bit mask; NaN is used only where nothing could be
  computed. A value is never removed because a test failed. The bits map the
  MATLAB ``FailReason`` codes: 1 ``link_too_far_or_late`` (code 1); 2
  ``too_few_linked_levels`` (code 2: the whole pair); 4
  ``phase_difference_too_small`` (code 3); 8 ``input_missing_or_filled`` (code
  4: the level is NaN or ``filled`` in the input; pairs: in either member,
  MATLAB tests the first only); 16 ``no_peak`` (code 5); 32 ``not_analysed``
  (code 6: too few valid levels, or a pair with a profile that was not
  analysed; values are NaN). More bits will be appended, never moved: 64
  ``below_noise_floor`` and 128 ``no_noise_floor`` are added by
  ``apply_noise_floor`` (``analysis.noise_floor``), not by ``analyse_waves``.
  MATLAB gives one code per point: the first that applies of 4, 6, 2, 1, 3.

Dataset attributes: ``format`` "wave_record" (PRELIMINARY name),
``format_version`` 1, ``preset``, the input's identifying attributes,
``detrending`` (the input's, unchanged) and ``analysis`` (JSON: preset, option
set, every option value used, ``ndst`` version and commit, package version,
the level spacing range, and the scales).

Amplitudes: ``amplitude_voice`` and ``amplitude_boosted``
---------------------------------------------------------
The dominant voice is chosen first, with no boosting, and is the same whether
``boost`` is on or off: wavenumbers and the chosen voice never depend on it. In the
``legacy`` set the phase comes from the boosted call and differs from the unboosted
one by float32 rounding (up to 5e-7 rad); a point is also flagged where the boosted
amplitude is 0 or NaN, so flags can differ from a ``boost=False`` run in such
degenerate cases (none on the real data checked). The amplitude is reported in two
ways, neither of which replaces the other:

- ``amplitude_voice``: ``abs`` of the voice. For a compact wave packet it is a
  lower bound of the amplitude (a packet of 1.5 cycles reads 0.53 to 0.66 of the
  true peak amplitude in the tests). Use it for anything that decides whether a
  wave is present: boosting raises the amplitude of noise.
- ``amplitude_boosted`` (ndst's Hilbert boosting, as MATLAB): two steps. (1) The
  voice field is multiplied by one number so that its mean ``abs`` equals the mean
  envelope of the input (the ``abs`` of its analytic signal). (2) At each point
  ``abs`` of the scaled voice is replaced by ``sqrt(abs(scaled voice) x
  envelope of the input there)``. It is closer to the amplitude of an isolated
  compact wave, but it is partly the envelope of the whole input (noise and other
  waves included), it depends on what else is in the array, and it is defined for
  the one dominant wave only. Use it for the amplitude of an isolated wave.

How each is obtained. ``limb_1d``, ``swath_3d``, ``swath_2d``: ndst is called twice
(``noboost`` and boosted); the unboosted call gives ``amplitude_voice`` and, unless
the ``legacy`` set is used, the wavenumbers and phase (so they are bit for bit
those of a run without boosting). The ``legacy`` set takes wavenumbers, phase and
peaks from the boosted call, as MATLAB (the same voice; the phase differs from the
unboosted one by float32 rounding, up to 5e-7 rad). Dividing the boosted amplitude
by ndst's ``BoostFactor`` agrees with the unboosted one to 6e-8 relative on real
data but gives 0/0 where the voice is 0 and not the unboosted phase, so it is not
used. ``swath_2dp1``: the level's own unboosted amplitude is the largest ``abs`` of
the spectra it already holds (ndst's unboosted ``A`` exactly), the boosted one is
ndst's ``A`` of the same call; the linked-level and covarying amplitudes come from
the (unboosted) spectra. ``limb_pairs``: ``amplitude_voice``, ``amplitude_voice_b`` and
``amplitude_covarying`` come from the unboosted spectra in both option sets and there
is no boosted amplitude: boosting is defined for a profile's or field's own dominant
voice only, and the voice the cospectrum chooses is often not that (and depends on the
partner profile); ``boost`` has no effect. For a boosted amplitude of the same
profiles use ``limb_1d``. An amplitude that
is 0 or NaN is flagged ``no_peak`` (values kept). With a height scaling (swaths) both
amplitudes are divided by the same weights.

Differences from MATLAB (``options="legacy"`` removes those under "set")
-------------------------------------------------------------------------
- Values are kept and flagged where MATLAB sets NaN (FailReason 1, 2, 3, 4);
  only not-analysed points are NaN. Apply the flags to mask as MATLAB does.
- The phase sign: MATLAB's 1-D ``ST'`` conjugated, ``ndst`` does not;
  ``phase_difference`` is the same number as MATLAB's ``angle(cospectrum)``
  because the conjugation cancels in the product, and is signed here.
- Outputs are wavenumbers, not ``Lz`` and ``Lh``, and nothing is computed from
  g, N or density (no ``MF``, ``Ep``, ``BG``).
- MATLAB also skips a profile whose perturbations sum to exactly zero
  (``nansum(Tp) == 0``, FailReason 6); ``analyse_waves`` does not.
- MATLAB's boosted ``A`` of Analysis 1 is ``amplitude_boosted`` (``amplitude_voice``
  is the same voice unboosted).
- Set: ``scales``, ``drop_first_scale``, ``peak_rule`` (table above).
- NPeaks above 1: a missing pair wave is flagged ``no_peak`` (MATLAB leaves
  FailReason 0 with A NaN); MATLAB's A of Analysis 1 is then unboosted, here
  ``amplitude_voice``; a level whose dominant amplitude (unboosted or boosted)
  is 0 or NaN is flagged ``no_peak`` in every wave (MATLAB flags only waves
  with no peak).
- PadandTaper: the tapered length comes from the limits alone (MATLAB rounds
  the levels added on each side up separately: the same counts when the levels
  lie on the limits' lattice, one level more otherwise); a taper limit within
  the data is widened to the data (MATLAB fails); the ramp is MATLAB's.
- FullST is ``spectrum_real`` + i ``spectrum_imag``, values kept at missing
  levels (MATLAB: NaN).
- Not reproduced: the height regularisation (use ``grid_limb_sounders``) and
  the detrending (use ``detrend``).

Nadir swaths: ``swath_3d``, ``swath_2dp1``, ``swath_2d`` (PRELIMINARY)
----------------------------------------------------------------------
``ds``: a "swath" Dataset (dimensions ``along_track``, ``cross_track``,
``level``) on its regular grid (``grid_nadir_sounders``), with
``<var>_perturbation`` and its flag from
``detrend`` (use ``fill_nan="zero", fill_ends=True``: the transform cannot take
NaN), ``altitude`` (one height per level), ``distance_along``,
``distance_cross`` (km) and ``segment``. Spacing is the mean step of those
coordinates (along track within a segment, which restarts it). A ValueError is
raised, as for limb, if the spacing along a dimension that is transformed or
linked across (along and cross track always; ``level`` for ``swath_3d`` and
``swath_2dp1``) varies by 1 % or more (``REGULAR_GRID_TOLERANCE``), if a
coordinate is missing or descending, or if there are fewer than 2 cross-track
points or 2 (``swath_2dp1``: 3) levels. Nothing is regridded or filled: NaN and
``filled`` values are zero in the transform and flagged. Each segment (a run of
equal ``segment``) is transformed on its own, with its own scales; one with
fewer than ``min_segment_rows`` rows is not analysed (flag 32, NaN).

- ``"swath_3d"``: the 3-D transform over (cross_track, along_track, level) at
  the ``n_scales`` strongest 3-D Fourier components (ndst's guided mode, chosen
  with ``ndst.guided_fourier_scales``); the voice with the largest amplitude at
  each point is the wave: amplitude, three wavenumbers, phase.
- ``"swath_2dp1"``: after nph_2dst_plus1.m. The horizontal wavevectors are the
  3-D Fourier scales as above, one per horizontal pair (the strongest first;
  horizontal wavelength limits applied after). Each level is S-transformed in
  2-D at them (``ndst``, ``full``). The cospectrum of the level below and the
  level above (``S_a conj(S_b)``; at the lowest and highest level the two
  nearest) is averaged over levels with a Gaussian weight in height (FWHM
  ``dz / c`` of the vertical, 2.355 standard deviations; weights of 0.2 or less
  dropped; sum 1; single precision), and its largest peak chooses the horizontal
  wavevector. The vertical wavenumber is the phase difference over ``2 dz``.
- ``"swath_2d"``: each level on its own, 2-D, at its ``n_scales`` strongest 2-D
  Fourier components: amplitude, the two horizontal wavenumbers, phase. No
  vertical information; levels are not linked, so the level spacing is not
  checked.

Axis order: MATLAB's arrays are XT x AT x Z, (cross_track, along_track, level);
the Dataset's are (along_track, cross_track, level). The transforms run on
MATLAB's order, so ndst's F1 is the cross-track, F2 the along-track and F3 the
vertical frequency, and its column-major tie rules (which member of a conjugate
pair, which of two equal peaks) are MATLAB's. Per-dimension options and the
spacing are given and recorded in the Dataset's order. Outputs are on the
input's (along_track, cross_track, level) with its coordinates and
``latitude``, ``longitude``, ``time``, ``altitude``, ``distance_along``,
``distance_cross``, ``segment``, ``granule``, ``granule_day`` where it has them.

Options (clean | legacy; a value per dimension is one number or three, in the
order along_track, cross_track, level):

=======================  ======================  =================================
option                   clean | legacy          meaning
=======================  ======================  =================================
``c``                    0.25 | 0.25             Gaussian window parameter (STc)
``n_scales``             1000 | 1000             number of Fourier components
                                                 analysed (NScales)
``min_wavelength_km``    None | None             shortest / longest wavelength
``max_wavelength_km``    None | None             kept, per dimension (2D+1: only
                                                 the horizontal two, applied to
                                                 the scales of the 3-D Fourier
                                                 pairs; as MATLAB)
``boost``                True | True             also report ndst's Hilbert-boosted
                                                 amplitude (``amplitude_boosted``);
                                                 False omits it. The cospectra never
                                                 use it; MATLAB's default is on
``height_scaling``       None | "piecewise"      off; "piecewise": the piecewise
                         (3d)                    scale height (below) at
                                                 ``height_reference_km``; a scale
                                                 height in km; or an array of one
                                                 weight per level. The input is
                                                 multiplied by exp(-(z - z_ref) /
                                                 (2 H)) (or the weights) and the
                                                 amplitudes divided by them after.
                                                 gwanalyse_airs_3d.m scales on its
                                                 3-D route only: None | None for
                                                 ``swath_2dp1``. Not for ``swath_2d``
``height_reference_km``  42 | 42                 z_ref of the scaling
``vertical_sign``        "phase" | "fft"         ``swath_2dp1``: the sign of
                                                 ``wavenumber_level`` from the
                                                 measured phase difference, or
                                                 (MATLAB, lines 368-370) from the
                                                 3-D Fourier scale (always +)
``copy_top_level``       False | True            ``swath_2dp1``: the top level
                                                 takes every value but
                                                 ``phase_difference`` from the one
                                                 below (MATLAB lines 431-434)
``zero_phase_nan``       False | True            ``swath_2dp1``: a phase difference
                                                 of exactly 0 becomes NaN, and so
                                                 does ``wavenumber_level`` (MATLAB
                                                 line 341); the point is flagged 16
``min_segment_rows``     4 | 4                   segments shorter than this are
                                                 not analysed (at least 2)
=======================  ======================  =================================

Output variables, on (along_track, cross_track, level), float32 (computed in
float64 and, as ndst, partly single precision), ``wave_flag`` uint16:

- ``amplitude_voice`` (units of the input): ``abs(S)`` of the dominant voice, never
  boosted (``swath_2dp1``: of the level itself, the voice with the largest amplitude
  at the 3-D scales); ``amplitude_boosted`` and ``boost_factor`` as above (MATLAB's
  A); attributes ``amplitude_kind``, ``comment`` and ``amplitude_scaled_back``
  ("yes" if ``height_scaling`` is on, with ``height_scaling`` describing it; both
  amplitudes are divided by the same weights). ``swath_2dp1`` also has
  ``amplitude_voice_a`` and ``amplitude_voice_b`` (the levels below and above
  at the peak's wavevector, each divided by its own level's weight),
  ``amplitude_covarying`` (``sqrt(abs(averaged cospectrum))`` at the peak,
  divided by the geometric mean of the two weights: for a height scaling that is
  an exponential this is exact for the level, otherwise approximate).
- ``wavenumber_along_track``, ``wavenumber_cross_track`` (km^-1): 1/wavelength
  along that dimension, signed as measured: positive where the phase increases
  with the dimension's index (distance). ``wavenumber_level``: ``swath_3d``:
  positive by construction (ndst keeps the Fourier component with a positive
  vertical wavenumber; a wave tilting the other way comes out with both
  horizontal signs reversed). ``swath_2dp1``: ``phase_difference / (2 pi 2 dz)``,
  signed as measured (positive: phase increases with height).
- ``phase`` (``swath_3d``, ``swath_2d``, rad): phase of the voice.
- ``phase_difference`` (``swath_2dp1``, rad, [-pi, pi]): phase of the level above
  (b) minus the level below (a) at the peak, ``angle(conj(S_a conj(S_b)))``: PRELIMINARY
  sign, as stage 1's pairs (b above a). MATLAB's ``Ph`` is the opposite
  (a minus b).
- ``wave_flag``: the bits above, with these meanings here: 8 the point's own
  input is missing or ``filled`` (neighbours are not checked); 16 no peak (the
  amplitude is 0: nothing in the segment or level, or in ``swath_2dp1`` the
  averaged cospectrum is 0; wavenumbers and phases NaN there, ``amplitude_voice``
  kept); also set where ``amplitude_voice`` or ``amplitude_boosted`` itself is NaN or
  exactly 0 (and, with
  ``zero_phase_nan``, where the phase difference is exactly 0), so every NaN
  amplitude is flagged; 32 not analysed (segment too short, no scale, or a level
  with none: all values NaN). Bits 1, 2 and 4 (links between profiles) are not used. A
  value is never removed because a test failed.
- Attributes: ``format`` "wave_record_swath" (PRELIMINARY name), ``analysis``
  (JSON: option set, every option, spacing, height scaling, per-segment rows and
  numbers of scales, ndst and package versions); the swath's ``gridding``
  (and ``grid``, from versions before the gridders) and ``spatial_dims``.

Sign convention (PRELIMINARY). 3-D and 2-D voices are built from the half of the
spectrum with a positive last-axis wavenumber, so their phase advances along
the positive frequencies of ``F``, and ``swath_3d`` and ``swath_2d`` report
them as they are. A 2-D voice at a scale whose along-track component is
negative, however, runs as the opposite wavevector. In ``swath_2dp1`` the
horizontal scales come from the 3-D components and can be of either sign, so
with ``vertical_sign="phase"`` the horizontal wavevector is reported with the
sign of the member whose phase is measured (positive along track), and
``wavenumber_level`` then carries the tilt of the wave: a plane wave
cos(k.x + l.y - m z) is (k, l, -m), and cos(k.x + l.y + m z) is (k, l, +m),
for l > 0. With ``"fft"`` (MATLAB) the horizontal wavevector is the scale's and
the vertical one is +|m|: the same wave is then (-k, -l, +m).

Differences from MATLAB (``options="legacy"`` removes those under "set"):
- Where nothing could be selected MATLAB sets ``Ph`` NaN (where it is exactly
  0) and gives ``F1``, ``F2`` the first scale; here every wavenumber and phase
  is NaN and the flag says 16 (MATLAB's exact-zero rule for ``Ph`` and ``F3``
  alone is the option ``zero_phase_nan``).
- Wavenumbers are reported as wavenumbers, not through ``k``, ``l``, ``m`` with
  east/north rotation, and ``kh``; no wave mask (``bettermask``).
- MATLAB's boosted ``A`` is ``amplitude_boosted``.
- Set: ``vertical_sign``, ``copy_top_level``, ``zero_phase_nan``,
  ``height_scaling`` (table above); everything else is the same in both sets.
- The scales come from ``guided_fourier_scales``: of each conjugate pair of the
  3-D FFT the one with the lower column-major index (positive vertical), ordered
  by amplitude, ties in index order, as ndst's corrected mask (change A1 of
  ndst's docs/validation.md), where nph_ndst.m found the pairs by sorting
  |imag F|. This changes which voice is the largest at near-ties (see
  docs/validation.md, "Nadir swaths").
- MATLAB spacing: ``gwanalyse_airs_3d`` takes the along-track spacing from the
  first cross-track column of the geolocation; here it is the grid's
  ``distance_along`` (the loader's), so wavenumbers differ by that ratio for the
  same scale.
- ``ZRange``: choose the levels before the call (``isel``); MATLAB's extra
  levels are not used by the transforms.

Science
-------
- Stockwell transform with the Gaussian window of ``c`` and its voices: see
  ``ndst`` (Hindley et al. 2016, doi:10.5194/amt-9-2545-2016; Stockwell et al.
  1996), not re-derived here.
- Adjacent-profile pairs, cospectrum and horizontal wavenumber from the phase
  difference over the separation: Alexander et al. (2008,
  doi:10.1029/2007JD008807), as implemented in ``gwanalyse_limb.m`` (the method
  confirmed against the paper by C. Wright, 2026-12-05); verified against the
  MATLAB code.
- ``wavenumber_link = phase_difference / (2 pi separation)`` assumes that the
  phase difference is below pi in magnitude (no aliasing: wavelengths shorter
  than twice the separation are folded) and that the separation is along the
  wave's horizontal direction only in projection; the result is a projection.
- The voice amplitude of a plane wave is not exactly its amplitude (the window
  retains part of it); the tests state the retention found.
- Swaths: the 3-D and 2-D voices, their windows and the amplitude boosting are
  ndst's (above). The 2D+1 vertical wavenumber is the phase of the cospectrum
  of the two linked levels over twice the level spacing, ``k = dphi / (2 pi 2
  dz)``, so it is unambiguous only below ``1 / (4 dz)`` (a wavelength above
  ``4 dz``); aliased phase differences are not detected. The Gaussian weights
  (FWHM = ``dz / c`` of the vertical, 2.355 standard deviations, cut at 0.2) and
  the single-precision accumulation are nph_2dst_plus1.m's, kept for the match.
  The height scaling ``exp(-(z - z_ref) / (2 H))`` removes the growth of a wave
  amplitude as the square root of the inverse density (scale height H); the
  default scale height of the ``legacy`` set is gwanalyse_airs_3d.m's piecewise
  H from pressure levels: the U.S. Standard Atmosphere 1976 layer bases
  (0, 11, 20, 32, 47, 51, 71 km geopotential [C-R1]), H the mean log-pressure
  scale height of each layer (checked 2026-12-05), 7.29 km at 42 km. The 2D+1 method:
  Wright et al. (2021, AMT 14, 5873, doi:10.5194/amt-14-5873-2021), Sect. 3.3
  (cospectrum of the levels above and below, Gaussian height weights with c = 1
  a FWHM of one level; checked against the code); the paper's 1000 dominant
  wavenumbers are replaced by ndst's. Verified against the MATLAB code.

Origin
------
The group's own MATLAB (port freely): ``gwanalyse_limb.m`` (corwin365/
MatlabFunctions, the S-transform call, Analysis 1 and 2); swaths:
``gwanalyse_airs_3d.m`` (3-D route, height scaling) and ``nph_2dst_plus1.m``
(2D+1), with ``nph_finddomfreqs`` (inside it) replaced by ndst's
``guided_fourier_scales``. The selection, flags, segments and output layout are
new code.

Validation
----------
``tests/test_waves.py`` (known answers); ``tests/test_waves_matlab.py``
(``options="legacy"`` against ``gwanalyse_limb_reference.mat`` and, for swaths,
``gwanalyse_airs_3d_reference.mat``, made by ``tests/matlab/
make_waves_airs_reference.m``); see ``docs/validation.md``.

Status
------
New and preliminary: the pair layout, the flag bits, the output names, the
swath layout and the horizontal-wavenumber, vertical-sign and phase-difference
signs are proposals. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.curate.analysis import detrend, analyse_waves  # doctest: +SKIP
>>> d = detrend(ds, fill_nan="zero", fill_ends=True)  # doctest: +SKIP
>>> w = analyse_waves(d, "limb_pairs", options="legacy")  # doctest: +SKIP
>>> w3 = analyse_waves(swath_d, "swath_3d", options="legacy")  # doctest: +SKIP
>>> wp = analyse_waves(swath_d, "swath_2dp1", height_scaling=7.0)  # doctest: +SKIP

Change log
----------
2026/11/30 [Claude] initial version: limb_1d and limb_pairs
2026/11/30 [Claude] swath_3d, swath_2dp1, swath_2d (nadir swaths)
2026/12/01 [Claude] amplitude_voice always unboosted; new amplitude_boosted; boost on
2026/12/01 [Claude] verbose: progress lines
2026/12/04 [Claude] limb: n_waves (NPeaks), taper (PadandTaper), full_spectrum (FullST)
2026/12/04 [Claude] keeps the gridding attribute; messages name the gridders;
  its own spacing check (moved from detrend)
2026/12/04 [Claude] pair peak picking moved to _pair_peaks (noise_floor shares it)
"""

import json
import warnings
from importlib.metadata import PackageNotFoundError, distribution, version
from time import perf_counter

import numpy as np
import xarray as xr
from ndst import guided_fourier_scales, ndst
from scipy.interpolate import interp1d

from atmosgw.curate import __version__
from atmosgw.curate.analysis.detrend import (
    REGULAR_GRID_TOLERANCE,
    _heights,
    _level_last,
    _noop,
    _progress,
    _spread,
)
from atmosgw.curate.data import states
from atmosgw.curate.geodesy import haversine

LIMB_PRESETS = ("limb_1d", "limb_pairs")
SWATH_PRESETS = ("swath_3d", "swath_2dp1", "swath_2d")
PRESETS = LIMB_PRESETS + SWATH_PRESETS
# the coordinates giving the spacing along the swath dimensions
_SPACING_COORDS = {"cross_track": "distance_cross", "along_track": "distance_along"}

# wave_flag bits (the MATLAB FailReason code in brackets); append only
FLAG_BITS = (
    ("link_too_far_or_late", 1),         # [1]
    ("too_few_linked_levels", 2),        # [2]
    ("phase_difference_too_small", 4),   # [3]
    ("input_missing_or_filled", 8),      # [4]
    ("no_peak", 16),                     # [5]
    ("not_analysed", 32),                # [6]
)  # bits 64 below_noise_floor and 128 no_noise_floor: apply_noise_floor adds them
_BIT = dict(FLAG_BITS)
FLAG_DTYPE = np.uint16

CLEAN = {
    "c": 1.0, "pad": 20, "scales": "all", "min_wavelength_km": None,
    "max_wavelength_km": None, "boost": True, "drop_first_scale": False,
    "min_valid_levels": 5, "max_distance_km": 300.0, "max_time_s": 900.0,
    "min_fraction": 0.5, "min_phase_cycles": 0.025, "check_link": True,
    "n_waves": 1, "peak_rule": "consistent", "taper": False,
    "taper_length_km": 5.0, "full_spectrum": False,
}
PEAK_RULES = ("consistent", "findpeaks")
TAPER_DEFAULT_KM = (0.0, 100.0)  # gwanalyse_limb.m TaperLimits, widened to the data
TAPER_LATTICE_TOLERANCE = 1e-6  # of a level step: (top - bottom) / dz is whole

# swath presets (clean set); per-dimension values are in the Dataset's order
# (along_track, cross_track, level) and a scalar applies to all three
CLEAN_SWATH = {
    "c": 0.25, "n_scales": 1000, "min_wavelength_km": None,
    "max_wavelength_km": None, "boost": True, "height_scaling": None,
    "height_reference_km": 42.0, "vertical_sign": "phase",
    "copy_top_level": False, "zero_phase_nan": False, "min_segment_rows": 4,
}
# the 2D+1 vertical average keeps levels whose Gaussian weight exceeds this, and
# takes the FWHM as 2.355 standard deviations (nph_2dst_plus1.m lines 158, 258)
LINK_WEIGHT_MIN = 0.2
FWHM_PER_SIGMA = 2.355
VERBOSE_LEVELS_MAX_SEGMENTS = 5  # verbose: progress over levels up to this many


def analyse_waves(ds, preset, var=None, *, verbose=False, **options):
    """Waves in detrended limb profiles or nadir swaths (new and preliminary).
    See the module docstring."""
    say = print if verbose else _noop
    start = perf_counter()
    if preset not in PRESETS:
        raise ValueError(f"preset {preset!r} is not available; use one of "
                         f"{', '.join(PRESETS)}.")
    set_name = options.pop("options", None) or "default"
    opt = _resolve_options(preset, set_name, options)
    # the legacy set takes wavenumbers, phases and peaks from the boosted voice, as
    # MATLAB; otherwise from the unboosted one (the same voice either way)
    faithful = set_name == "legacy" and bool(opt["boost"])
    if preset in SWATH_PRESETS:
        return _analyse_swath(ds, preset, var, set_name, opt, faithful, say, start)
    var = var or "temperature"
    pairs = preset == "limb_pairs"

    # 1 prepare: [profile x level] arrays, checks, valid-input mask
    data = _prepare(ds, var, pairs, opt)
    n_prof, n_lev = data["tp"].shape
    # 1b optional taper: zero levels to the taper limits, linear ramp at the ends
    _taper(data, opt, set_name)

    # 2a choose voices: the same scales for every profile (over the tapered length)
    scales = _choose_voices(opt, data["tp"].shape[1])
    say(f"--> Analysing waves: {preset} on {var}, {n_prof} profiles x {n_lev} "
        f"levels, option set {set_name}, {scales.size} scales, boost {opt['boost']}")

    # 2b transform, 3 combine, 4 select, 5 measure
    if pairs:
        out_vars = _pairs(data, scales, opt, say)
        coords = ("pair", "level")
    else:
        out_vars = _single(data, scales, opt, faithful, say)
        coords = ("profile", "level")

    result = _assemble(ds, var, preset, set_name, opt, scales, data, out_vars, coords)
    say(f"--> Wave analysis done in {perf_counter() - start:.1f} s")
    return result


# supporting functions: options and input


def _resolve_options(preset, set_name, given):
    """The options of a set, with the caller's overrides; unknown names raise."""
    if set_name not in ("default", "legacy"):
        raise ValueError(f"options is {set_name!r}; it must be 'default' or "
                         "'legacy'.")
    if preset in SWATH_PRESETS:
        opt = dict(CLEAN_SWATH)
        if set_name == "legacy":  # gwanalyse_airs_3d.m: scaling on the 3-D route only
            opt.update(boost=True, vertical_sign="fft", copy_top_level=True,
                       zero_phase_nan=True,
                       height_scaling="piecewise" if preset == "swath_3d" else None)
        unknown = sorted(set(given) - set(CLEAN_SWATH))
        if unknown:
            raise ValueError(f"unknown option(s) {', '.join(unknown)}; known: "
                             f"{', '.join(CLEAN_SWATH)}.")
        opt.update(given)
        if int(opt["min_segment_rows"]) < 2:
            raise ValueError("min_segment_rows must be at least 2.")
        if opt["vertical_sign"] not in ("phase", "fft"):
            raise ValueError(f"vertical_sign is {opt['vertical_sign']!r}; use "
                             "'phase' or 'fft'.")
        if preset == "swath_2d" and opt["height_scaling"] not in (None, False):
            raise ValueError("height_scaling is for swath_3d and swath_2dp1: "
                             "the 2-D transform of a level does not depend on "
                             "the other levels.")
        return opt
    opt = dict(CLEAN)
    if set_name == "legacy":
        opt.update(scales="unpadded", boost=True, peak_rule="findpeaks",
                   drop_first_scale=(preset == "limb_pairs"))
    unknown = sorted(set(given) - set(CLEAN))
    if unknown:
        raise ValueError(f"unknown option(s) {', '.join(unknown)}; known: "
                         f"{', '.join(CLEAN)}.")
    opt.update(given)
    n_waves = opt["n_waves"]
    if isinstance(n_waves, bool) or int(n_waves) != n_waves or n_waves < 1:
        raise ValueError(f"n_waves is {n_waves!r}; it must be a whole number, 1 or "
                         "more.")
    opt["n_waves"] = int(n_waves)
    # MATLAB Analysis 1 drops the first scale only with NPeaks above 1
    if set_name == "legacy" and preset == "limb_1d" and "drop_first_scale" not in given:
        opt["drop_first_scale"] = opt["n_waves"] > 1
    if opt["peak_rule"] not in PEAK_RULES:
        raise ValueError(f"peak_rule is {opt['peak_rule']!r}; use "
                         f"{' or '.join(map(repr, PEAK_RULES))}.")
    taper = opt["taper"]
    if not (taper is False or taper is True or (
            np.size(taper) == 2 and np.all(np.isfinite(np.asarray(taper, float)))
            and float(taper[0]) < float(taper[1]))):
        raise ValueError(f"taper is {taper!r}; use False, True or (bottom_km, "
                         "top_km) with bottom below top.")
    if not float(opt["taper_length_km"]) > 0:
        raise ValueError("taper_length_km must be above 0.")
    return opt


def _prepare(ds, var, pairs, opt):
    """Check the Dataset and return float64 [profile x level] arrays: tp
    (perturbation, 0 where missing or filled), missing (bool), dz (km, per
    profile), and for pairs latitude, longitude, time."""
    if ds.attrs.get("format") != "profile":
        raise ValueError("analyse_waves needs a limb 'profile' Dataset from "
                         "load_limb_sounders, grid_limb_sounders and detrend.")
    name = f"{var}_perturbation"
    need = [name, "altitude"] + (["latitude", "longitude", "time"] if pairs else [])
    absent = [n for n in need if n not in ds]
    if absent:
        raise ValueError(f"missing {', '.join(absent)}: run analysis.detrend "
                         "first.")
    dims = ("profile", "level")
    pert = np.asarray(ds[name].transpose(*dims).values, dtype=np.float64)
    alt = np.asarray(ds["altitude"].transpose(*dims).values, dtype=np.float64)

    # regular, ascending levels (no regridding here)
    spread, _ = _spacing_spread(ds, dims, "level")
    if spread is not None and np.isfinite(spread) and not abs(spread) < \
            REGULAR_GRID_TOLERANCE:
        raise ValueError(
            f"analyse_waves needs evenly spaced levels, but the spacing of "
            f"altitude varies by {100 * abs(spread):.2g} % (std / mean of the "
            f"steps; regular: below {100 * REGULAR_GRID_TOLERANCE:g} %). Grid "
            "the data on regular heights with grid_limb_sounders (an even "
            "height_scale) before detrend; nothing is regridded here.")
    with np.errstate(invalid="ignore"):
        dz = np.array([np.nanmean(np.diff(a)) if np.isfinite(np.diff(a)).any()
                       else np.nan for a in alt])
    if np.nanmean(dz) <= 0:
        raise ValueError("the levels are in descending height order: reverse "
                         "the level dimension first.")

    # missing: NaN, or filled by detrend (a zero, not a measurement)
    missing = ~np.isfinite(pert)
    flag_name = f"{name}_flag"
    if flag_name in ds:
        flag = np.asarray(ds[flag_name].transpose(*dims).values)
        missing |= states.has_state(flag, "filled")
    tp = np.where(missing, 0.0, pert)

    data = {"tp": tp, "missing": missing, "dz": dz, "altitude": alt}
    if pairs:
        data["latitude"] = np.asarray(ds["latitude"].transpose(*dims).values, float)
        data["longitude"] = np.asarray(ds["longitude"].transpose(*dims).values, float)
        data["time"] = np.asarray(ds["time"].transpose(*dims).values)
    else:
        for n in ("latitude", "longitude", "time"):
            if n in ds:
                data[n] = np.asarray(ds[n].transpose(*dims).values)
    return data


def _taper(data, opt, set_name):
    """PadandTaper of gwanalyse_limb.m, in place: extend tp [profile x level] with
    zero levels down and up to the taper limits (km), the first few of them on
    each side a linear ramp from the edge level's value to 0. Adds data["core"]
    (the original levels within the extended array), data["count"] (the levels
    counted for min_valid_levels: the original ones, or in the legacy set the
    whole extended profile, as MATLAB) and data["taper_levels"] (added below,
    added above, ramp length; None without taper)."""
    tp = data["tp"]
    n_prof, n_lev = tp.shape
    data["core"] = data["count"] = slice(0, n_lev)
    data["taper_levels"] = None
    if opt["taper"] is False:
        return
    # as MATLAB: altitudes filled linearly along each profile, their range, mean step
    alt = _fill_linear(data["altitude"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN profiles)
        low, high = np.nanmin(alt), np.nanmax(alt)
        dz = np.nanmean(np.diff(alt, axis=1))
        mean_alt = np.nanmean(data["altitude"], axis=0)
    if not (np.isfinite(dz) and dz > 0):
        raise ValueError("taper needs at least two finite altitudes in a profile.")
    if opt["taper"] is True:  # MATLAB's default TaperLimits
        bottom = min(TAPER_DEFAULT_KM[0], np.nanmin(mean_alt))
        top = max(TAPER_DEFAULT_KM[1], np.nanmax(mean_alt))
    else:
        bottom, top = (float(v) for v in opt["taper"])
    # the tapered length depends on the limits and dz only, so that profiles of
    # different height ranges tapered to the same limits share their voices; the
    # data sit at the nearest level (MATLAB rounds each side up instead, which
    # gives the same counts when the levels lie on the limits' lattice). A limit
    # within the data is widened to the data (MATLAB fails there).
    bottom, top = min(bottom, low), max(top, high)
    n_span = int(np.floor((top - bottom) / dz + TAPER_LATTICE_TOLERANCE)) + 1
    below = max(int(np.floor((low - bottom) / dz + 0.5)), 0)
    above = max(n_span - n_lev - below, 0)
    ramp = int(np.floor(float(opt["taper_length_km"]) / dz + 0.5))  # MATLAB round
    ramp += 1 - ramp % 2  # make_odd: an even number goes up by one (0 -> 1)
    weight = np.linspace(1, 0, ramp + 2)[1:-1]
    n_ext = below + n_lev + above
    ext = np.zeros((n_prof, n_ext))
    ext[:, below:below + n_lev] = tp
    first, last = below, below + n_lev - 1
    for i in range(1, ramp + 1):
        if first - i >= 0:
            ext[:, first - i] = ext[:, first] * weight[i - 1]
        if last + i < n_ext - 1:  # (as MATLAB: never the very top level)
            ext[:, last + i] = ext[:, last] * weight[i - 1]
    data["tp"] = ext
    data["core"] = slice(below, below + n_lev)
    data["count"] = slice(0, n_ext) if set_name == "legacy" else data["core"]
    data["taper_levels"] = [below, above, ramp]


def _fill_linear(alt):
    """alt [profile x level] with the NaN of each profile filled by linear
    interpolation and extrapolation along level (MATLAB fillmissing 'linear');
    profiles with fewer than 2 values are left as they are."""
    out = np.array(alt, dtype=np.float64)
    index = np.arange(out.shape[1])
    for row in out:
        good = np.isfinite(row)
        if 2 <= good.sum() < row.size:
            row[~good] = interp1d(index[good], row[good],
                                  fill_value="extrapolate")(index[~good])
    return out


def _choose_voices(opt, n_lev):
    """The scales (cycles over the padded profile) every profile is
    transformed with."""
    n_pad = n_lev + 2 * int(opt["pad"])
    scales = opt["scales"]
    if isinstance(scales, str):
        if scales == "all":
            return np.arange(1, n_pad // 2 + 1, dtype=float)
        if scales == "unpadded":  # 1:1:size(Alt,2)/2, of the unpadded length
            return np.arange(1, np.floor(n_lev / 2) + 1, dtype=float)
        raise ValueError(f"scales is {scales!r}; use 'all', 'unpadded' or an array.")
    return np.asarray(scales, dtype=float).ravel()


def _spacing_spread(ds, dims, dim):
    """(spread of the steps along dim, std / mean, and the coordinate used),
    or (None, None) where no spacing is known. level: altitude, every
    profile together; cross_track: distance_cross; along_track:
    distance_along, the largest spread within one segment (it restarts at
    each segment)."""
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # (all-NaN, one step)
        if dim == "level" and "altitude" in ds:
            alt = _level_last(_heights(ds, dims), dims)[0]
            return _spread(np.diff(alt, axis=1)), "altitude"
        name = _SPACING_COORDS.get(dim)
        if name is None or name not in ds or ds[name].dims != (dim,):
            return None, None
        steps = np.diff(np.asarray(ds[name].values, dtype=np.float64))
        if dim == "along_track" and "segment" in ds and ds["segment"].dims == (dim,):
            segment = np.asarray(ds["segment"].values)
            spreads = [_spread(steps[(segment[1:] == s) & (segment[:-1] == s)])
                       for s in np.unique(segment)]
            spreads = [s for s in spreads if np.isfinite(s)]
            return (max(spreads, key=abs) if spreads else np.nan), name
        return _spread(steps), name


# supporting functions: transform


def _transform(tp, dz, scales, opt, boost, core=None, count=None):
    """ndst of one zero-padded profile (n_lev,), or None if it is not analysed.
    core: the levels returned (None: all; a taper's added levels are cut off);
    count: the levels counted for min_valid_levels (None: all).
    Returns a dict with ST [scale x level] (complex64), freqs [scale]
    (km^-1) and the dominant voice's C, A, F1 [level] (boosted if boost)."""
    pad = int(opt["pad"])
    core = core or slice(0, tp.size)
    n_valid = np.count_nonzero(np.abs(tp[count or slice(None)]) > 0)
    if not np.isfinite(dz) or n_valid < opt["min_valid_levels"]:
        return None
    args = [np.pad(tp, pad), scales, [dz], [opt["c"]]]
    if not boost:
        args.append("noboost")
    if opt["min_wavelength_km"] is not None:
        args += ["minwavelengths", [opt["min_wavelength_km"]]]
    if opt["max_wavelength_km"] is not None:
        args += ["maxwavelengths", [opt["max_wavelength_km"]]]
    st = ndst(*args)
    cut = slice(pad + core.start, pad + core.stop)  # remove zero-padding and taper
    return {"ST": st["ST"][:, cut], "freqs": np.asarray(st["freqs"])[0],
            "C": st["C"][0, cut], "A": st["A"][0, cut], "F1": st["F1"][0, cut]}


def _positive(a):
    """True where an amplitude is finite and above 0 (a peak was found)."""
    return np.isfinite(a) & (a > 0)


def _ratio(boosted, voice):
    """amplitude_boosted / amplitude_voice; NaN where the voice amplitude is 0 or NaN
    (those points are flagged)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(voice > 0, np.asarray(boosted, dtype=np.float64) / voice,
                        np.nan)


def _new_spectra(opt, n_prof, n_lev):
    """Storage for full_spectrum (None without it): each profile's transform
    [profile x level x scale] and its frequencies [profile x scale], made at
    the first analysed profile (ndst leaves out scales beyond the wavelength
    limits); NaN for profiles that are not analysed."""
    if not opt["full_spectrum"]:
        return None
    return {"n_prof": n_prof, "n_lev": n_lev, "spectrum": None, "freqs": None}


_GRID_ERROR = ("full_spectrum needs one frequency grid for all profiles, but the "
               "level spacing differs between profiles.")


def _add_spectrum(spectra, i, voice):
    """Store profile i's transform (ST [scale x level], as ndst: not conjugated)."""
    if spectra is None:
        return
    n_scale = voice["ST"].shape[0]
    if spectra["spectrum"] is None:
        spectra["spectrum"] = np.full((spectra["n_prof"], spectra["n_lev"], n_scale),
                                      complex(np.nan, np.nan), np.complex64)
        spectra["freqs"] = np.full((spectra["n_prof"], n_scale), np.nan)
    if spectra["freqs"].shape[1] != n_scale:
        raise ValueError(_GRID_ERROR)
    spectra["spectrum"][i] = voice["ST"].T
    spectra["freqs"][i] = voice["freqs"]


def _spectrum_result(spectra):
    """spectrum_real, spectrum_imag [profile x level x scale] and their
    wavenumbers [scale] (km^-1, the mean over profiles). As MATLAB, the
    profiles must share one frequency grid (to 1e-6 relative)."""
    if spectra is None:
        return {}
    if spectra["spectrum"] is None:  # no profile analysed: no scales known
        spectrum = np.full((spectra["n_prof"], spectra["n_lev"], 0), np.nan,
                           np.complex64)
        return {"spectrum_real": spectrum.real, "spectrum_imag": spectrum.imag,
                "spectrum_wavenumber": np.zeros(0)}
    freqs = spectra["freqs"]
    analysed = np.isfinite(freqs).all(axis=1)
    wavenumber = freqs[analysed].mean(axis=0)
    if not np.allclose(freqs[analysed], wavenumber, rtol=1e-6, atol=0):
        raise ValueError(_GRID_ERROR)
    spectrum = spectra["spectrum"]
    return {"spectrum_real": spectrum.real, "spectrum_imag": spectrum.imag,
            "spectrum_wavenumber": wavenumber}


def _findpeaks(y):
    """Local maxima of y (1-D, float) as MATLAB findpeaks with default options,
    in index order: never the first or last point nor a point next to a NaN; a
    flat peak gives its first point."""
    yt = np.concatenate(([np.nan], y, [np.nan]))  # bookended by NaN, as MATLAB
    finite = np.isfinite(yt)
    # keep the first of any run of equal values (and of NaNs)
    keep = np.concatenate(([0], 1 + np.flatnonzero(
        (yt[:-1] != yt[1:]) & (finite[:-1] | finite[1:]))))
    with np.errstate(invalid="ignore"):
        rise = np.sign(np.diff(yt[keep]))
        top = 1 + np.flatnonzero(np.diff(rise) < 0)
    return keep[top] - 1


def _choose_peaks(size, n_waves, rule):
    """Scale indices [n_waves x level] of the waves in size [scale x level]
    (float64; a NaN scale is never chosen); -1 where there is none. One wave:
    the largest (first on ties, as MATLAB max). More: "consistent", the largest
    then the other local maxima, largest first; "findpeaks", MATLAB's local
    maxima only (never the first or last scale), largest first (stable sort)."""
    choosable = np.where(np.isnan(size), -1.0, size)
    largest = np.argmax(choosable, axis=0)
    if n_waves == 1:
        return largest[None, :]
    index = np.full((n_waves, size.shape[1]), -1)
    for j in range(size.shape[1]):
        column = size[:, j]
        peaks = _findpeaks(column)
        peaks = peaks[np.argsort(-column[peaks], kind="stable")]
        if rule == "consistent":
            peaks = np.concatenate(([largest[j]], peaks[peaks != largest[j]]))
        peaks = peaks[:n_waves]
        index[:len(peaks), j] = peaks
    return index


# supporting functions: limb_1d


def _single(data, scales, opt, faithful, say=_noop):
    """limb_1d: the dominant voice of each profile at each level, unboosted
    (amplitude_voice) and, with boost, boosted (amplitude_boosted). The voice is
    the same either way; wavenumber, phase and peaks are those of the boosted
    transform if faithful (the legacy set), else of the unboosted one."""
    tp, missing = data["tp"], data["missing"]
    n_prof, n_lev = missing.shape
    n_waves = opt["n_waves"]
    shape = (n_prof, n_lev) if n_waves == 1 else (n_prof, n_lev, n_waves)
    amp = np.full(shape, np.nan)
    amp_dominant = np.full((n_prof, n_lev), np.nan)
    amp_boosted = np.full((n_prof, n_lev), np.nan)
    wavenumber = np.full(shape, np.nan)
    phase = np.full(shape, np.nan)
    flag = np.zeros(shape, dtype=FLAG_DTYPE)
    flag[missing] |= _BIT["input_missing_or_filled"]
    spectra = _new_spectra(opt, n_prof, n_lev)
    level = np.arange(n_lev)
    began = perf_counter()
    for i in range(n_prof):
        plain = _transform(tp[i], data["dz"][i], scales, opt, False, data["core"],
                           data["count"])
        if plain is None:
            flag[i] |= _BIT["not_analysed"]
            _progress(say, "profiles", i + 1, n_prof, began)
            continue
        boosted = _transform(tp[i], data["dz"][i], scales, opt, True, data["core"],
                             data["count"]) if opt["boost"] else None
        voice = boosted if faithful else plain
        _add_spectrum(spectra, i, voice)
        a = plain["A"].astype(np.float64)
        amp_dominant[i] = a
        if n_waves == 1:
            amp[i] = a
            peak = _positive(voice["A"])
            wavenumber[i] = np.where(peak, voice["F1"], np.nan)
            phase[i] = np.where(peak, np.angle(voice["C"]), np.nan)
            flag[i, ~peak] |= _BIT["no_peak"]
        else:  # several waves: chosen among the voices of ST [scale x level]
            size = np.abs(voice["ST"]).astype(np.float64)
            if opt["drop_first_scale"]:
                size[0] = np.nan
            index = _choose_peaks(size, n_waves, opt["peak_rule"]).T  # [level x wave]
            found = index >= 0
            safe = np.where(found, index, 0)
            s = voice["ST"][safe, level[:, None]]
            peak = found & (size[safe, level[:, None]] > 0)
            amp[i] = np.where(found, np.abs(s), np.nan)
            wavenumber[i] = np.where(peak, voice["freqs"][safe], np.nan)
            phase[i] = np.where(peak, np.angle(s), np.nan)
            flag[i][~peak] |= _BIT["no_peak"]
        # an amplitude that is 0 or NaN is always flagged, values kept (several
        # waves: the dominant voice's amplitudes, flagged in every wave)
        bad = ~_positive(a)
        if boosted is not None:
            amp_boosted[i] = boosted["A"]
            bad |= ~_positive(boosted["A"])
        flag[i, bad] |= _BIT["no_peak"]
        _progress(say, "profiles", i + 1, n_prof, began)
    out = {"amplitude_voice": amp}
    if opt["boost"]:
        out["amplitude_boosted"] = amp_boosted
        out["boost_factor"] = _ratio(amp_boosted, amp_dominant)
    out.update(wavenumber_level=wavenumber, phase=phase, wave_flag=flag)
    out.update(_spectrum_result(spectra))
    for n in ("latitude", "longitude", "time", "altitude"):  # the input's
        if n in data:
            out[n] = data[n]
    return out


# supporting functions: limb_pairs


def _pairs(data, scales, opt, say=_noop):
    """limb_pairs: the cospectrum of adjacent profiles (a = i, b = i + 1)."""
    tp, missing = data["tp"], data["missing"]
    n_prof, n_lev = missing.shape
    n_pair = max(n_prof - 1, 0)
    n_waves = opt["n_waves"]
    shape = (n_pair, n_lev) if n_waves == 1 else (n_pair, n_lev, n_waves)
    names = ("amplitude_voice", "amplitude_voice_b", "amplitude_covarying",
             "wavenumber_level", "phase_difference", "wavenumber_link")
    out = {n: np.full(shape, np.nan) for n in names}
    flag = np.zeros(shape, dtype=FLAG_DTYPE)
    spectra = _new_spectra(opt, n_prof, n_lev)

    def transform(i):  # profile i, its spectrum stored if wanted
        spec = _transform(tp[i], data["dz"][i], scales, opt, False, data["core"],
                          data["count"])
        if spec is not None:
            _add_spectrum(spectra, i, spec)
        return spec

    # geometry of every pair: separation (km), time difference (s)
    lat, lon, time = data["latitude"], data["longitude"], data["time"]
    separation = np.full((n_pair, n_lev), np.nan)
    time_difference = np.full((n_pair, n_lev), np.nan)
    if n_pair:
        separation = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
        step = time[1:] - time[:-1]  # timedelta64, NaT where a time is missing
        time_difference = np.where(np.isnat(step), np.nan,
                                   step / np.timedelta64(1, "us") / 1e6)
        flag[missing[:-1] | missing[1:]] |= _BIT["input_missing_or_filled"]

    previous = transform(0) if n_prof else None
    level = np.arange(n_lev)
    # per-level geometry, broadcast against waves when there are several
    sep = separation if n_waves == 1 else separation[..., None]
    began = perf_counter()
    for p in range(n_pair):  # pair (p, p + 1)
        this = transform(p + 1)
        spec_a, spec_b = previous, this
        previous = this
        if spec_a is None or spec_b is None:
            flag[p] |= _BIT["not_analysed"]
            _progress(say, "pairs", p + 1, n_pair, began)
            continue

        # 3 combine: cospectrum S_a conj(S_b); 4 select: the largest peak(s)
        cospectrum = spec_a["ST"] * np.conj(spec_b["ST"])  # [scale x level]
        size, index = _pair_peaks(cospectrum, opt)  # index [wave x level]
        found = index >= 0
        peak = np.where(found, index, 0)
        s_a, s_b = spec_a["ST"][peak, level], spec_b["ST"][peak, level]
        has_peak = found & (size[peak, level] > 0)
        nan = ~found
        if n_waves == 1:  # [level]
            s_a, s_b, peak, has_peak, nan = s_a[0], s_b[0], peak[0], has_peak[0], nan[0]
        else:  # [level x wave]
            s_a, s_b, peak, has_peak, nan = s_a.T, s_b.T, peak.T, has_peak.T, nan.T
        flag[p][~has_peak] |= _BIT["no_peak"]

        # 5 measure (NaN where a wave is missing)
        out["amplitude_voice"][p] = np.where(nan, np.nan, np.abs(s_a))
        out["amplitude_voice_b"][p] = np.where(nan, np.nan, np.abs(s_b))
        out["amplitude_covarying"][p] = np.where(
            nan, np.nan, np.sqrt(np.abs(s_a * np.conj(s_b))))
        out["wavenumber_level"][p] = np.where(has_peak, spec_a["freqs"][peak], np.nan)
        # phase of b minus phase of a (the voices are not conjugated)
        dphi = np.angle(np.conj(s_a) * s_b).astype(np.float64)
        out["phase_difference"][p] = np.where(has_peak, dphi, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            k_link = dphi / (2 * np.pi) / sep[p]
        out["wavenumber_link"][p] = np.where(has_peak & (sep[p] > 0), k_link, np.nan)
        small = has_peak & (np.abs(dphi / (2 * np.pi)) < opt["min_phase_cycles"])
        flag[p][small] |= _BIT["phase_difference_too_small"]

        # screening of the link: flag, never remove
        if opt["check_link"]:
            with np.errstate(invalid="ignore"):
                bad = (np.abs(time_difference[p]) > opt["max_time_s"]) | (
                    separation[p] > opt["max_distance_km"])
            flag[p, bad] |= _BIT["link_too_far_or_late"]
            if np.count_nonzero(bad) / n_lev > 1 - opt["min_fraction"]:
                flag[p] |= _BIT["too_few_linked_levels"]
        _progress(say, "pairs", p + 1, n_pair, began)

    out.update(separation=separation, time_difference=time_difference,
               wave_flag=flag)
    out.update(_spectrum_result(spectra))
    lat_mid, lon_mid = _midpoint(lat[:-1], lon[:-1], lat[1:], lon[1:])
    out["latitude"], out["longitude"] = lat_mid, lon_mid
    out["time"] = time[:-1] + (time[1:] - time[:-1]) // 2
    out["altitude"] = 0.5 * (data["altitude"][:-1] + data["altitude"][1:])
    return out


def _pair_peaks(cospectrum, opt):
    """The waves of a cospectrum [scale x level] (complex): its size
    abs(cospectrum) (float64) and the scale indices [n_waves x level] of the
    waves (-1: none), by the options n_waves, peak_rule and drop_first_scale.
    Shared with the noise floor, so that it picks the same waves."""
    n_waves = opt["n_waves"]
    size = np.abs(cospectrum).astype(np.float64)
    # MATLAB's findpeaks runs on sqrt(abs()) in single precision, whose
    # rounding can make neighbouring values equal: use the same numbers
    search = np.sqrt(np.abs(cospectrum)).astype(np.float64) if (
        n_waves > 1 and opt["peak_rule"] == "findpeaks") else size.copy()
    if opt["drop_first_scale"]:
        search[0] = np.nan  # never chosen
    # one wave: the first maximum on ties, as MATLAB max
    return size, _choose_peaks(search, n_waves, opt["peak_rule"])


def _midpoint(lat1, lon1, lat2, lon2):
    """Midpoint of two points on a sphere (mean of the unit vectors), degrees."""
    xyz = []
    for lat, lon in ((lat1, lon1), (lat2, lon2)):
        p, q = np.deg2rad(lat), np.deg2rad(lon)
        xyz.append(np.stack([np.cos(p) * np.cos(q), np.cos(p) * np.sin(q),
                             np.sin(p)]))
    x, y, z = xyz[0] + xyz[1]
    return np.rad2deg(np.arctan2(z, np.hypot(x, y))), np.rad2deg(np.arctan2(y, x))


# supporting functions: output

_VOICE_COMMENT = ("not boosted: abs of the voice chosen at this point; a lower bound "
                  "for a compact wave packet; use it to decide whether a wave is "
                  "present")
_BOOSTED_COMMENT = ("Hilbert-boosted (ndst): the voice scaled by one number so that "
                    "its mean equals the mean envelope of the input, then "
                    "sqrt(abs(scaled voice) x envelope of the input at the point); "
                    "partly the envelope of the whole input (noise and other waves "
                    "included), so it depends on the rest of the array; for the "
                    "amplitude of an isolated wave")
_BOOST_COMMENT = ("boosted over unboosted amplitude; NaN where the unboosted one is "
                  "0 or NaN")


def _amplitude_attrs(key):
    """amplitude_kind and comment of an amplitude variable."""
    if key.startswith("amplitude_boosted"):
        return {"amplitude_kind": "boosted", "comment": _BOOSTED_COMMENT}
    if key == "amplitude_covarying":
        return {"amplitude_kind": "voice", "comment": (
            "geometric mean of the unboosted voice amplitudes of the two linked "
            "profiles or levels at the cospectrum peak (never boosted)")}
    return {"amplitude_kind": "voice", "comment": _VOICE_COMMENT}


def _ndst_commit():
    """The commit ndst was installed from (None if not from Git)."""
    try:
        text = distribution("ndst").read_text("direct_url.json")
        return json.loads(text)["vcs_info"]["commit_id"] if text else None
    except (PackageNotFoundError, KeyError, ValueError):
        return None


def _assemble(ds, var, preset, set_name, opt, scales, data, out_vars, dims):
    name = f"{var}_perturbation"
    units = ds[name].attrs.get("units", "")
    meaning = " ".join(n for n, _ in FLAG_BITS)
    masks = np.array([b for _, b in FLAG_BITS], dtype=FLAG_DTYPE)
    descriptions = {
        "amplitude_voice": ("amplitude of the dominant voice, not boosted", units),
        "amplitude_voice_b": ("amplitude of the dominant voice, second profile, "
                              "not boosted", units),
        "amplitude_boosted": ("amplitude of the dominant voice, Hilbert-boosted",
                              units),
        "boost_factor": ("amplitude_boosted / amplitude_voice", "1"),
        "amplitude_covarying": ("sqrt(abs(S_a conj(S_b))) at the cospectrum peak",
                                units),
        "wavenumber_level": ("vertical wavenumber of the dominant voice, "
                             "1/wavelength, positive by construction", "km-1"),
        "phase": ("phase of the dominant voice", "rad"),
        "phase_difference": ("phase of profile b minus phase of profile a at "
                             "the peak", "rad"),
        "wavenumber_link": ("horizontal wavenumber along the line from a to b, "
                            "phase_difference / (2 pi separation); PRELIMINARY "
                            "sign: positive when the phase increases from a "
                            "to b", "km-1"),
        "separation": ("great-circle distance between the profiles", "km"),
        "time_difference": ("time of profile b minus time of profile a", "s"),
        "latitude": ("latitude", "degrees_north"),
        "longitude": ("longitude", "degrees_east"),
        "altitude": ("altitude", "km"),
        "spectrum_real": ("real part of each profile's S-transform (ndst, not "
                          "conjugated)", units),
        "spectrum_imag": ("imaginary part of each profile's S-transform (ndst, "
                          "not conjugated)", units),
        "spectrum_wavenumber": ("vertical wavenumber of each scale of the "
                                "spectrum, 1/wavelength", "km-1"),
    }
    spectrum_dims = ("profile", "level", "scale")
    result = xr.Dataset()
    for key, values in out_vars.items():
        if key.startswith("spectrum_"):
            long_name, unit = descriptions[key]
            var_dims = ("scale",) if key == "spectrum_wavenumber" else spectrum_dims
            dtype = np.float64 if key == "spectrum_wavenumber" else np.float32
            result[key] = (var_dims, np.asarray(values, dtype=dtype),
                           {"long_name": long_name, "units": unit})
            continue
        var_dims = dims + ("wave",) if np.ndim(values) == 3 else dims
        if key == "wave_flag":
            result[key] = (var_dims, values, {
                "long_name": "wave flags (bit mask)", "flag_masks": masks,
                "flag_meanings": meaning,
                "comment": "bits map the MATLAB FailReason codes; values are "
                           "kept, not set to NaN, where a test fails"})
        elif key == "time":
            result[key] = (dims, values)
        else:
            long_name, unit = descriptions[key]
            attrs = {"long_name": long_name, "units": unit}
            if key.startswith("amplitude"):
                attrs.update(_amplitude_attrs(key))
            elif key.startswith("boost_factor"):
                attrs["comment"] = _BOOST_COMMENT
            dtype = np.float64 if key in ("latitude", "longitude", "altitude",
                                          "separation") else np.float32
            result[key] = (var_dims, np.asarray(values, dtype=dtype), attrs)
    if "wave" in result.dims:
        result = result.assign_coords(wave=("wave", np.arange(
            1, result.sizes["wave"] + 1, dtype=np.int64), {
                "long_name": "wave number at the point, 1 the strongest (see "
                             "the analysis attribute's peak_rule)"}))
    if "profile" in result.dims and "profile" in ds.coords and \
            result.sizes["profile"] == ds.sizes["profile"] and "profile" not in dims:
        result = result.assign_coords(profile=ds["profile"])  # (the spectrum's)
    if preset == "limb_pairs":
        n_pair = result.sizes["pair"]
        result["profile_a"] = (("pair",), np.arange(1, n_pair + 1, dtype=np.int64),
                               {"long_name": "first profile of the pair, 1-based "
                                             "position in the input"})
        result["profile_b"] = (("pair",), np.arange(2, n_pair + 2, dtype=np.int64),
                               {"long_name": "second profile of the pair, 1-based "
                                             "position in the input"})
    for dim in dims:  # (the input's coordinates, where it has them)
        if dim in ds.coords and dim in result.dims and \
                result.sizes[dim] == ds.sizes[dim]:
            result = result.assign_coords({dim: ds[dim]})

    try:
        ndst_version = version("ndst")
    except PackageNotFoundError:
        ndst_version = None
    record = {
        "preset": preset, "option_set": set_name,
        "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in opt.items()},
        "boost": bool(opt["boost"]),
        "variable": var, "scales_used": [float(scales[0]), float(scales[-1]),
                                         int(scales.size)],
        "level_spacing_km": [float(np.nanmin(data["dz"])),
                             float(np.nanmax(data["dz"]))],
        "waves_per_point": int(opt["n_waves"]),
        "taper_levels_below_above_ramp": data.get("taper_levels"),
        "ndst_version": ndst_version,
        "ndst_commit": _ndst_commit(), "atmosgw_curate_version": __version__,
    }
    for key in ("instrument", "product", "characterisation", "data", "time_range",
                "source"):
        if key in ds.attrs:
            result.attrs[key] = ds.attrs[key]
    result.attrs.update({
        "format": "wave_record", "format_version": 1, "preset": preset,
        "status": "new and preliminary",
        "detrending": ds[name].attrs.get("detrending", ds.attrs.get("detrending", "")),
        "analysis": json.dumps(record),
    })
    return result


# swath presets: input, transforms, output
#
# Axis order. MATLAB's AIRS arrays are XT x AT x Z = (cross_track, along_track,
# level); the Dataset's are (along_track, cross_track, level). The transforms
# below run on arrays in MATLAB's order, so that ndst's first axis is the
# cross-track one: F1 is the cross-track, F2 the along-track and F3 the vertical
# frequency, and the column-major tie rules of ndst (which member of a conjugate
# pair is kept, which of two equal peaks comes first) are those of MATLAB.
# Per-dimension options and results are converted at the edges: DS_TO_M turns a
# Dataset-order triple into MATLAB's order, and back (it is its own inverse).

DS_TO_M = (1, 0, 2)
SWATH_DIMS = ("along_track", "cross_track", "level")
SWATH_PASS_THROUGH = ("latitude", "longitude", "time", "altitude", "distance_along",
                      "distance_cross", "segment", "granule", "granule_day")
_SWATH_OUTPUTS = {
    "swath_3d": ("amplitude_voice", "wavenumber_along_track",
                 "wavenumber_cross_track", "wavenumber_level", "phase"),
    "swath_2dp1": ("amplitude_voice", "amplitude_voice_a", "amplitude_voice_b",
                   "amplitude_covarying", "wavenumber_along_track",
                   "wavenumber_cross_track", "wavenumber_level",
                   "phase_difference"),
    "swath_2d": ("amplitude_voice", "wavenumber_along_track",
                 "wavenumber_cross_track", "phase"),
}
_P_AT_SEA_LEVEL = ((1013.25, 0), (226.3210, 11), (54.7489, 20), (8.6802, 32),
                   (1.1091, 47), (0.6694, 51), (0.0396, 71))  # hPa, km


def _analyse_swath(ds, preset, var, set_name, opt, faithful, say=_noop, start=0.0):
    """The swath presets: each along-track segment is transformed on its own."""
    var = var or "temperature"
    data = _prepare_swath(ds, var, preset, opt)
    n_a, n_c, n_l = data["tp"].shape
    shape = (n_a, n_c, n_l)
    say(f"--> Analysing waves: {preset} on {var}, {n_a} along x {n_c} cross x {n_l} "
        f"levels in {len(data['runs'])} segments, option set {set_name}, "
        f"boost {opt['boost']}")
    weights, scaling = _height_weights(data["altitude"], opt)
    names = list(_SWATH_OUTPUTS[preset])
    if opt["boost"]:
        names.insert(1, "amplitude_boosted")
    out = {n: np.full(shape, np.nan) for n in names}
    flag = np.zeros(shape, dtype=FLAG_DTYPE)
    flag[data["missing"]] |= _BIT["input_missing_or_filled"]
    flag_only = np.zeros(shape, bool)  # no_peak flag without NaN (own amplitude 0/NaN)
    segments = []
    began = perf_counter()
    # (progress over levels inside a segment only when there are few segments)
    say_levels = say if len(data["runs"]) <= VERBOSE_LEVELS_MAX_SEGMENTS else _noop
    for done, (a0, a1) in enumerate(data["runs"], start=1):
        part = None
        if a1 - a0 >= opt["min_segment_rows"]:
            part = _swath_segment(preset, data["tp"][a0:a1], data, weights, opt,
                                  faithful, say_levels)
        if part is None:
            flag[a0:a1] |= _BIT["not_analysed"]
            segments.append({"rows": [a0 + 1, a1], "analysed": False})
            _progress(say, "segments", done, len(data["runs"]), began)
            continue
        for key, values in part["out"].items():
            out[key][a0:a1] = values
        flag[a0:a1][part["no_peak"]] |= _BIT["no_peak"]
        flag_only[a0:a1] |= part["flag_only"]
        flag[a0:a1][part["skipped"]] |= _BIT["not_analysed"]
        segments.append({"rows": [a0 + 1, a1], "analysed": True,
                         "scales": part["n_scales"]})
        _progress(say, "segments", done, len(data["runs"]), began)
    for key in out:  # NaN only where nothing could be computed
        if key not in ("amplitude_voice", "amplitude_boosted", "amplitude_voice_a",
                       "amplitude_voice_b", "amplitude_covarying"):
            out[key][(flag & (_BIT["no_peak"] | _BIT["not_analysed"])) > 0] = np.nan
    if opt["boost"]:
        out["boost_factor"] = _ratio(out["amplitude_boosted"], out["amplitude_voice"])
    flag[flag_only] |= _BIT["no_peak"]  # flagged after the NaNs: those values are kept
    out["wave_flag"] = flag
    result = _assemble_swath(ds, var, preset, set_name, opt, scaling, data, out,
                             segments)
    say(f"--> Wave analysis done in {perf_counter() - start:.1f} s")
    return result


def _prepare_swath(ds, var, preset, opt):
    """Check the Dataset and return: tp [along x cross x level] (perturbation, 0
    where missing or filled; float64), missing (bool), spacing [along, cross,
    level] (km, the level one NaN for swath_2d), altitude (level), runs (the
    along_track slices of the segments)."""
    if ds.attrs.get("format") != "swath":
        raise ValueError("analyse_waves needs a nadir 'swath' Dataset from "
                         "load_nadir_sounders, grid_nadir_sounders and detrend.")
    name = f"{var}_perturbation"
    if name not in ds:
        raise ValueError(f"missing {name}: run analysis.detrend first.")
    if set(ds[name].dims) != set(SWATH_DIMS):
        raise ValueError(f"{name} has dimensions {ds[name].dims}; a 3-D swath "
                         f"{SWATH_DIMS} is needed.")
    pert = np.asarray(ds[name].transpose(*SWATH_DIMS).values, dtype=np.float64)
    n_a, n_c, n_l = pert.shape
    n_l_min = {"swath_3d": 2, "swath_2dp1": 3, "swath_2d": 1}[preset]
    if n_c < 2 or n_l < n_l_min:
        raise ValueError(f"{preset} needs at least 2 cross-track points and "
                         f"{n_l_min} levels; this has {n_c} and {n_l}.")
    dims = SWATH_DIMS
    check = ("along_track", "cross_track") + (
        () if preset == "swath_2d" else ("level",))
    for dim in check:  # regular spacing along every dimension used
        spread, source = _spacing_spread(ds, dims, dim)
        if spread is None:
            need = {"along_track": "distance_along", "cross_track": "distance_cross",
                    "level": "altitude"}[dim]
            raise ValueError(f"analyse_waves needs the spacing along {dim!r} "
                             f"({need} on a regular grid) and cannot find it: "
                             "grid the swath with grid_nadir_sounders before "
                             "detrend.")
        if np.isfinite(spread) and not abs(spread) < REGULAR_GRID_TOLERANCE:
            raise ValueError(
                f"analyse_waves needs evenly spaced data, but the spacing of "
                f"{source} (along {dim}) varies by {100 * abs(spread):.2g} % "
                f"(std / mean of the steps; regular: below "
                f"{100 * REGULAR_GRID_TOLERANCE:g} %). Grid the swath with "
                "grid_nadir_sounders before detrend; nothing is regridded or "
                "filled here.")

    # segments: runs of equal values of `segment` (one run if there is none)
    if "segment" in ds and ds["segment"].dims == ("along_track",):
        seg = np.asarray(ds["segment"].values)
        edges = np.flatnonzero(seg[1:] != seg[:-1]) + 1
    else:
        seg, edges = None, np.array([], dtype=int)
    runs = list(zip([0, *edges.tolist()], [*edges.tolist(), n_a])) if n_a else []

    # spacing: mean step (within a segment along track), as MATLAB's mean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (mean of no steps)
        along = np.diff(np.asarray(ds["distance_along"].values, dtype=np.float64))
        if seg is not None:
            along = along[seg[1:] == seg[:-1]]
        dx_along = np.mean(along) if along.size else np.nan
        dx_cross = np.mean(np.diff(np.asarray(ds["distance_cross"].values,
                                              dtype=np.float64)))
        altitude = None
        dz = np.nan
        if "level" in check:
            if "altitude" not in ds or ds["altitude"].dims != ("level",):
                raise ValueError("altitude must be one height per level "
                                 "(dimension 'level') in a regular swath.")
            altitude = np.asarray(ds["altitude"].values, dtype=np.float64)
            dz = np.mean(np.diff(altitude))
    for label, value in (("along-track", dx_along), ("cross-track", dx_cross),
                         ("level", dz)):
        if np.isfinite(value) and value <= 0:
            raise ValueError(f"the {label} spacing is not positive: the "
                             f"{label} coordinate is in descending order; "
                             "reverse that dimension first.")

    missing = ~np.isfinite(pert)
    flag_name = f"{name}_flag"
    if flag_name in ds:
        flag = np.asarray(ds[flag_name].transpose(*SWATH_DIMS).values)
        missing |= states.has_state(flag, "filled")
    return {"tp": np.where(missing, 0.0, pert), "missing": missing,
            "spacing": np.array([dx_along, dx_cross, dz]), "altitude": altitude,
            "runs": runs}


def _per_dimension(value, name):
    """An option given once or per dimension, as a Dataset-order array of 3
    (None stays None)."""
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 1:
        arr = np.repeat(arr, 3)
    if arr.size != 3:
        raise ValueError(f"{name} must be one number or three (along_track, "
                         "cross_track, level).")
    return arr


def _piecewise_scale_height(altitude):
    """H (km) at altitude (km): scale_height in gwanalyse_airs_3d.m (piecewise
    from pressure levels of a standard atmosphere, constant above 71 km)."""
    p, z = zip(*_P_AT_SEA_LEVEL)
    heights = [-(z[i + 1] - z[i]) / np.log(p[i + 1] / p[i]) for i in range(6)]
    heights.append(heights[5])
    return heights[sum(altitude > zi for zi in z[1:])]


def _height_weights(altitude, opt):
    """(weights per level, description). The input is multiplied by the weights
    and the amplitudes divided by them afterwards."""
    scaling = opt["height_scaling"]
    if scaling is None or scaling is False or altitude is None:
        return np.ones(0), {"mode": "off"}  # (no weights: the input is untouched)
    if scaling is True:
        raise ValueError("height_scaling is None, 'piecewise', a scale height in "
                         "km or an array of weights per level.")
    if isinstance(scaling, str):
        if scaling != "piecewise":
            raise ValueError(f"height_scaling {scaling!r}: use 'piecewise', a "
                             "scale height in km or an array.")
        reference = float(opt["height_reference_km"])
        scale_height = _piecewise_scale_height(reference)
    elif np.ndim(scaling) == 0:
        reference = float(opt["height_reference_km"])
        scale_height = float(scaling)
        if not scale_height > 0:
            raise ValueError("height_scaling: the scale height must be positive.")
    else:
        weights = np.asarray(scaling, dtype=np.float64).ravel()
        if weights.size != altitude.size or not (np.isfinite(weights).all()
                                                 and (weights > 0).all()):
            raise ValueError(f"height_scaling: {altitude.size} positive weights "
                             "are needed, one per level.")
        return weights, {"mode": "weights", "weights": weights.tolist()}
    weights = np.exp(-(altitude - reference) / (2 * scale_height))
    return weights, {"mode": "scale_height", "scale_height_km": scale_height,
                     "reference_km": reference,
                     "scale_height_from": "piecewise" if isinstance(scaling, str)
                     else "given"}


def _swath_segment(preset, tp, data, weights, opt, faithful, say=_noop):
    """One segment, tp [rows x cross x level] (Dataset order). None if nothing
    can be analysed; else a dict: out (Dataset-order arrays), no_peak and
    skipped (bool, same shape), n_scales."""
    spacing = data["spacing"][list(DS_TO_M)]  # [cross, along, level]
    c = _per_dimension(opt["c"], "c")[list(DS_TO_M)]
    lo = _per_dimension(opt["min_wavelength_km"], "min_wavelength_km")
    hi = _per_dimension(opt["max_wavelength_km"], "max_wavelength_km")
    lo = None if lo is None else lo[list(DS_TO_M)]
    hi = None if hi is None else hi[list(DS_TO_M)]
    x = np.ascontiguousarray(np.transpose(tp, DS_TO_M))  # [cross x along x level]
    if weights.size:
        x = x * weights
    if not np.isfinite(spacing[:2 if preset == "swath_2d" else 3]).all():
        return None
    if preset == "swath_3d":
        res = _swath_3d(x, spacing, c, lo, hi, weights, opt, faithful)
    elif preset == "swath_2dp1":
        res = _swath_2dp1(x, spacing, c, lo, hi, weights, opt, say)
    else:
        res = _swath_2d(x, spacing, c, lo, hi, weights, opt, faithful, say)
    if res is None:
        return None
    back = {k: np.transpose(v, DS_TO_M) for k, v in res["out"].items()}
    return {"out": back, "no_peak": np.transpose(res["no_peak"], DS_TO_M),
            "flag_only": np.transpose(
                res.get("flag_only", np.zeros_like(res["no_peak"])), DS_TO_M),
            "skipped": np.transpose(res["skipped"], DS_TO_M),
            "n_scales": res["n_scales"]}


def _guided(x, opt, spacing, lo, hi):
    """The scales of ndst's guided mode for x (axes in MATLAB order), strongest
    first, N x M."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # (fewer scales than asked)
        scales, _ = guided_fourier_scales(x, opt["n_scales"], spacing, lo, hi)
    return scales


def _transforms(args, opt, faithful):
    """ndst of the same input without and, with boost, with the Hilbert boosting:
    (the transform wavenumbers, phase and peaks come from, unboosted, boosted or
    None). The voice is chosen before boosting, so it is the same in both; the
    unboosted one is used unless faithful (the legacy set, as MATLAB)."""
    plain = ndst(*args, "noboost")
    boosted = ndst(*args) if opt["boost"] else None
    return (boosted if faithful else plain), plain, boosted


def _amplitudes(plain, boosted, weights, faithful):
    """(unboosted, boosted or None, peak, other): float64 amplitudes scaled back
    by the weights, the peak mask of the transform the voice comes from, and the
    points where only the other amplitude is 0 or NaN (flagged, values kept)."""
    amp = plain["A"].astype(np.float64)
    amp_boosted = None if boosted is None else boosted["A"].astype(np.float64)
    if weights.size:  # scaled back (A only, as MATLAB; phase is unchanged)
        amp = amp / weights
        amp_boosted = None if boosted is None else amp_boosted / weights
    own = amp_boosted if faithful else amp
    peak = _positive(own)
    other = ~_positive(amp)
    if amp_boosted is not None:
        other = other | ~_positive(amp_boosted)
    return amp, amp_boosted, peak, other & peak


def _swath_3d(x, spacing, c, lo, hi, weights, opt, faithful):
    """swath_3d: the dominant voice of the 3-D transform at every point."""
    scales = _guided(x, opt, spacing, lo, hi)
    if scales.shape[1] == 0:
        return None
    st, plain, boosted = _transforms((x, scales, spacing, c), opt, faithful)
    amp, amp_boosted, peak, flag_only = _amplitudes(plain, boosted, weights, faithful)
    out = {"amplitude_voice": amp}
    if boosted is not None:
        out["amplitude_boosted"] = amp_boosted
    out.update(phase=np.angle(st["C"]).astype(np.float64),
               wavenumber_cross_track=st["F1"].astype(np.float64),
               wavenumber_along_track=st["F2"].astype(np.float64),
               wavenumber_level=st["F3"].astype(np.float64))
    for key in out:
        if not key.startswith("amplitude"):
            out[key] = np.where(peak, out[key], np.nan)
    return {"out": out, "no_peak": ~peak, "flag_only": flag_only,
            "skipped": np.zeros(x.shape, bool), "n_scales": int(scales.shape[1])}


def _swath_2d(x, spacing, c, lo, hi, weights, opt, faithful, say=_noop):
    """swath_2d: the dominant voice of the 2-D transform of each level."""
    began = perf_counter()
    n_c, n_a, n_l = x.shape
    keys = ["amplitude_voice"] + (["amplitude_boosted"] if opt["boost"] else []) + [
        "phase", "wavenumber_cross_track", "wavenumber_along_track"]
    out = {k: np.full(x.shape, np.nan) for k in keys}
    flag_only = np.zeros(x.shape, bool)
    no_peak = np.zeros(x.shape, bool)
    skipped = np.zeros(x.shape, bool)
    counts = []
    for z in range(n_l):
        lo2 = None if lo is None else lo[:2]
        hi2 = None if hi is None else hi[:2]
        scales = _guided(x[:, :, z], opt, spacing[:2], lo2, hi2)
        if scales.shape[1] == 0:
            skipped[:, :, z] = True
            _progress(say, "levels", z + 1, n_l, began)
            continue
        counts.append(int(scales.shape[1]))
        st, plain, boosted = _transforms((x[:, :, z], scales, spacing[:2], c[:2]),
                                         opt, faithful)
        amp, amp_boosted, peak, other = _amplitudes(plain, boosted, np.ones(0),
                                                    faithful)
        out["amplitude_voice"][:, :, z] = amp
        if boosted is not None:
            out["amplitude_boosted"][:, :, z] = amp_boosted
        flag_only[:, :, z] = other
        for key, field in (("phase", None), ("wavenumber_cross_track", "F1"),
                           ("wavenumber_along_track", "F2")):
            values = (np.angle(st["C"]) if field is None else st[field])
            out[key][:, :, z] = np.where(peak, values, np.nan)
        no_peak[:, :, z] = ~peak
        _progress(say, "levels", z + 1, n_l, began)
    if not counts:
        return None
    return {"out": out, "no_peak": no_peak, "flag_only": flag_only,
            "skipped": skipped, "n_scales": [min(counts), max(counts)]}


def _swath_2dp1(x, spacing, c, lo, hi, weights, opt, say=_noop):
    """swath_2dp1: nph_2dst_plus1.m. The horizontal wavevectors are the dominant
    3-D Fourier scales (one member of each conjugate pair, one per horizontal
    pair); every level is S-transformed in 2-D at them; the vertical wavenumber
    comes from the phase of the cospectrum of the levels above and below,
    averaged over levels with a Gaussian weight."""
    n_c, n_a, n_l = x.shape
    dz = spacing[2]
    scales = _guided(x, opt, spacing, None, None)  # no limits: as MATLAB
    # one scale per horizontal pair (the strongest first), in order of strength
    _, first = np.unique(scales[:2].T, axis=0, return_index=True)
    scales = scales[:, np.sort(first)]
    if lo is not None or hi is not None:  # horizontal wavelength limits only
        with np.errstate(divide="ignore"):
            wavelength = np.abs((spacing[:2] * np.array([n_c, n_a]))[:, None]
                                / scales[:2])
        good = np.ones(scales.shape[1], bool)
        if lo is not None:
            good &= (wavelength >= lo[:2, None]).all(axis=0)
        if hi is not None:
            good &= (wavelength <= hi[:2, None]).all(axis=0)
        scales = scales[:, good]
    if scales.shape[1] == 0:
        return None
    n_s = scales.shape[1]

    # 2-D transforms of every level at those scales
    # (the spectra are the unboosted voices whether or not boosting is on; the
    # unboosted amplitude of the level is their largest abs, which is ndst's A
    # without boosting bit for bit, so no second transform is needed)
    spectra, own = [], np.empty(x.shape)
    own_boosted = np.empty(x.shape) if opt["boost"] else None
    began = perf_counter()
    for z in range(n_l):
        st = ndst(x[:, :, z], scales[:2], spacing[:2], c[:2], "full",
                  *([] if opt["boost"] else ["noboost"]))
        spectra.append(st["ST"])  # complex64 [cross x along x scale]
        if opt["boost"]:
            own[:, :, z] = np.abs(st["ST"]).max(axis=-1)
            own_boosted[:, :, z] = st["A"]
        else:
            own[:, :, z] = st["A"]
        _progress(say, "levels transformed", z + 1, n_l, began)

    def partner(i):  # the levels (lower, upper) whose cospectrum belongs to i
        if i == 0:
            return 0, 2
        if i == n_l - 1:
            return n_l - 3, n_l - 1
        return i - 1, i + 1

    # vertical average of the cospectra: Gaussian in height, FWHM dz / c_level
    zstd = dz / c[2] / FWHM_PER_SIGMA
    names = ("amplitude_voice_a", "amplitude_voice_b", "amplitude_covarying",
             "wavenumber_cross_track", "wavenumber_along_track",
             "wavenumber_level", "phase_difference")
    out = {k: np.empty(x.shape) for k in names}
    has = np.zeros(x.shape, bool)
    zero_phase = np.zeros(x.shape, bool)  # phase difference exactly 0 (zero_phase_nan)
    index = np.arange(n_l)
    began = perf_counter()
    for z in range(n_l):
        w = np.exp(-(((index - z) * dz) / (np.sqrt(2) * zstd)) ** 2)
        used = np.flatnonzero(w > LINK_WEIGHT_MIN)
        w = w[used] / np.sum(w[used])
        average = np.zeros((n_c, n_a, n_s), dtype=np.complex64)  # (single, as MATLAB)
        for j, wj in zip(used, w):
            a, b = partner(int(j))
            average += float(wj) * (spectra[a] * np.conj(spectra[b]))
        peak = np.argmax(np.abs(average), axis=-1)
        at_peak = np.take_along_axis(average, peak[..., None], -1)[..., 0]
        has[:, :, z] = np.abs(at_peak) > 0
        a, b = partner(z)  # the linked levels
        out["amplitude_voice_a"][:, :, z] = np.abs(
            np.take_along_axis(spectra[a], peak[..., None], -1)[..., 0])
        out["amplitude_voice_b"][:, :, z] = np.abs(
            np.take_along_axis(spectra[b], peak[..., None], -1)[..., 0])
        out["amplitude_covarying"][:, :, z] = np.sqrt(np.abs(at_peak))
        k_cross = scales[0][peak] / (n_c * spacing[0])
        k_along = scales[1][peak] / (n_a * spacing[1])
        # phase of the upper level minus the lower (the cospectrum is
        # lower x conj(upper)); over 2 dz, both for the ends and the middle
        dphi = np.angle(np.conj(at_peak)).astype(np.float64)
        k_phase = dphi / (2 * np.pi * 2 * dz)
        if opt["zero_phase_nan"]:  # nph_2dst_plus1.m line 341
            zero_phase[:, :, z] = has[:, :, z] & (dphi == 0)
            dphi, k_phase = _zero_phase_to_nan(dphi, k_phase)
        out["phase_difference"][:, :, z] = dphi
        if opt["vertical_sign"] == "fft":  # nph_2dst_plus1.m lines 368-370
            out["wavenumber_level"][:, :, z] = np.sign(scales[2][peak]) * np.abs(
                k_phase)
        else:
            # a 2-D voice keeps the half of the spectrum with a positive
            # along-track component, so for a scale with a negative one its
            # phase runs as the opposite horizontal wavevector: report that
            # one, so that the three signs are those of one plane wave
            turned = np.where(k_along < 0, -1.0, 1.0)
            k_cross, k_along = turned * k_cross, turned * k_along
            out["wavenumber_level"][:, :, z] = k_phase
        out["wavenumber_cross_track"][:, :, z] = k_cross
        out["wavenumber_along_track"][:, :, z] = k_along
        _progress(say, "levels linked", z + 1, n_l, began)
    if weights.size:  # own amplitude scaled back by its own level's weight, before
        own = own / weights  # any copy: a copied value keeps its source's scaling
        if opt["boost"]:
            own_boosted = own_boosted / weights
    if opt["copy_top_level"]:  # MATLAB copies every field but Ph from the level below
        # (the linked levels of the top level are those of the level below, so
        # the scaling of a_, b_ and covarying below stays right after the copy)
        for key in out:
            if key != "phase_difference":
                out[key][:, :, -1] = out[key][:, :, -2]
        own[:, :, -1] = own[:, :, -2]
        if opt["boost"]:
            own_boosted[:, :, -1] = own_boosted[:, :, -2]
        has[:, :, -1] = has[:, :, -2]
        zero_phase[:, :, -1] |= zero_phase[:, :, -2]
    if weights.size:  # a, b, covarying: each by the weights of its linked levels
        w_a, w_b = weights[_linked(n_l, 0)], weights[_linked(n_l, 1)]
        out["amplitude_voice_a"] /= w_a
        out["amplitude_voice_b"] /= w_b
        out["amplitude_covarying"] /= np.sqrt(w_a * w_b)  # geometric mean of the two
    out["amplitude_voice"] = own
    # also flagged 16, with no value changed: the level's own amplitude (either) is
    # NaN or 0, or the exact-zero phase difference of zero_phase_nan
    flag_only = ~_positive(own) | zero_phase
    if opt["boost"]:
        out["amplitude_boosted"] = own_boosted
        flag_only = flag_only | ~_positive(own_boosted)
    flag_only &= has
    for key in out:
        if not key.startswith("amplitude_boosted") and key != "amplitude_voice":
            out[key] = np.where(has, out[key], np.nan)
    return {"out": out, "no_peak": ~has, "flag_only": flag_only,
            "skipped": np.zeros(x.shape, bool),
            "n_scales": int(n_s)}


def _zero_phase_to_nan(phase_difference, wavenumber):
    """MATLAB's ``phasediff(phasediff == 0) = NaN``: a phase difference of exactly
    0 and the wavenumber from it become NaN (new arrays)."""
    zero = phase_difference == 0
    return (np.where(zero, np.nan, phase_difference),
            np.where(zero, np.nan, wavenumber))


def _linked(n_l, which):
    """For each level, the index of its lower (0) or upper (1) linked level."""
    pairs = [(0, 2)] + [(i - 1, i + 1) for i in range(1, n_l - 1)] + [
        (n_l - 3, n_l - 1)]
    return np.array([p[which] for p in pairs])


def _assemble_swath(ds, var, preset, set_name, opt, scaling, data, out, segments):
    name = f"{var}_perturbation"
    units = ds[name].attrs.get("units", "")
    scaled = scaling["mode"] != "off"
    amplitude_attrs = {"units": units, "height_scaling": json.dumps(scaling),
                       "amplitude_scaled_back": "yes" if scaled else "no"}
    at_level = " at the level itself" if preset == "swath_2dp1" else ""
    descriptions = {
        "amplitude_voice": ("amplitude of the dominant voice" + at_level
                            + ", not boosted", units),
        "amplitude_boosted": ("amplitude of the dominant voice" + at_level
                              + ", Hilbert-boosted", units),
        "boost_factor": ("amplitude_boosted / amplitude_voice", "1"),
        "amplitude_voice_a": ("amplitude of the level below (a) at the "
                              "covarying wavevector", units),
        "amplitude_voice_b": ("amplitude of the level above (b) at the "
                              "covarying wavevector", units),
        "amplitude_covarying": ("sqrt(abs(averaged cospectrum)) at its peak",
                                units),
        "wavenumber_along_track": ("wavenumber along track, 1/wavelength, "
                                   "signed as measured (positive: phase "
                                   "increases along increasing along_track)",
                                   "km-1"),
        "wavenumber_cross_track": ("wavenumber across track, 1/wavelength, "
                                   "signed as measured (positive: phase "
                                   "increases along increasing cross_track)",
                                   "km-1"),
        "wavenumber_level": (
            "vertical wavenumber, 1/wavelength; swath_3d: positive by "
            "construction; swath_2dp1: phase_difference / (2 pi 2 dz), signed as "
            "measured (positive: phase increases with height)" +
            ("; sign from the 3-D Fourier scale (vertical_sign='fft')"
             if opt["vertical_sign"] == "fft" else ""), "km-1"),
        "phase": ("phase of the dominant voice", "rad"),
        "phase_difference": ("phase of the level above (b) minus the level below "
                             "(a) at the cospectrum peak, over 2 dz; PRELIMINARY "
                             "sign", "rad"),
    }
    meaning = " ".join(n for n, _ in FLAG_BITS)
    masks = np.array([b for _, b in FLAG_BITS], dtype=FLAG_DTYPE)
    result = xr.Dataset()
    for key, values in out.items():
        if key == "wave_flag":
            result[key] = (SWATH_DIMS, values, {
                "long_name": "wave flags (bit mask)", "flag_masks": masks,
                "flag_meanings": meaning,
                "comment": "bits as for the limb presets (input_missing_or_filled: "
                           "this point's own input; not_analysed: segment too "
                           "short or no usable scales); values are kept, not "
                           "set to NaN, where a test fails"})
            continue
        long_name, unit = descriptions[key]
        attrs = {"long_name": long_name, "units": unit}
        if key.startswith("amplitude"):
            attrs.update(amplitude_attrs)
            attrs.update(_amplitude_attrs(key))
        elif key == "boost_factor":
            attrs["comment"] = _BOOST_COMMENT
        result[key] = (SWATH_DIMS, np.asarray(values, dtype=np.float32), attrs)
    for key in SWATH_PASS_THROUGH:  # the input's geolocation and coordinates
        if key in ds and set(ds[key].dims) <= set(SWATH_DIMS):
            result[key] = (ds[key].dims, ds[key].values, dict(ds[key].attrs))
    for dim in SWATH_DIMS:
        if dim in ds.coords:
            result = result.assign_coords({dim: ds[dim]})

    try:
        ndst_version = version("ndst")
    except PackageNotFoundError:
        ndst_version = None
    spacing = data["spacing"]
    record = {
        "preset": preset, "option_set": set_name,
        "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in opt.items()},
        "boost": bool(opt["boost"]),
        "variable": var, "waves_per_point": 1,
        "spacing_km": [None if not np.isfinite(s) else float(s) for s in spacing],
        "spacing_order": list(SWATH_DIMS), "height_scaling": scaling,
        "amplitude_scaled_back": scaled, "segments": segments,
        "ndst_version": ndst_version, "ndst_commit": _ndst_commit(),
        "atmosgw_curate_version": __version__,
    }
    for key in ("instrument", "product", "characterisation", "data", "time_range",
                "source", "grid", "gridding", "spatial_dims"):
        if key in ds.attrs:
            result.attrs[key] = ds.attrs[key]
    result.attrs.update({
        "format": "wave_record_swath", "format_version": 1, "preset": preset,
        "status": "new and preliminary",
        "amplitude_scaled_back": "yes" if scaled else "no",
        "detrending": ds[name].attrs.get("detrending", ds.attrs.get("detrending", "")),
        "analysis": json.dumps(record),
    })
    return result
