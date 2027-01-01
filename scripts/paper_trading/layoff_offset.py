"""Layoff-offset challenger arm (TSA Phase D, D6). Stdlib only.

A prediction-time logit offset applied to the LOCKED model's output
probability (ATP 22-col, WTA 20-col). It does NOT touch the Elo
state and does NOT change any locked-model coefficient -- it is a
pure post-processing of the locked probability, in the spirit of
Sackmann's layoff penalty (which works in his own system, but
cannot be ported onto this Elo state directly, so it is applied
at prediction time instead; see the final-reviews synthesis,
Sonnet's unique suggestions).

LAYOFF MEASUREMENT (reuses D1 exactly, no second definition)
------------------------------------------------------------
Days since the player's last played match (games > 0; walkovers do
not count as playing), measured against the D1 approx match date
(tourney_date + round offset, features.approx_match_date) with the
state fed by approx dates -- the same FatigueState that D1's
fatigue_approx uses (features.FatigueState._rest_days /
_layoff_logdays). A player with no match history scores 0
(an unknown player is not a layoff returnee), exactly as D1.

DISCREPANCY FOUND (D1 vs the locked scorers)
---------------------------------------------
The locked scorer modules (twentytwo_col.py, wta_twenty_col.py)
do NOT carry an approx-dated FatigueState: their `fatigue` state
is keyed by tourney_date only. Reading layoff days off it would
understate the layoff by the round offset (0-6 days). The arm
therefore reads from a parallel approx-dated FatigueState
(`fatigue_layoff`) added to each scorer state class -- additive
only, it feeds no locked feature. Live scoring reads against the
actual match date, which is what approx_match_date estimates.

FUNCTIONAL FORM (chosen interpretation -- the review text is
ambiguous here, see below)
---------------------------------------------------------------
Per-player penalty, D1's log form:
    g(days) = beta * ln(days / 60)   for days > 60, else 0
    (natural log; 0 at exactly 60d, continuous there)
Match logit offset, in the lower-id orientation (A = lower id):
    delta = -[g(days_A) - g(days_B)]
    p_adj = sigmoid(logit(p_locked) + delta)
The difference form is the only symmetric choice: if both players
return from equal layoffs the offset cancels, and under a swap
delta negates, so p_adj maps to 1 - p_adj. The arm applies to the
FIRST match back only: after a player plays one match, days since
last match resets to a small number and the offset vanishes. No
persistence tail (matches 2-6 at 0.5, cf. the B7 closure tail) is
in v1; that is a possible v2 if the validation evidence says the
effect persists.

beta is fit per tour on TRAIN 2016-2022 only, by logistic
regression of the outcome on logit(p_locked) as a FIXED offset
plus the layoff-logdays difference as the single free
coefficient. Validation 2023-2024 is never used in the fit.

Cross-check against Carbon's backtest anchors (synthesis,
拍板 1): >240d layoff -0.41 to -0.45 logit; RET after first match
-0.21 logit. A single beta ~= 0.30 reproduces both: at 120d,
ln(2) = 0.693 -> -0.21; at 240d, ln(4) = 1.386 -> -0.42.
If the train fit lands far from 0.30, the two independent
sources disagree and that is reported, not hidden.

AMBIGUITIES IN THE REVIEW TEXT (stated, not silently guessed)
--------------------------------------------------------------
1. The review never specifies the offset's functional form,
   thresholds, or decay. Chosen: D1's ln(days/60) form, 60d
   threshold, first-match-back only (see above).
2. "ATP 2023-2024 effect ~= 60% of the training effect (SE 35%)"
   does not say what "training effect" is. Interpreted as: the
   validation-period layoff coefficient divided by the
   train-period coefficient. The D6 validation script measures
   exactly this ratio on ATP and reports whether it agrees.
3. Whether the offset applies to both players or only the longer
   layoff. Chosen: the difference g(A) - g(B) (symmetric; the
   "longer layoff only" form is asymmetric and breaks the
   swap-symmetry discipline).
4. Whether the arm sits on the Elo baseline or the locked model.
   Chosen: the locked model, per the D6 task.
5. Walkover matches in the evaluation: primary = unfiltered
   (matches the frozen validation Brier); WO-filtered reported
   as a secondary sensitivity.

BAND FORM (diagnostic only)
----------------------------
A 3-band step function (61-120d, 121-240d, >240d) with free
coefficients is fit on train alongside the log form, to check
the shape (log-linear vs saturating vs jumping). It is NOT the
primary arm unless its validation Brier clearly beats the log
form; both validation numbers are reported.

FITTED COEFFICIENTS (frozen after the train fit -- see
scripts/backtest/verify_d6_layoff_offset.py)
------------------------------------------------------
BETA_WTA / BETA_ATP: log-form beta per tour (train 2016-2022).
BAND_COEF_WTA / BAND_COEF_ATP: band-form coefficients per tour.
None until the fit has run and been frozen in.
"""

import math

# D1 threshold: layoff_logdays is 0 at or below 60 days.
LAYOFF_THRESHOLD_DAYS = 60

# Band edges for the diagnostic step function (days).
BAND_EDGES = (60, 120, 240)

# --- Fitted coefficients (train 2016-2022; frozen 2026-12-31) --------
# Log-form beta, logistic fit with logit(p_locked) as a fixed
# offset + layoff-logdays difference, Newton-Raphson, train only:
#   WTA beta = 0.030976 (SE 0.043903, z = 0.71, n = 16,016)
#   ATP beta = 0.012609 (SE 0.044843, z = 0.28, n = 17,192)
# Both are statistically zero: the locked models have already
# absorbed the layoff effect (see the Elo-baseline diagnostic in
# the verify script: beta_elo WTA 0.295, ATP 0.244). The frozen
# values below are the fit's output, not a judgement that the
# arm helps -- validation says it does not (WTA D = -0.000020,
# z = -0.60; ATP D = +0.000015, z = +1.22).
# Source: scripts/backtest/verify_d6_layoff_offset.py, run
# 2026-12-31; output scripts/backtest/outputs/d6_layoff_offset.json.
# The verify script re-fits fresh on every run and asserts the
# frozen constants below match the fresh fit to <1e-9.
BETA_WTA = 0.03097572167653015
BETA_ATP = 0.012608899153143198

# Band-form coefficients (61-120d, 121-240d, >240d), same fit
# method, train 2016-2022. Diagnostic only, not the primary arm.
# WTA [0.0490, 0.0836, 0.0463]; ATP [-0.0874, 0.0577, -0.0063].
BAND_COEF_WTA = [0.048985393396122574, 0.08359868394978562,
                 0.04625775357476799]
BAND_COEF_ATP = [-0.08739665241826607, 0.05769144787800996,
                 -0.006332934084775048]


def layoff_logdays(days):
    """D1's layoff_logdays: ln(days/60) for days > 60, else 0.0.

    days is None (no match history) -> 0.0. Natural log, base e;
    0 at exactly 60d, continuous there. 120d -> 0.693, 240d ->
    1.386, 365d -> 1.806.
    """
    if days is None or days <= LAYOFF_THRESHOLD_DAYS:
        return 0.0
    return math.log(days / LAYOFF_THRESHOLD_DAYS)


def layoff_band(days):
    """Band index for a layoff length: 0 = <=60d, 1 = 61-120d,
    2 = 121-240d, 3 = >240d. None (no history) -> 0."""
    if days is None or days <= BAND_EDGES[0]:
        return 0
    if days <= BAND_EDGES[1]:
        return 1
    if days <= BAND_EDGES[2]:
        return 2
    return 3


def _logit(p):
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    return math.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def offset_logit(days_a, days_b, beta):
    """Logit offset for A (lower-id orientation): -beta * (g(A) - g(B)).

    days_a / days_b are days since each player's last played
    match (None = no history -> 0 penalty). Symmetric by
    construction: offset_logit(b, a) == -offset_logit(a, b).
    """
    return -beta * (layoff_logdays(days_a) - layoff_logdays(days_b))


def apply_offset(p_locked, days_a, days_b, beta):
    """p_locked adjusted by the layoff offset (A = lower-id side).

    Pure function of (p, days_a, days_b, beta); reads no state.
    Swap-symmetric: apply_offset(p, a, b) == 1 - apply_offset(1-p,
    b, a) to floating-point precision.
    """
    return _sigmoid(_logit(p_locked) + offset_logit(days_a, days_b, beta))


def band_offset_logit(days_a, days_b, coefs):
    """Band-form logit offset for A: -(coef[band_A] - coef[band_B]).

    coefs is [c61_120, c121_240, c240plus]; band 0 (<=60d) has
    coefficient 0 by definition.
    """
    ba, bb = layoff_band(days_a), layoff_band(days_b)
    ca = 0.0 if ba == 0 else coefs[ba - 1]
    cb = 0.0 if bb == 0 else coefs[bb - 1]
    return -(ca - cb)


def apply_band_offset(p_locked, days_a, days_b, coefs):
    """p_locked adjusted by the band-form offset (diagnostic)."""
    return _sigmoid(_logit(p_locked) + band_offset_logit(days_a, days_b, coefs))


def layoff_days_for_match(state, a_id, b_id, approx_date):
    """(days_A, days_B) since each player's last played match.

    Reads state.fatigue_layoff, the parallel approx-dated
    FatigueState added to the locked scorer states (D6). Raises
    ValueError if the state has no such attribute -- silently
    falling back to the tourney-date-keyed fatigue state would
    be a second layoff definition (up to 6 days off), so the
    failure is loud, never silent.
    """
    fatigue = getattr(state, "fatigue_layoff", None)
    if fatigue is None:
        raise ValueError(
            "scorer state has no fatigue_layoff (approx-dated "
            "FatigueState); refusing to read layoff days off the "
            "tourney-date-keyed fatigue state")
    return (fatigue._rest_days(a_id, approx_date),
            fatigue._rest_days(b_id, approx_date))
