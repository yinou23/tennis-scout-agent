"""Serve Elo / return Elo for WTA (dynamic serve/return ratings).

Two ratings per player, both start at 1500 (INITIAL_ELO) and update
with K=32 on the 400-point logistic scale (win_prob from
surface_elo), mirroring EloState/WEloState. Unlike the raw hold/break
rates (ServeState), which are opponent-blind career averages, these
ratings are opponent-adjusted: holding serve against a great
returner moves your serve rating more than holding against a weak
one, and the return rating moves in the opposite direction from the
same observation.

Per match, for server P against returner O:
    n_s  = service games played by P
    held = clamp(n_s - (bp_faced - bp_saved), n_s)
    frac = held / n_s                 # fraction of service games held
    E    = win_prob(serve_P + HOLD_OFFSET, return_O)
    serve_P  += K * (frac - E)
    return_O += K * (E - frac)

HOLD_OFFSET centers the ratings at 1500: with serve_P == return_O
the expected hold is the WTA tour hold prior (0.6481, train
2001-2022), so OFFSET = 400*log10(0.6481/0.3519) = 106.1. Without
it, every serve rating would drift up and every return rating down
until the gap supplied the 0.65 hold rate; the diffs would be the
same in steady state, but the levels would be uninterpretable.

Matches with incomplete serve stats (any of w/l_sv_gms,
w/l_bp_faced, w/l_bp_saved missing, or zero service games) are
skipped: no update, ratings stay at prior -- the same rule
ServeState uses. Retirements are NOT skipped: the service games
actually played are genuine observations, and ServeState updates on
them too. Walkovers have NULL stats and are skipped automatically.

No surface split (overall ratings only): serve data is 0% before
2011 and ~12% in 2011-2015, so a per-surface split would be too
thin; surface variation is already carried by hold_diff
(surface-specific) and by the surface blend inside elo_diff.

Features (A-minus-B diffs, raw Elo points; the Standardizer in the
fit handles scale, as with elo_diff):
    serve_elo_diff  = serve_elo_A - serve_elo_B
    return_elo_diff = return_elo_A - return_elo_B
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from elo import DEFAULT_K, INITIAL_ELO  # noqa: E402
from features import _clamp_won  # noqa: E402
from surface_elo import win_prob  # noqa: E402
from wta_const import WTA_TOUR_HOLD_OVERALL  # noqa: E402

# Expected hold when serve and return ratings are equal, set to the
# WTA tour hold prior (train 2001-2022): 400*log10(p/(1-p)).
HOLD_OFFSET = 400.0 * math.log10(
    WTA_TOUR_HOLD_OVERALL / (1.0 - WTA_TOUR_HOLD_OVERALL))


class ServeEloState:
    """Paired serve/return Elo ratings, walk-forward."""

    def __init__(self, k=DEFAULT_K):
        self.k = k
        self.serve = {}
        self.ret = {}
        # Service games observed per player (coverage tracking).
        self.n_serve_games = {}

    def _serve(self, player_id):
        return self.serve.get(player_id, INITIAL_ELO)

    def _ret(self, player_id):
        return self.ret.get(player_id, INITIAL_ELO)

    def diffs(self, player_a, player_b):
        """(serve_elo_diff, return_elo_diff, both_have_history).

        both_have_history is True only when both players have at
        least one observed service game; otherwise one or both diffs
        are against the 1500 prior and carry no signal.
        """
        sa, sb = self._serve(player_a), self._serve(player_b)
        ra, rb = self._ret(player_a), self._ret(player_b)
        both = (self.n_serve_games.get(player_a, 0) > 0
                and self.n_serve_games.get(player_b, 0) > 0)
        return sa - sb, ra - rb, both

    def update(self, winner_id, loser_id,
               w_sv_gms, w_bp_faced, w_bp_saved,
               l_sv_gms, l_bp_faced, l_bp_saved):
        """Apply one match result. Call only AFTER features were read.

        Any None stat (or zero service games) means the match carries
        no serve data: the state is left untouched.
        """
        stats = (w_sv_gms, w_bp_faced, w_bp_saved,
                 l_sv_gms, l_bp_faced, l_bp_saved)
        if any(s is None for s in stats):
            return
        if w_sv_gms <= 0 or l_sv_gms <= 0:
            return
        # Service games held, per side (same arithmetic as ServeState).
        w_held = _clamp_won(w_sv_gms - (w_bp_faced - w_bp_saved), w_sv_gms)
        l_held = _clamp_won(l_sv_gms - (l_bp_faced - l_bp_saved), l_sv_gms)
        # Winner serving vs loser returning, then the mirror image.
        self._update_pair(winner_id, loser_id, w_held, w_sv_gms)
        self._update_pair(loser_id, winner_id, l_held, l_sv_gms)
        self.n_serve_games[winner_id] = (
            self.n_serve_games.get(winner_id, 0) + w_sv_gms)
        self.n_serve_games[loser_id] = (
            self.n_serve_games.get(loser_id, 0) + l_sv_gms)

    def _update_pair(self, server_id, returner_id, held, played):
        frac = held / played
        expected = win_prob(self._serve(server_id) + HOLD_OFFSET,
                            self._ret(returner_id))
        delta = self.k * (frac - expected)
        self.serve[server_id] = self._serve(server_id) + delta
        self.ret[returner_id] = self._ret(returner_id) - delta
