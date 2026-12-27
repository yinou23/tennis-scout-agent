"""WTA versions of the serve / point-serve / clutch states.

The ATP classes in features.py read the ATP tour priors as module
globals (TOUR_HOLD_OVERALL, TOUR_HOLD_PRIOR, POINT_SERVE_PRIOR,
POINT_SERVE_SURFACE_PRIOR, COMEBACK_PRIOR). The WTA subclasses
below override only the methods that touch those constants, using
the WTA priors from wta_const.py (train 2001-2022, WTA data).
Update logic, shrinkage K values, and every other state
(FormState, FatigueState, WEloState, H2HState, DominanceState,
WinRateState, VenueState, EventState, RetirementState) are reused
unchanged from features.py -- they carry no tour-specific constants.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from features import (  # noqa: E402
    _POINT_STATS,
    CLUTCH_COMEBACK_SHRINK_K,
    CLUTCH_DECSET_SHRINK_K,
    CLUTCH_TB_SHRINK_K,
    ClutchState,
    PointServeState,
    RecentServeState,
    ServeState,
)
from wta_const import (  # noqa: E402
    WTA_COMEBACK_PRIOR,
    WTA_POINT_SERVE_PRIOR,
    WTA_POINT_SERVE_SURFACE_PRIOR,
    WTA_TOUR_HOLD_OVERALL,
    WTA_TOUR_HOLD_PRIOR,
)


class WTAServeState(ServeState):
    """Career hold/break with WTA tour priors."""

    def _overall_rates(self, player_id):
        """(hold, break) shrunk toward the WTA tour overall prior."""
        entry = self._players.get(player_id)
        if entry is None:
            return WTA_TOUR_HOLD_OVERALL, 1.0 - WTA_TOUR_HOLD_OVERALL
        svc_won, svc_played, ret_won, ret_played = entry["overall"]
        hold = self._shrunk(svc_won, svc_played, WTA_TOUR_HOLD_OVERALL)
        brk = self._shrunk(ret_won, ret_played, 1.0 - WTA_TOUR_HOLD_OVERALL)
        return hold, brk

    def rates(self, player_id, surface):
        """(hold, break) for one player on a surface, pre-match state."""
        hold_overall, brk_overall = self._overall_rates(player_id)
        if surface is None:
            return hold_overall, brk_overall
        entry = self._players.get(player_id)
        if entry is None:
            prior = WTA_TOUR_HOLD_PRIOR.get(surface, WTA_TOUR_HOLD_OVERALL)
            return prior, 1.0 - prior
        surf = entry["by_surface"].get(surface)
        if surf is None:
            return hold_overall, brk_overall
        svc_won, svc_played, ret_won, ret_played = surf
        hold = self._shrunk(svc_won, svc_played, hold_overall)
        brk = self._shrunk(ret_won, ret_played, brk_overall)
        return hold, brk


class WTARecentServeState(RecentServeState):
    """Recent-60-day hold/break with WTA tour priors."""

    def rates(self, player_id, surface, date):
        """(hold, break) over the last 60 days, pre-match state."""
        entries = self._window(player_id, date)
        if not entries:
            prior = WTA_TOUR_HOLD_PRIOR.get(surface, WTA_TOUR_HOLD_OVERALL) \
                if surface is not None else WTA_TOUR_HOLD_OVERALL
            return prior, 1.0 - prior
        svc_won = sum(e[2] for e in entries)
        svc_played = sum(e[3] for e in entries)
        ret_won = sum(e[4] for e in entries)
        ret_played = sum(e[5] for e in entries)
        hold_overall = self._shrunk(svc_won, svc_played, WTA_TOUR_HOLD_OVERALL)
        brk_overall = self._shrunk(ret_won, ret_played, 1.0 - WTA_TOUR_HOLD_OVERALL)
        if surface is None:
            return hold_overall, brk_overall
        surf = [e for e in entries if e[1] == surface]
        if not surf:
            return hold_overall, brk_overall
        hold = self._shrunk(sum(e[2] for e in surf),
                            sum(e[3] for e in surf), hold_overall)
        brk = self._shrunk(sum(e[4] for e in surf),
                           sum(e[5] for e in surf), brk_overall)
        return hold, brk


class WTAPointServeState(PointServeState):
    """Point-level serve stats with WTA tour priors."""

    def rates(self, player_id, surface):
        """{stat: shrunk rate} for one player on a surface."""
        entry = self._players.get(player_id)
        out = {}
        for stat in _POINT_STATS:
            if entry is None:
                prior = WTA_POINT_SERVE_PRIOR[stat]
                if surface is not None:
                    prior = WTA_POINT_SERVE_SURFACE_PRIOR.get(
                        surface, {}).get(stat, prior)
                out[stat] = prior
                continue
            overall = self._shrunk(entry["overall"], stat,
                                   WTA_POINT_SERVE_PRIOR[stat])
            if surface is None:
                out[stat] = overall
                continue
            surf = entry["by_surface"].get(surface)
            if surf is None:
                out[stat] = overall
                continue
            prior = overall
            out[stat] = self._shrunk(surf, stat, prior)
        return out


class WTAClutchState(ClutchState):
    """Clutch stats with the WTA comeback prior (0.1691, not 0.1923)."""

    def diffs(self, player_a, player_b):
        """(tiebreak, deciding-set, comeback) A-minus-B diffs."""
        return (
            self._rate(player_a, "tb", CLUTCH_TB_SHRINK_K, 0.5)
            - self._rate(player_b, "tb", CLUTCH_TB_SHRINK_K, 0.5),
            self._rate(player_a, "dec", CLUTCH_DECSET_SHRINK_K, 0.5)
            - self._rate(player_b, "dec", CLUTCH_DECSET_SHRINK_K, 0.5),
            self._rate(player_a, "come", CLUTCH_COMEBACK_SHRINK_K,
                       WTA_COMEBACK_PRIOR)
            - self._rate(player_b, "come", CLUTCH_COMEBACK_SHRINK_K,
                         WTA_COMEBACK_PRIOR),
        )
