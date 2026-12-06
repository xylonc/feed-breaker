# feed-breaker

A circuit breaker for partner transaction feeds. It tells a broken partner feed
apart from merchants actually having a bad day, and freezes automated credit
decisions instead of acting on bad data.

**Status:** work in progress.

## Design in one paragraph
Each merchant is compared with its own normal (median of the last 8 same weekdays).
If a large share of one partner's merchants go quiet at the same moment, the likely
cause is the partner's feed, not the businesses. The partner is frozen: its data is
quarantined, scores hold at their last trusted value, and automated credit actions
pause. Freezing is automatic; unfreezing needs a human.