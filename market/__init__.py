"""Market brain: decides what video to make next from free evidence and the channel's own results.

Submodules (import them directly, e.g. ``from market.quota import Ledger``):
quota (YouTube unit and dollar ledger, Pacific day), scan (YouTube gap scores), feeds (Wikipedia
feeds), score (pure scoring), own (own-channel learning), brief (the long-video brief for the plan),
brain (MarketBrain, MarketTicker).
"""

__all__ = ['quota', 'scan', 'feeds', 'score', 'own', 'brief', 'brain']
