"""Layer 4: API keys, tiers, quotas and rate limits.

Imports only from the foundation layer.
"""

from perceptos.access.guard import AccessContext, requires_access
from perceptos.access.keys import ApiKeyValidator, HashedApiKeyValidator, InMemoryApiKeyValidator
from perceptos.access.policy import Policy
from perceptos.access.principal import AnonymousPrincipal, Principal
from perceptos.access.quota import (
    InMemoryQuotaStore,
    QuotaManager,
    QuotaStore,
    UsageReport,
    WindowUsage,
)
from perceptos.access.ratelimit import RateLimiter, RedisRateLimiter, TokenBucketLimiter
from perceptos.access.stores import RedisQuotaStore, SQLiteQuotaStore, redis_backends
from perceptos.access.tiers import Tier

__all__ = [
    "AccessContext",
    "AnonymousPrincipal",
    "ApiKeyValidator",
    "HashedApiKeyValidator",
    "InMemoryApiKeyValidator",
    "InMemoryQuotaStore",
    "Policy",
    "Principal",
    "QuotaManager",
    "QuotaStore",
    "RateLimiter",
    "RedisQuotaStore",
    "RedisRateLimiter",
    "SQLiteQuotaStore",
    "Tier",
    "TokenBucketLimiter",
    "UsageReport",
    "WindowUsage",
    "redis_backends",
    "requires_access",
]
