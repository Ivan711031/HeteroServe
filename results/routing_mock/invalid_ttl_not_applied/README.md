# Invalid: the cache TTL was not applied (first run, 2026-11-24)

These three runs set `RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S` through the `runtime_env.env_vars` of the Ingress deployment.
The constant inside the replica picked up the configured value, but the `ReplicaQueueLengthCache` that the router actually uses is a separate copy of the module, and its TTL was still the default 10 seconds (checked with gc inside the Ingress).
So R8_T0 and R8_T10 both actually ran with T = 10 seconds (real time) = 40 seconds (model time), not the configured values. The P99 of R1_T10 is unaffected (with a single router, the effective value in the cache is always accurate), but its configuration was wrong all the same.

This was found while digging further after V1 failed for R8_T0. Fix: set the environment variable before `ray.init`, and add "the router cache TTL of every Ingress equals the configured value" to the validity conditions.
Kept only as a record; not used for verdicts.
