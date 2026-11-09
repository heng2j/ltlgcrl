"""Fixed-size on-device summaries for host logging at update boundaries."""

import jax
import jax.numpy as jnp


def summarize_histogram(values: jax.Array, bins: int = 32) -> dict[str, jax.Array]:
    """Summarize finite values without transferring the original tensor to host.

    ``bins`` is construction-time structure. Nonfinite inputs are counted but
    excluded from moments/buckets; the writer exposes their count explicitly.
    An empty/all-nonfinite input has count zero and is not a histogram event.
    All outputs have fixed shape under jit/vmap/scan. No random draws are made.
    """
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    data = jax.lax.stop_gradient(jnp.asarray(values, dtype=jnp.float32).reshape(-1))
    finite = jnp.isfinite(data)
    count = finite.sum()
    safe = jnp.where(finite, data, 0.0)
    minimum = jnp.where(
        count > 0, jnp.min(jnp.where(finite, data, jnp.inf), initial=jnp.inf), 0.0
    )
    maximum = jnp.where(
        count > 0, jnp.max(jnp.where(finite, data, -jnp.inf), initial=-jnp.inf), 0.0
    )
    constant = maximum == minimum
    lower = jnp.where(constant, minimum - 0.5, minimum)
    upper = jnp.where(constant, maximum + 0.5, maximum)
    edges = jnp.linspace(lower, upper, bins + 1)
    counts, _ = jnp.histogram(safe, edges, weights=finite.astype(jnp.float32))
    return {
        "limits": edges[1:],
        "counts": counts,
        "min": minimum,
        "max": maximum,
        "count": count,
        "finite_count": count,
        "total_count": jnp.asarray(data.size),
        "sum": safe.sum(),
        "sum_squares": jnp.square(safe).sum(),
    }
