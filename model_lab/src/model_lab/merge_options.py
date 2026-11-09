"""Dependency-free validation of the integration experiment's settings."""
import math

METHODS = ('direct', 'cat', 'ties', 'svd', 'ties_svd')


def merge_options(method, weights, density, svd_rank=None):
    if method not in METHODS:
        raise ValueError('Unknown integration method')
    if len(weights) != 2 or any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) for w in weights):
        raise ValueError('Exactly two finite weights required')
    if isinstance(density, bool) or not isinstance(density, (int, float)) or not 0 < density <= 1:
        raise ValueError('Density must be in (0, 1]')
    if svd_rank is not None and (type(svd_rank) is not int or svd_rank < 1):
        raise ValueError('SVD rank must be a positive integer')
    is_svd = method in {'svd', 'ties_svd'}
    if svd_rank is not None and not is_svd:
        raise ValueError('SVD rank is only valid for SVD methods')
    options = {'combination_type': method}
    if method in {'ties', 'ties_svd'}:
        options['density'] = density
    if is_svd:
        options.update(svd_rank=svd_rank, svd_full_matrices=False)
    return options
