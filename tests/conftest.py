"""Shared pytest configuration."""

import gc

import jax
import pytest


@pytest.fixture(autouse=True, scope='module')
def _clear_jax_caches():
    """Drop JAX's compiled functions after each test module.

    JAX keeps what it compiles for a function as long as the function
    exists. Without this the memory of a test process grows through the
    whole suite, which runs the parallel workers out of memory.
    """
    yield
    jax.clear_caches()
    gc.collect()
