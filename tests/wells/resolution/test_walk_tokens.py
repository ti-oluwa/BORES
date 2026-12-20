"""A derivative kernel is told which walk to take by the type of a token, and numba caches by it."""

import pickle

import pytest

from bores.wells.resolution.derivatives import WALK_TOKENS


class TestWalkTokens:
    def test_every_walk_has_a_token_of_its_own_type(self) -> None:
        classes = {type(token) for token in WALK_TOKENS.values()}
        assert len(classes) == len(WALK_TOKENS) == 11

    @pytest.mark.parametrize("code", sorted(WALK_TOKENS))
    def test_a_token_type_is_found_again_by_name(self, code: int) -> None:
        # Numba pickles the token's type into its cache index, so a class that cannot be found
        # by name again makes every new process miss the cache and recompile the kernel
        token_class = type(WALK_TOKENS[code])
        assert pickle.loads(pickle.dumps(token_class)) is token_class
