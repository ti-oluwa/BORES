# numerics/

Numerical building blocks shared by the compiled parts of BORES. Tests: `tests/numerics/`, marker `numerics`, `make test-numerics`.

- `elementwise.py`: the `@elementwise` decorator and `Elementwise(DUFunc)`. Write a scalar numba function once and call it on numbers (dispatch through the DUFunc, returns `np.float64`) or on arrays of any shape (dtype promotion, optional `target="parallel"`). Checks (`positive`, `non_negative`, `bounds`, `validators`) are planned once when the function is defined (`ArgumentCheck`, `Limit`, `build_argument_checks`), reject NaN in a checked argument, and are skipped by `unchecked()` or `validate=False`. The parallel and float32 loops compile lazily under a lock and fall back with one warning. Also `resolve_result_dtype`. Used by `correlations/` only; imported as `from bores.numerics.elementwise import elementwise`.
