"""Tests for `bores.simulation.ensemble.results.identity`."""

import datetime
import decimal
import fractions
import functools
import json
import typing
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.simulation.ensemble.members import DeckMember, Member
from bores.simulation.ensemble.results.identity import (
    Digester,
    describe_source,
    describe_source_alternatives,
    dump_parameters,
    is_opaque,
    make_plain,
)
from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.options.disabled import DisabledComponents
from bores.types import Number, UnitSystem


@attrs.define
class Caching:
    value: Number
    total: Number = attrs.field(init=False, default=0)


def build(*, days: Number = 1.0) -> None: ...


class TestDumpParameters:
    """Different parameters give different text, and equal ones the same after a round trip."""

    PAIRS: typing.ClassVar[list[tuple[typing.Any, typing.Any]]] = [
        (datetime.date(2020, 1, 1), datetime.date(2030, 1, 1)),
        (datetime.datetime(2020, 1, 1, 1), datetime.datetime(2020, 1, 1, 2)),
        (datetime.timedelta(days=1), datetime.timedelta(days=2)),
        ({1, 2}, {3}),
        ({"b", "a", "c"}, {"a", "b"}),
        (decimal.Decimal("0.1"), decimal.Decimal("0.10")),
        (fractions.Fraction(1, 3), fractions.Fraction(2, 3)),
        ({2: 1, 10: 1}, {2: 1, 11: 1}),
        ({(1, 2): "a"}, {(1, 3): "a"}),
        (np.arange(3), np.arange(4)),
        (UnitSystem.FIELD, UnitSystem.METRIC),
        ([fractions.Fraction(1, 3), {"x": {1}}], [fractions.Fraction(1, 3), {"x": {2}}]),
        (1 + 2j, 1 + 3j),
    ]

    @pytest.mark.parametrize(("value", "other"), PAIRS, ids=lambda value: type(value).__name__)
    def test_what_json_cannot_hold_is_told_apart_and_read_back_as_equal(
        self, value: typing.Any, other: typing.Any
    ) -> None:
        text = dump_parameters({"x": value})
        assert text != dump_parameters({"x": other})
        stored = json.loads(json.dumps(make_plain({"x": value})))
        assert dump_parameters(stored) == text
        assert not is_opaque(text)

    def test_a_function_made_in_another_cannot_be_told_from_its_like(self) -> None:
        assert is_opaque(dump_parameters({"f": [lambda: 1]}))
        assert not is_opaque(dump_parameters({"f": build}))


class TestDigester:
    def test_the_order_of_mappings_and_what_is_cached_do_not_count(self) -> None:
        used = Caching(value=1)
        used.total = 5
        first, _ = Digester().compute({"a": Caching(value=1), "b": {3, 1}})
        second, _ = Digester().compute({"b": {1, 3}, "a": used})
        assert first == second

    def test_the_type_and_shape_of_an_array_count(self) -> None:
        zeros = [np.zeros(4), np.zeros((2, 2)), np.zeros(4, dtype=np.float32)]
        assert len({Digester().compute(array)[0] for array in zeros}) == 3

    def test_a_value_that_holds_itself_has_a_digest(self) -> None:
        loop: list[typing.Any] = [1]
        loop.append(loop)
        assert Digester().compute(loop)[1]


class TestDescribeSource:
    @staticmethod
    def describe(case: typing.Any) -> str:
        return describe_source(member=Member(id="a", case=case), digester=Digester())

    @pytest.mark.parametrize(
        ("source", "other"),
        [
            (build, Digester),
            (functools.partial(build, days=1.0), functools.partial(build, days=2.0)),
            (DeckMember(deck="METRIC\n/\n"), DeckMember(deck="FIELD\n/\n")),
            (DeckMember(deck="a.DATA"), DeckMember(deck="a.DATA", strict=True)),
            (DeckMember(deck="a.DATA"), DeckMember(deck="a.DATA", include_root="/data")),
        ],
        ids=["function", "partial", "deck text", "deck setting", "include root"],
    )
    def test_another_source_has_another_text(self, source: typing.Any, other: typing.Any) -> None:
        text = self.describe(source)
        assert text == self.describe(source) != self.describe(other)
        assert not is_opaque(text)

    def test_a_member_without_an_include_root_is_described_as_it_was_before_there_was_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        described: list[typing.Any] = []
        real_compute = Digester.compute

        def compute(self: Digester, value: typing.Any) -> tuple[str, bool]:
            described.append(value)
            return real_compute(self, value)

        monkeypatch.setattr(Digester, "compute", compute)
        self.describe(DeckMember(deck="a.DATA", strict=True))
        assert described == [{"strict": True}]

    @pytest.mark.parametrize(
        "source",
        [lambda: None, DeckMember(deck="a.DATA", changes={"title": lambda title: title})],
        ids=["function", "change"],
    )
    def test_a_local_function_is_marked(self, source: typing.Any) -> None:
        assert is_opaque(self.describe(source))


class TestDescribeSourceAlternatives:
    @staticmethod
    def describe(deck: typing.Any, directory: Path) -> list[str]:
        return describe_source_alternatives(
            member=Member(id="a", case=DeckMember(deck=deck)),
            digester=Digester(),
            directory=directory,
        )

    def test_a_deck_file_is_described_by_its_relative_path_and_its_content(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "x.DATA").write_text("METRIC\n")
        by_path, by_content = self.describe(str(tmp_path / "x.DATA"), tmp_path / "results")
        assert "../x.DATA" in by_path
        assert "7 bytes" in by_content

    @pytest.mark.parametrize("deck", ["METRIC\n/\n", "missing.DATA"], ids=["text", "no file"])
    def test_a_deck_that_is_no_readable_file_has_no_content_text(
        self, deck: str, tmp_path: Path
    ) -> None:
        texts = self.describe(deck, tmp_path)
        assert not any("bytes" in text for text in texts)


class TestDisabledPartsInADigest:
    """A run spec that disables nothing has the digest it had before it could disable anything."""

    def test_an_empty_set_is_left_out_of_the_digest_and_a_set_is_not(self) -> None:
        empty = RunSpec()
        assert Digester().compute(empty) == Digester().compute(
            RunSpec(disabled=DisabledComponents())
        )
        disabled = RunSpec(disabled=DisabledComponents(wells="INJ"))
        assert Digester().compute(disabled) != Digester().compute(empty)
        assert Digester().compute(disabled) != Digester().compute(
            RunSpec(disabled=DisabledComponents(wells="PROD"))
        )

    def test_the_digest_of_the_fields_is_that_of_the_class_without_the_field(self) -> None:
        field = next(f for f in attrs.fields(RunSpec) if f.name == "disabled")
        assert Digester._is_unchanged_default(RunSpec(), field)
        assert not Digester._is_unchanged_default(
            RunSpec(disabled=DisabledComponents(aquifers=True)), field
        )
