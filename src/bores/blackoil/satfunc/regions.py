import logging
import typing

from typing_extensions import Self

from bores.blackoil.satfunc.capillary_pressure.tables import (
    CapillaryPressureTable,
    ThreePhaseCapillaryPressureTable,
    TwoPhaseCapillaryPressureTable,
)
from bores.blackoil.satfunc.curves import DEFAULT_CURVE_INTERPOLATION, CurveInterpolation
from bores.blackoil.satfunc.hysteresis import (
    HysteresisOptions,
    as_hysteresis_tables,
    get_hysteresis_roles,
)
from bores.blackoil.satfunc.relperm.mixing_rules import MixingRule, get_mixing_rule
from bores.blackoil.satfunc.relperm.tables import (
    MinimumRelPerm,
    RelativePermeabilityTable,
    ThreePhaseRelPermTable,
    TwoPhaseRelPermTable,
    detect_saturation_systems,
)
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.deck.file import DeckFile
from bores.deck.phases import DeckPhases, declares_phases, read_deck_phases
from bores.errors import NotSupportedError, ValidationError
from bores.reservoir.regions import RegionGroups
from bores.types import Boolean, Integer, Number, RelPermHysteresisModel, Spacing, UnitSystem
from bores.units import UnitConversionTable, resolve_unit_conversion_table
from bores.validation import ValidationReport, validator

logger = logging.getLogger(__name__)

STONE_RULE_KEYWORDS: dict[str, str] = {
    "STONE1": "stone_I_rule",
    "STONE2": "stone_II_rule",
    "STONE": "stone_II_rule",
}
"""The `RUNSPEC` keywords that choose the three-phase oil model, and the mixing rule each selects."""


def deck_mixing_rule_name(deck_file: DeckFile) -> str | None:
    """
    Returns the mixing rule the deck's `STONE1`, `STONE2` or `STONE` keyword selects.

    :param deck_file: The deck to read.
    :returns: The registered rule name, or `None` if the deck has none of the keywords.
    :raises ValidationError: If the deck asks for Stone's first and second model together.
    """
    found = {
        keyword: rule for keyword, rule in STONE_RULE_KEYWORDS.items() if deck_file.has(keyword)
    }
    if len(set(found.values())) > 1:
        raise ValidationError(
            f"The deck asks for two three-phase oil models at once ({', '.join(found)}). "
            "Keep one of `STONE1` and `STONE2`."
        )
    return next(iter(found.values()), None)


def deck_stone_exponents(deck_file: DeckFile) -> list[Number]:
    """
    Returns the exponent of Stone's first model the deck's `STONE1EX` gives each saturation region.

    :param deck_file: The deck to read.
    :returns: One exponent per record of the keyword, in region order, empty if the deck has none.
        A region after the last record, or one whose record is defaulted, has 1.
    """
    tables = deck_file.get("STONE1EX") or []
    return [float(table[0]["exponent"]) if table else 1.0 for table in tables]


__all__ = ["SATFUNC_KEYWORDS", "SatFunc"]

SATFUNC_KEYWORDS = ("SWOF", "SGOF", "SWFN", "SGFN", "SGWFN")
"""The deck keywords that define saturation functions. A deck needs at least one to load a `SatFunc`."""


class SatFunc:
    """
    Multi-region saturation-function tables keyed by 1-based `SATNUM` region index.

    Supports multiple saturation function regions via the `SATNUM`
    keyword - each cell is assigned a region index and its relative
    permeability and capillary pressure are evaluated from the corresponding
    `SatFuncTables` instance.

    Use `region(satnum)` to retrieve the tables for a given region, and
    `from_deck` to construct from a deck.

    When `hysteresis` is set, the list of tables serves both curves: `SATNUM` selects a cell's
    drainage tables and `IMBNUM` its imbibition tables from the same numbered list, and `resolve`
    pairs them into the tables the cell is evaluated with.
    """

    __slots__ = ("_pairs", "hysteresis", "tables", "unit_system")

    def __init__(
        self,
        tables: dict[Integer, SatFuncTables],
        *,
        unit_system: UnitSystem | None = None,
        hysteresis: HysteresisOptions | None = None,
    ) -> None:
        """
        Builds a `SatFunc` from a pre-built regional tables dict.

        :param tables: Mapping from 1-based SATNUM index to `SatFuncTables`.
        :param unit_system: Expected unit system for all tables. If omitted,
            it is inferred from the first table and every other table is
            required to match it.
        :param hysteresis: How hysteresis is modelled, or `None` for none. When set, a cell's
            tables are the pair of its `SATNUM` drainage tables and its `IMBNUM` imbibition tables.
        :raises ValidationError: If *tables* is empty, or if any table's
            unit system does not match *unit_system* (explicit or inferred).
        """
        if not tables:
            raise ValidationError("`tables` must contain at least one entry.")

        expected_unit_system = unit_system or next(iter(tables.values())).unit_system
        mismatched = {
            satnum: table.unit_system
            for satnum, table in tables.items()
            if table.unit_system != expected_unit_system
        }
        if mismatched:
            raise ValidationError(
                f"All tables must share `{expected_unit_system.value!r}` as "
                f"`{self.__class__.__name__}.unit_system`; mismatches "
                f"(satnum -> unit_system): "
                f"{ {k: v.value for k, v in mismatched.items()} }."
            )

        self.tables = tables
        self.unit_system = expected_unit_system
        self.hysteresis = hysteresis
        self._pairs: dict[tuple[Integer, Integer], SatFuncTables] = {}

    @property
    def n_regions(self) -> int:
        """Returns the number of saturation function regions."""
        return len(self.tables)

    def validate_region_groups(self, region_groups: RegionGroups) -> None:
        """
        Checks that every region number the cells use has a table.

        `SATNUM` and `IMBNUM` both pick from the same table list, so each must lie in
        `1..n_regions`. Doing this once when the run is set up reports a bad region number
        with its group, instead of as a `KeyError` from deep inside a timestep. An imbibition
        region of `0` means imbibition regions are not in use and is not checked.

        :param region_groups: Cells grouped by region, from `Regions.group_saturation_cells`.
        :raises ValidationError: If a saturation or imbibition region has no table.
        """
        missing_saturation = sorted({
            region for region in region_groups.saturation_regions if region not in self.tables
        })
        missing_imbibition = sorted({
            region
            for region in region_groups.imbibition_regions
            if region != 0 and region not in self.tables
        })
        if self.hysteresis is not None and 0 in region_groups.imbibition_regions:
            raise ValidationError(
                "Hysteresis is on, so every cell needs an imbibition region (`IMBNUM`) to pick its "
                "imbibition tables, and some have none. Define `IMBNUM`, and group the cells with "
                "`Regions.group_saturation_cells(use_imbibition_region=True)`."
            )
        if missing_saturation or missing_imbibition:
            raise ValidationError(
                f"Region numbers without a saturation function table (available: "
                f"{sorted(self.tables)}): `SATNUM` {missing_saturation or 'none'}, "
                f"`IMBNUM` {missing_imbibition or 'none'}."
            )

    def region(self, satnum: Integer) -> SatFuncTables:
        """
        Returns the `SatFuncTables` for a given 1-based region index.

        :param satnum: 1-based `SATNUM` region index.
        :returns: `SatFuncTables` for that region.
        :raises KeyError: If the region index does not exist.
        """
        tables = self.tables.get(satnum)
        if tables is None:
            available = sorted(self.tables.keys())
            raise KeyError(
                f"Saturation function region {satnum} not found. Available regions: {available}."
            )
        return tables

    def resolve(self, saturation_region: Integer, imbibition_region: Integer = 0) -> SatFuncTables:
        """
        Returns the tables a cell with these regions is evaluated with.

        Without hysteresis they are the drainage tables of `saturation_region`. With it they are
        those paired with the imbibition tables of `imbibition_region`, built the first time a pair
        is asked for and reused after, so a run assembles each pair once.

        :param saturation_region: 1-based `SATNUM` of the cell.
        :param imbibition_region: 1-based `IMBNUM` of the cell. Ignored without hysteresis.
        :returns: The cell's saturation function tables.
        :raises ValidationError: If hysteresis is on and `imbibition_region` is not a region.
        :raises KeyError: If a region does not exist.
        """
        drainage = self.region(saturation_region)
        if self.hysteresis is None:
            return drainage
        if imbibition_region < 1:
            raise ValidationError(
                "Hysteresis is on, so an imbibition region (`IMBNUM`) of at least 1 is needed to "
                f"pick the imbibition tables of `SATNUM` {saturation_region}."
            )

        pair = (saturation_region, imbibition_region)
        tables = self._pairs.get(pair)
        if tables is None:
            tables = as_hysteresis_tables(
                drainage=drainage,
                imbibition=self.region(imbibition_region),
                options=self.hysteresis,
            )
            self._pairs[pair] = tables
        return tables

    def get_hysteresis_roles(self) -> tuple[Boolean, Boolean]:
        """
        Gets the direction each phase imbibes in, which the saturation history tracker takes.

        Read from the tables, which all have to agree, since one tracker serves the whole run.
        The wetting phase `EHYSTR` names is only checked against them, with a warning when it
        differs.

        :returns: `(water_imbibition_when_increasing, gas_imbibition_when_increasing)`.
        :raises ValidationError: If the regions disagree on which phase is wetting.
        """
        roles = {
            get_hysteresis_roles(tables.relative_permeability) for tables in self.tables.values()
        }
        if len(roles) != 1:
            raise ValidationError(
                "The saturation function regions disagree on which phase is wetting, but one "
                "saturation history serves every region."
            )

        water_increasing, gas_increasing = roles.pop()
        options = self.hysteresis
        if options is not None and (
            options.water_imbibition_when_increasing != water_increasing
            or options.gas_imbibition_when_increasing != gas_increasing
        ):
            logger.warning(
                "`EHYSTR` names %s as the wetting phase, but the saturation tables say water is "
                "%swetting and gas is %swetting. The tables are followed.",
                options.wetting_phase,
                "" if water_increasing else "non-",
                "" if gas_increasing else "non-",
            )
        return water_increasing, gas_increasing

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Validates every region's saturation function tables.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for number, tables in sorted(self.tables.items()):
            with report.scope(label=f"saturation region {number}"):
                tables.validate(report=report)

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `SatFunc` with capillary pressure in every
        region rescaled to *target*.

        Relative permeability is dimensionless and is unaffected.

        :param target: Target `UnitSystem`.
        :returns: New `SatFunc` in *target* units.
        """
        table = resolve_unit_conversion_table(table)
        return self.__class__(
            tables={
                satnum: tables.convert(target, table=table)
                for satnum, tables in self.tables.items()
            },
            hysteresis=self.hysteresis,
        )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        mixing_rule: MixingRule | str | None = None,
        keyword_family: typing.Literal["first", "second", "auto"] = "auto",
        number_of_base_points: int = 200,
        number_of_endpoint_extra_points: int = 30,
        spacing: Spacing = "cosine",
        curve_interpolation: CurveInterpolation = DEFAULT_CURVE_INTERPOLATION,
        minimum_wetting_relperm: MinimumRelPerm = None,
        minimum_non_wetting_relperm: MinimumRelPerm = None,
        include_capillary_pressure: Boolean = True,
        allow_two_phase: Boolean = False,
        phases: DeckPhases | None = None,
        relperm_model: RelPermHysteresisModel | None = None,
    ) -> Self:
        """
        Builds all saturation function regions from a parsed `DeckFile`.

        Detects which saturation-function keyword family is present
        (`SWOF`/`SGOF` or `SWFN`/`SGFN` + `SOF2`/`SOF3`) and builds one
        `SatFuncTables` per `SATNUM` region, each combining a `ThreePhaseRelPermTable`
        and (when available) a `ThreePhaseCapillaryPressureTable`.

        The number of regions is inferred from the longest region list across
        the relevant keywords (`SWOF`/`SWFN` for oil-water, `SGOF`/`SGFN` for
        gas-oil).

        :param deck_file: Parsed `DeckFile` containing PROPS-section keywords.
        :param mixing_rule: Three-phase oil mixing rule (name or callable),
            applied to every region's relative permeability table. By default the rule the deck's
            `STONE1` (`stone_I_rule`) or `STONE2`/`STONE` (`stone_II_rule`) selects, else
            `eclipse_rule`, the default oil model for decks, or `baker_linear_rule`, with a warning,
            when the deck has a hysteresis model other than Carlson's, whose tables cannot read
            the oil curves at the oil saturation yet.
            A given rule overrides the deck's, and that is logged. The exponent of Stone's first
            model (`STONE1EX`, one per region, 1 where not given) goes with `stone_I_rule`,
            whichever way that is chosen, and is ignored, with a warning, by any other rule.
        :param keyword_family: `"first"`, `"second"`, or `"auto"` (default).
        :param number_of_base_points: Passed to relperm PCHIP grid scaling.
        :param number_of_endpoint_extra_points: Passed to relperm/capillay pressure PCHIP endpoint
            enrichment.
        :param spacing: Grid spacing mode for PCHIP scaling.
        :param curve_interpolation: How every region's relative permeability and capillary
            pressure curves are interpolated between the table's points, `"linear"` for the
            straight segments of the table or `"smooth"` for a monotone cubic through them.
        :param minimum_wetting_relperm: Min-value sentinel for wetting phase kr in
            every region's relperm sub-tables.
        :param minimum_non_wetting_relperm: Min-value sentinel for non-wetting phase
            kr in every region's relperm sub-tables.
        :param include_capillary_pressure: When `True` (default), also build
            the capillary pressure table for each region. When `False`, skip
            capillary pressure entirely (useful for runs that ignore Pc).
        :param allow_two_phase: When `True`, a region whose deck defines only one of the two
            systems (oil-water or gas-oil) gets a two-phase table for the system it has, instead
            of an error. The phase that is absent has zero relative permeability and capillary
            pressure. Regions that define both systems are unaffected. False by default, so a
            deck with a missing system is reported rather than silently reduced to two phases.
        :param phases: The phases the deck models. When omitted they are read from the deck's
            `RUNSPEC` keywords, if it declares any. A deck with exactly two phases gets the
            matching two-phase tables without `allow_two_phase`: oil-water, oil-gas, or gas-water
            (`SGWFN`, `SWFN` with `SGFN`, or `SGOF` for a CO2 storage deck whose oil slot holds
            brine). A deck that declares no phase keeps the keyword-based detection.
        :param relperm_model: Hysteresis model to use instead of the one `EHYSTR` item 2 selects,
            which is how `KILLOUGH_BLENDED` is chosen for a deck. Only read when `SATOPTS` lists
            `HYSTER`.
        :returns: `SatFunc` keyed by 1-based `SATNUM` index. When `SATOPTS` lists `HYSTER` it
            also carries the hysteresis options, and the same list of tables serves as imbibition
            tables for the cells' `IMBNUM`.
        :raises ValidationError: If no recognised saturation-function keywords
            are found.
        """
        hysteresis = HysteresisOptions.from_deck(deck_file, relperm_model=relperm_model)
        deck_rule = deck_mixing_rule_name(deck_file)
        if mixing_rule is not None and deck_rule is not None:
            logger.info(
                "The deck's three-phase oil model `%s` is overridden by the given mixing rule.",
                deck_rule,
            )
        if mixing_rule is None:
            # The deck's own choice, else the default oil model for decks, which of the tables
            # with hysteresis only Carlson's can read so far
            mixing_rule = deck_rule
            if mixing_rule is None:
                mixing_rule = "eclipse_rule"
                if (
                    hysteresis is not None
                    and hysteresis.relperm_model is not RelPermHysteresisModel.CARLSON
                ):
                    mixing_rule = "baker_linear_rule"
                    logger.warning(
                        "The deck asks for no three-phase oil model, and the `%s` hysteresis "
                        "tables cannot read the default one (`eclipse_rule`) yet, so "
                        "`baker_linear_rule` is used. Oil relative permeability is higher with "
                        "it where gas and mobile water are together.",
                        hysteresis.relperm_model.name,
                    )

        stone_exponents = deck_stone_exponents(deck_file)
        if any(exponent != 1.0 for exponent in stone_exponents):
            rule = get_mixing_rule(mixing_rule) if isinstance(mixing_rule, str) else mixing_rule
            if not getattr(rule, "takes_exponent", False):
                logger.warning(
                    "`STONE1EX` is ignored: the three-phase oil model `%s` takes no exponent.",
                    rule,
                )
                stone_exponents = []
            elif hysteresis is not None:
                raise NotSupportedError(
                    "`STONE1EX` is not supported with hysteresis yet: the hysteresis tables read "
                    "Stone's first model without an exponent."
                )

        if not deck_file.has_any(*SATFUNC_KEYWORDS):
            raise ValidationError(
                "No recognised saturation-function keywords found in the `DeckFile`. "
                "Expected one of: `SWOF`, `SGOF` (first family) or `SWFN`, `SGFN`, `SGWFN` "
                "(second family)."
            )

        if phases is None and declares_phases(deck_file):
            phases = read_deck_phases(deck_file)

        def get_region_count(keyword: str) -> int:
            all_regions = deck_file.get_shared(keyword)
            return len(all_regions) if all_regions is not None else 0

        n_regions = max(
            get_region_count("SWOF"),
            get_region_count("SGOF"),
            get_region_count("SWFN"),
            get_region_count("SGFN"),
            get_region_count("SGWFN"),
        )
        if n_regions == 0:
            raise ValidationError(
                "No recognised saturation-function keywords found in the `DeckFile`. "
                "Expected one of: `SWOF`, `SGOF` (first family) or `SWFN`, `SGFN`, `SGWFN` "
                "(second family)."
            )

        tables: dict[Integer, SatFuncTables] = {}
        for region_index in range(n_regions):
            satnum = region_index + 1  # 1-based

            systems = detect_saturation_systems(deck_file, satnum, keyword_family)
            two_phase_system: typing.Literal["oil_water", "gas_oil", "gas_water"] | None = None
            two_phase_family: typing.Literal["first", "second"] = systems.family
            aqueous_slot: typing.Literal["oil", "water"] = "water"
            declared_by_phases = False
            if phases is not None:
                if phases.is_single_phase:
                    raise NotSupportedError(
                        "Saturation functions for a single-phase (water only) model are not "
                        "supported yet."
                    )
                elif phases.is_gas_water:
                    two_phase_system = "gas_water"
                    aqueous_slot = phases.aqueous_slot
                    two_phase_family = "first" if aqueous_slot == "oil" else "second"
                elif phases.phase_count == 2:
                    two_phase_system = "oil_water" if phases.water else "gas_oil"
                declared_by_phases = two_phase_system is not None

            if two_phase_system is None:
                if allow_two_phase and systems.oil_water != systems.gas_oil:
                    two_phase_system = "oil_water" if systems.oil_water else "gas_oil"
                elif allow_two_phase and not (systems.oil_water or systems.gas_oil):
                    raise ValidationError(
                        f"`SATNUM` {satnum} defines neither an oil-water nor a gas-oil system "
                        f"(keyword family {systems.family!r}; the deck has "
                        f"{', '.join(systems.keywords_present) or 'no saturation keywords'})."
                    )
                elif (
                    phases is None
                    and systems.gas_water
                    and not (systems.oil_water or systems.gas_oil)
                ):
                    two_phase_system = "gas_water"
                    two_phase_family = "second"

            relative_permeability: RelativePermeabilityTable
            capillary_pressure: CapillaryPressureTable | None = None
            if two_phase_system is not None:
                if declared_by_phases:
                    logger.debug(
                        "`SATNUM` %d: building a %s two-phase table.",
                        satnum,
                        two_phase_system.replace("_", "-"),
                    )
                else:
                    logger.warning(
                        "`SATNUM` %d defines only the %s system; building a two-phase table.",
                        satnum,
                        two_phase_system.replace("_", "-"),
                    )

                relative_permeability = TwoPhaseRelPermTable.from_deck(
                    deck_file=deck_file,
                    satnum=satnum,
                    system=two_phase_system,
                    keyword_family=two_phase_family,
                    aqueous_slot=aqueous_slot,
                    number_of_base_points=number_of_base_points,
                    number_of_endpoint_extra_points=number_of_endpoint_extra_points,
                    spacing=spacing,
                    curve_interpolation=curve_interpolation,
                    minimum_wetting_relperm=minimum_wetting_relperm,
                    minimum_non_wetting_relperm=minimum_non_wetting_relperm,
                )
                if include_capillary_pressure:
                    capillary_pressure = TwoPhaseCapillaryPressureTable.from_deck(
                        deck_file=deck_file,
                        satnum=satnum,
                        system=two_phase_system,
                        keyword_family=two_phase_family,
                        aqueous_slot=aqueous_slot,
                        number_of_base_points=number_of_base_points,
                        number_of_endpoint_extra_points=number_of_endpoint_extra_points,
                        spacing=spacing,
                        curve_interpolation=curve_interpolation,
                    )
            else:
                relative_permeability = ThreePhaseRelPermTable.from_deck(
                    deck_file=deck_file,
                    satnum=satnum,
                    mixing_rule=mixing_rule,
                    stone_exponent=(
                        stone_exponents[region_index]
                        if region_index < len(stone_exponents)
                        else 1.0
                    ),
                    keyword_family=keyword_family,
                    number_of_base_points=number_of_base_points,
                    number_of_endpoint_extra_points=number_of_endpoint_extra_points,
                    spacing=spacing,
                    curve_interpolation=curve_interpolation,
                    minimum_wetting_relperm=minimum_wetting_relperm,
                    minimum_non_wetting_relperm=minimum_non_wetting_relperm,
                )
                if include_capillary_pressure:
                    capillary_pressure = ThreePhaseCapillaryPressureTable.from_deck(
                        deck_file=deck_file,
                        satnum=satnum,
                        keyword_family=keyword_family,
                        number_of_base_points=number_of_base_points,
                        number_of_endpoint_extra_points=number_of_endpoint_extra_points,
                        spacing=spacing,
                        curve_interpolation=curve_interpolation,
                    )

            tables[satnum] = SatFuncTables(
                relative_permeability=relative_permeability,
                capillary_pressure=capillary_pressure,
            )
            logger.debug(
                "Built rock-fluid tables for `SATNUM` region %d (capillary_pressure=%s)",
                satnum,
                include_capillary_pressure,
            )
        return cls(tables=tables, hysteresis=hysteresis)

    def __getitem__(self, key: Integer) -> SatFuncTables:
        return self.region(key)

    def __iter__(self) -> typing.Iterator[Integer]:
        return iter(self.tables)

    def __len__(self) -> int:
        return len(self.tables)

    def __contains__(self, key: object) -> bool:
        return key in self.tables
