"""The names of the files of a case: one base name, and an extension for each kind of file."""

import enum
import re
import unicodedata
from pathlib import Path

import attrs
from typing_extensions import Self

from bores.errors import ValidationError
from bores.files.names import to_path
from bores.files.safety import check_name
from bores.types import Boolean, Integer, PathOrStr

__all__ = ["CaseFiles", "OutputFile", "SeparateFile", "to_file_text"]

STEP_DIGITS: Integer = 4
"""How many digits the number of a separate file has in its extension."""


def to_file_text(text: str, *, formatted: Boolean = False) -> str:
    """
    Gives a name as the files can hold it: printable ASCII only. A letter with a mark (`Ñ`)
    becomes its letter without the mark (`N`), and any other character becomes `?`.

    :param text: The name.
    :param formatted: Whether the file is a text one, whose strings are quoted and so cannot hold
        a quote, which becomes `?`.
    :returns: The name, the same text if the file can hold it already.
    """
    if formatted:
        text = text.replace("'", "?")

    if text.isascii() and text.isprintable():
        return text

    kept = "".join(
        character
        for character in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(character)
    )
    return "".join(
        character if character.isascii() and character.isprintable() else "?" for character in kept
    )


class OutputFile(enum.Enum):
    """A kind of file a case has, as its extension and the extension of its text twin."""

    SMSPEC = ("SMSPEC", "FSMSPEC")
    """Which summary vectors exist, with their names, numbers and units."""

    UNSMRY = ("UNSMRY", "FUNSMRY")
    """The values of the summary vectors at every step, in one file."""

    ESMRY = ("ESMRY", None)
    """The summary written by vector, so that one vector is read without the others. It has no text twin."""

    UNRST = ("UNRST", "FUNRST")
    """The state of the reservoir at the report steps, in one file."""

    EGRID = ("EGRID", "FEGRID")
    """The geometry of the grid."""

    INIT = ("INIT", "FINIT")
    """The static properties of the cells."""

    RFT = ("RFT", "FRFT")
    """The pressure and saturation along each well."""

    PRT = ("PRT", None)
    """The report of the run, as text."""

    DBG = ("DBG", None)
    """The details of convergence, as text."""

    MSG = ("MSG", None)
    """The messages of the run, as text."""

    @property
    def extension(self) -> str:
        """The extension of the binary file, without its dot."""
        return self.value[0]

    @property
    def formatted_extension(self) -> str | None:
        """The extension of the text twin, `None` for a file that has none."""
        return self.value[1]


class SeparateFile(enum.Enum):
    """A kind of file that is written once for each report step."""

    SUMMARY = ("S", "A")
    """The summary of one report step: `.S0001`, or `.A0001` as text."""

    RESTART = ("X", "F")
    """The restart state of one report step: `.X0001`, or `.F0001` as text."""

    @property
    def letter(self) -> str:
        """The first character of the extension of the binary file."""
        return self.value[0]

    @property
    def formatted_letter(self) -> str:
        """The first character of the extension of the text file."""
        return self.value[1]


@attrs.frozen(kw_only=True, slots=True)
class CaseFiles:
    """The files of one case: a directory and a base name."""

    directory: Path
    """The directory the files are in."""

    name: str
    """The base name, which is the name of each file before its extension."""

    def __attrs_post_init__(self) -> None:
        check_name(self.name, what="case name")

    @classmethod
    def from_path(cls, path: PathOrStr) -> Self:
        """
        Takes the directory and the base name from the path of any file of the case.

        :param path: A file of the case with or without its extension, such as `run/CASE.UNSMRY`
            or `run/CASE`.
        :returns: The files of the case.
        """
        location = to_path(path)
        suffix = location.suffix.lstrip(".").upper()
        known = {
            extension
            for kind in OutputFile
            for extension in (kind.extension, kind.formatted_extension)
            if extension
        }
        separate = re.fullmatch(rf"[SAXF]\d{{{STEP_DIGITS}}}", suffix) is not None
        name = location.stem if suffix in known or separate else location.name
        return cls(directory=location.parent, name=name)

    def path(self, kind: OutputFile, *, formatted: Boolean = False) -> Path:
        """
        Gives the path of a file of the case.

        :param kind: The kind of file.
        :param formatted: Whether to give its text twin.
        :returns: The path.
        :raises ValidationError: If the kind has no text twin and one is asked for.
        """
        extension = kind.formatted_extension if formatted else kind.extension
        if extension is None:
            raise ValidationError(f"A {kind.extension} file has no text form.")
        return self.directory / f"{self.name}.{extension}"

    def step_path(self, kind: SeparateFile, *, step: Integer, formatted: Boolean = False) -> Path:
        """
        Gives the path of the file of one report step.

        :param kind: The kind of file.
        :param step: The report step, from 1.
        :param formatted: Whether to give its text form.
        :returns: The path.
        :raises ValidationError: If the step does not fit in the digits of the extension.
        """
        if not 0 <= step < 10**STEP_DIGITS:
            raise ValidationError(
                f"A report step of a separate file is from 0 to {10**STEP_DIGITS - 1}, not {step}."
            )

        letter = kind.formatted_letter if formatted else kind.letter
        return self.directory / f"{self.name}.{letter}{step:0{STEP_DIGITS}d}"

    def separate_steps(
        self, kind: SeparateFile, *, formatted: Boolean = False
    ) -> list[tuple[int, Path]]:
        """
        Finds the files of the report steps that exist.

        :param kind: The kind of file.
        :param formatted: Whether to look for the text form.
        :returns: The report step and path of each, in order of the step.
        """
        letter = kind.formatted_letter if formatted else kind.letter
        pattern = re.compile(rf"{re.escape(self.name)}\.{letter}(\d{{{STEP_DIGITS}}})")
        found = []
        if self.directory.is_dir():
            for entry in self.directory.iterdir():
                match = pattern.fullmatch(entry.name)
                if match and entry.is_file():
                    found.append((int(match.group(1)), entry))
        return sorted(found)
