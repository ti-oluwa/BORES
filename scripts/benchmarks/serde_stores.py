"""
What it costs to save and load simulation data with each store: time, size on disk and memory.

Every write and every read runs in its own process, so one measurement cannot warm up or bloat the
next. Run it from the repository root:

    uv run python scripts/benchmarks/serde_stores.py                     # every payload
    uv run python scripts/benchmarks/serde_stores.py --payload norne64   # one payload
    uv run python scripts/benchmarks/serde_stores.py --hdf5              # HDF5 filters and chunks
    uv run python scripts/benchmarks/serde_stores.py --zarr              # Zarr codecs, chunks, stores
    uv run python scripts/benchmarks/serde_stores.py --encoding          # the search for an encoding
    uv run python scripts/benchmarks/serde_stores.py --streams           # `DataStream`

`wall` and `cpu` are the medians of the repeats, in milliseconds. A `cpu` above `wall` means that
threads shared the work. `traced` is the most memory Python and numpy held at once during the call,
beyond what was there before it, and `rss` is the same for the whole process (Linux only).
"""

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import typing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil

from bores.types import (
    FloatArray,
    Integer,
    NumberArray,
    OneDimension,
    PhaseValues,
)

NORNE_SHAPE = (22, 112, 46)
"""Layers, rows and columns of the Norne grid: 113,344 cells, of which about 40% are active."""

SPE1_SHAPE = (3, 10, 10)
INACTIVE_FRACTION = 0.6
WELL_COUNT = 36
PERFORATION_COUNT = 15
REPORT_VECTORS = 240
REPORT_MOMENTS = 500
TINY_COUNT = 200
REPEATS = 5

StoreOptions = dict[str, typing.Any]

CONFIGURATIONS: dict[str, tuple[str, StoreOptions]] = {
    "hdf5": (".h5", {}),
    "hdf5 none": (".h5", {"compression": None}),
    "hdf5 lzf": (".h5", {"compression": "lzf", "shuffle": False}),
    "hdf5 lzf+shuffle": (".h5", {"compression": "lzf"}),
    "hdf5 gzip1": (".h5", {"compression": "gzip", "compression_opts": 1, "shuffle": False}),
    "hdf5 gzip1+shuffle": (".h5", {"compression": "gzip", "compression_opts": 1}),
    "hdf5 gzip3+shuffle": (".h5", {"compression": "gzip", "compression_opts": 3}),
    "hdf5 gzip6+shuffle": (".h5", {"compression": "gzip", "compression_opts": 6}),
    "zarr": (".zarr", {}),
    "zarr lz4": (".zarr", {"compressor": "lz4", "compression_level": 1}),
    "zarr zstd1": (".zarr", {"compressor": "zstd", "compression_level": 1}),
    "zarr zstd3": (".zarr", {"compressor": "zstd", "compression_level": 3}),
    "zarr blosclz": (".zarr", {"compressor": "blosclz", "compression_level": 1}),
    "json": (".json", {}),
    "yaml": (".yaml", {}),
}
"""Name of each store configuration, with the file extension and the options that make it."""

DEFAULTS = ("hdf5", "zarr", "json", "yaml")
ARRAY_CONFIGURATIONS = tuple(
    name for name in CONFIGURATIONS if not name.startswith(("json", "yaml"))
)

PAYLOADS: dict[str, tuple[str, ...]] = {
    "norne64": (*ARRAY_CONFIGURATIONS, "json"),
    "norne32": (*ARRAY_CONFIGURATIONS, "json"),
    "smooth": ARRAY_CONFIGURATIONS,
    "noisy": ARRAY_CONFIGURATIONS,
    "spe1": DEFAULTS,
    "wells": DEFAULTS,
    "report": ("hdf5", "zarr", "json"),
    "pvt": DEFAULTS,
    "tiny": DEFAULTS,
}
"""
The payloads and the configurations each is measured with. YAML takes minutes with large arrays.
"""


def make_fields(
    *, shape: tuple[int, int, int], dtype: type[np.floating], count: Integer
) -> list[FloatArray[OneDimension]]:
    """
    Fields shaped like the ones a run produces: smooth trends with different amounts of noise in
    the active cells, and one constant value in the inactive ones.
    """
    rng = np.random.default_rng(seed=7)
    layers, rows, columns = np.meshgrid(
        *(np.linspace(0.0, 1.0, size) for size in shape), indexing="ij"
    )
    # Whole columns of cells are inactive, as outside the boundary of a field
    distance = np.hypot(rows - 0.5, columns - 0.5)
    active = distance <= np.quantile(distance, 1.0 - INACTIVE_FRACTION)
    fields = []
    for position in range(count):
        smooth = np.sin(3.0 * rows + position) * np.cos(2.0 * columns) + layers
        noise = rng.normal(size=shape) * (0.0, 1e-6, 1e-2)[position % 3]
        field = 100.0 * (position + 1) * (2.5 + smooth + noise)
        fields.append(np.where(active, field, 0.0).reshape(-1).astype(dtype))
    return fields


def make_wells(*, well_count: Integer, perforation_count: Integer) -> typing.Any:
    """A state of `well_count` producers with `perforation_count` open perforations each."""
    from bores.wells.base import Perforation
    from bores.wells.controls import (
        BHPLimit,
        ProducerControl,
        ProducerControlMode,
    )
    from bores.wells.state import PerforationState, WellState, WellStates

    rng = np.random.default_rng(seed=11)
    states = {}
    for well in range(well_count):
        name = f"PROD{well}"
        perforations = tuple(
            PerforationState(
                perforation=Perforation(
                    top_depth=2500.0 + 5.0 * layer,
                    bottom_depth=2505.0 + 5.0 * layer,
                    skin=float(rng.normal()),
                ),
                cell_index=well * 100 + layer,
                flowing_pressure=float(3000.0 + rng.normal()),
                rates=PhaseValues(
                    oil=float(rng.random()), water=float(rng.random()), gas=float(rng.random())
                ),
            )
            for layer in range(perforation_count)
        )
        states[name] = WellState(
            well_name=name,
            is_open=True,
            active_control=ProducerControl(
                mode=ProducerControlMode.OIL_RATE,
                target_rate=500.0,
                limits=(BHPLimit(min_value=1000.0),),
            ),
            bhp=float(2900.0 + rng.normal()),
            thp=300.0,
            perforation_states=perforations,
            rates=PhaseValues(oil=250.0, water=11.0, gas=110.0),
            surface_rates=PhaseValues(oil=240.0, water=11.0, gas=100.0),
        )
    return WellStates(states=states)


def make_model_state(
    *,
    shape: tuple[int, int, int],
    dtype: type[np.floating],
    well_count: Integer,
    perforation_count: Integer,
) -> typing.Any:
    """A whole model state: 17 cell arrays, the hysteresis arrays and the wells."""
    from bores.blackoil.state import BlackOilModelState
    from bores.reservoir.state import Hysteresis, ReservoirState

    names = (
        "pressure",
        "temperature",
        "oil_saturation",
        "water_saturation",
        "gas_saturation",
        "solution_gor",
        "oil_bubble_point_pressure",
        "vaporized_oil_gas_ratio",
        "gas_dew_point_pressure",
        "gas_solubility_in_water",
        "water_bubble_point_pressure",
        "oil_mass",
        "water_mass",
        "free_gas_mass",
        "dissolved_gas_mass_in_oil",
        "dissolved_gas_mass_in_water",
        "vaporized_oil_mass_in_gas",
    )
    fields = make_fields(shape=shape, dtype=dtype, count=len(names))
    history = make_fields(shape=shape, dtype=dtype, count=6)
    hysteresis = Hysteresis(
        max_water_saturation=history[0],
        max_gas_saturation=history[1],
        min_water_saturation=history[2],
        min_gas_saturation=history[3],
        water_imbibition_flag=history[0] > history[2],
        gas_imbibition_flag=history[1] > history[3],
        water_reversal_saturation=history[4],
        gas_reversal_saturation=history[5],
    )
    return BlackOilModelState(
        reservoir=ReservoirState(**dict(zip(names, fields, strict=True)), hysteresis=hysteresis),
        wells=make_wells(well_count=well_count, perforation_count=perforation_count),
        time=30.0,
    )


def make_report() -> typing.Any:
    """A summary report with `REPORT_VECTORS * REPORT_MOMENTS` records."""
    from bores.schedule.summary import SummaryReport

    rng = np.random.default_rng(seed=3)
    keys = [f"WOPR:W{position}" for position in range(REPORT_VECTORS)]
    report = SummaryReport()
    for moment in range(REPORT_MOMENTS):
        report.record_all(
            keys=keys,
            values=rng.random(REPORT_VECTORS).tolist(),
            time=float(moment + 1),
            time_step=moment,
        )
    return report


def make_pvt_table() -> typing.Any:
    from tests.blackoil.pvt.synthetic_tables import build_oil_table

    return build_oil_table()


def make_item(payload: str) -> typing.Any:
    """Builds the object that `payload` names."""
    if payload in ("norne64", "norne32"):
        return make_model_state(
            shape=NORNE_SHAPE,
            dtype=np.float64 if payload == "norne64" else np.float32,
            well_count=WELL_COUNT,
            perforation_count=PERFORATION_COUNT,
        )
    if payload in ("smooth", "noisy"):
        return make_field_item(noisy=payload == "noisy")
    if payload == "spe1":
        return make_model_state(
            shape=SPE1_SHAPE, dtype=np.float64, well_count=2, perforation_count=1
        )
    if payload == "wells":
        return make_wells(well_count=WELL_COUNT, perforation_count=PERFORATION_COUNT)
    if payload == "report":
        return make_report()
    if payload == "pvt":
        return make_pvt_table()
    if payload == "tiny":
        return make_wells(well_count=1, perforation_count=1)
    raise ValueError(f"Unknown payload {payload!r}")


def make_field_item(*, noisy: bool) -> typing.Any:
    """One field of a Norne-size grid: a smooth trend, or random numbers in every cell."""
    import attrs

    from bores.serde import Serializable

    @attrs.define
    class Field(Serializable):
        values: FloatArray[OneDimension]

    if noisy:
        values = np.random.default_rng(seed=5).random(int(np.prod(NORNE_SHAPE)))
    else:
        values = make_fields(shape=NORNE_SHAPE, dtype=np.float64, count=1)[0]
    return Field(values=values)


def reset_peak_rss() -> bool:
    """Restarts the kernel's count of this process's peak memory. Only Linux can."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return False
    return True


def get_peak_rss() -> int:
    """The most memory this process has held since `reset_peak_rss`, in bytes."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("The kernel does not report `VmHWM`")


def measure_call(
    call: typing.Callable[[], typing.Any], *, repeats: Integer = REPEATS
) -> dict[str, float]:
    """
    Times `call` and finds the memory it needs.

    :param call: The work to measure. It is run `repeats + 1` times.
    :param repeats: Number of timed runs.
    :returns: `wall` and `cpu` in milliseconds, `traced` and `rss` in megabytes.
    """
    process = psutil.Process()
    before = process.memory_info().rss
    rss = float("nan")
    walls, cpus = [], []
    for repeat in range(repeats):
        can_reset = repeat == 0 and reset_peak_rss()
        cpu_started, started = time.process_time(), time.perf_counter()
        call()
        walls.append(time.perf_counter() - started)
        cpus.append(time.process_time() - cpu_started)
        if can_reset:
            rss = (get_peak_rss() - before) / 1e6

    tracemalloc.start()
    held = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    call()
    traced = (tracemalloc.get_traced_memory()[1] - held) / 1e6
    tracemalloc.stop()
    return {
        "first": walls[0] * 1e3,
        "wall": float(np.median(walls)) * 1e3,
        "cpu": float(np.median(cpus)) * 1e3,
        "traced": traced,
        "rss": rss,
    }


def get_disk_use(path: Path) -> tuple[int, int]:
    """Bytes and number of files of a store."""
    files = [item for item in path.rglob("*") if item.is_file()] if path.is_dir() else [path]
    return sum(item.stat().st_size for item in files), len(files)


def run_worker(*, payload: str, configuration: str, operation: str, directory: Path) -> None:
    """Measures one operation in this process and prints the result as JSON."""
    from bores.serde import open_store

    extension, options = CONFIGURATIONS[configuration]
    path = directory / f"data{extension}"
    store = open_store(path, **options)
    item = make_item(payload)
    item_type = type(item)
    tiny = payload == "tiny"

    def write() -> None:
        if not tiny:
            store.dump([item])
            return
        with store(mode="w"):
            for _ in range(TINY_COUNT):
                store.append(item)

    if operation == "write":
        result = measure_call(write)
        result["bytes"], result["files"] = get_disk_use(path)
    else:
        del item  # only the type is needed, and it would hide what loading allocates
        result = measure_call(lambda: sum(1 for _ in store.load(item_type)))
    if tiny:
        result.update({name: result[name] / TINY_COUNT for name in ("first", "wall", "cpu")})
    print(json.dumps(result))


def run_isolated(
    *, payload: str, configuration: str, operation: str, directory: Path
) -> dict[str, float]:
    """Runs one measurement in a new process and returns what it printed."""
    output = subprocess.run(
        [
            sys.executable,
            __file__,
            *("--worker", payload, configuration, operation),
            *("--directory", str(directory)),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(output.splitlines()[-1])


def compare_stores(*, payloads: typing.Iterable[str], directory: Path) -> None:
    """Prints the cost of writing and reading each payload with each of its configurations."""
    header = (
        f"{'configuration':<20}{'write ms':>9}{'cpu':>8}{'traced MB':>10}{'rss MB':>8}"
        f"{'read ms':>9}{'cpu':>8}{'traced MB':>10}{'rss MB':>8}{'KB':>10}{'files':>6}"
    )
    for payload in payloads:
        unit = " (each of the entries)" if payload == "tiny" else ""
        print(f"\n{payload}{unit}\n{header}", flush=True)
        for configuration in PAYLOADS[payload]:
            with tempfile.TemporaryDirectory(dir=directory) as name:
                write, read = (
                    run_isolated(
                        payload=payload,
                        configuration=configuration,
                        operation=operation,
                        directory=Path(name),
                    )
                    for operation in ("write", "read")
                )
            print(
                f"{configuration:<20}{write['wall']:9.2f}{write['cpu']:8.2f}{write['traced']:10.1f}"
                f"{write['rss']:8.1f}{read['wall']:9.2f}{read['cpu']:8.2f}{read['traced']:10.1f}"
                f"{read['rss']:8.1f}{write['bytes'] / 1e3:10.1f}{write['files']:6.0f}",
                flush=True,
            )


def measure_hdf5_filter(
    *, arrays: list[NumberArray[OneDimension]], filters: dict[str, typing.Any], path: Path
) -> tuple[float, float, int]:
    """Seconds to write and to read `arrays` with a set of HDF5 filters, and the bytes stored."""
    import h5py

    started = time.perf_counter()
    with h5py.File(path, mode="w") as file:
        for position, array in enumerate(arrays):
            file.create_dataset(name=str(position), data=array, **filters)
    written = time.perf_counter()
    with h5py.File(path, mode="r") as file:
        size = sum(file[name].id.get_storage_size() for name in file)
        for name in file:
            file[name][()]
    return written - started, time.perf_counter() - written, size


def compare_hdf5(*, directory: Path) -> None:
    """
    Compares HDF5's compression filters on the 17 fields of a Norne-size state, without any store.
    """
    import h5py

    hdf5_filters: dict[str, dict[str, typing.Any]] = {"none": {}}
    cells = int(np.prod(NORNE_SHAPE))
    for chunk_name, chunks in (("auto", True), ("16k", (16_384,)), ("whole", (cells,))):
        for shuffle in (False, True):
            suffix = f"{'+shuffle' if shuffle else ''} chunks={chunk_name}"
            hdf5_filters[f"lzf{suffix}"] = {
                "compression": "lzf",
                "shuffle": shuffle,
                "chunks": chunks,
            }
            for level in (1, 3, 6):
                hdf5_filters[f"gzip{level}{suffix}"] = {
                    "compression": "gzip",
                    "compression_opts": level,
                    "shuffle": shuffle,
                    "chunks": chunks,
                }
    try:
        import hdf5plugin
    except ImportError:
        print("`hdf5plugin` is not installed, so its filters are left out")
    else:
        for codec in ("lz4", "zstd"):
            hdf5_filters[f"plugin blosc {codec}"] = {
                "compression": hdf5plugin.Blosc(
                    cname=codec, clevel=1, shuffle=hdf5plugin.Blosc.SHUFFLE
                ),
                "chunks": (cells,),
            }

    for dtype in (np.float64, np.float32):
        arrays = make_fields(shape=NORNE_SHAPE, dtype=dtype, count=17)
        total = sum(array.nbytes for array in arrays)
        print(f"\n{np.dtype(dtype).name}, {total / 1e6:.1f} MB, HDF5 {h5py.version.hdf5_version}")
        print(f"{'filter':<34}{'write ms':>9}{'read ms':>9}{'size %':>8}")
        for name, filters in hdf5_filters.items():
            runs = [
                measure_hdf5_filter(arrays=arrays, filters=filters, path=directory / "codecs.h5")
                for _ in range(3)
            ]
            write, read, size = np.median(np.array(runs), axis=0)
            print(f"{name:<34}{write * 1e3:9.1f}{read * 1e3:9.1f}{size / total * 100:8.1f}")


def make_zarr_codecs() -> dict[str, typing.Any]:
    """Every lossless compressor numcodecs has here that suits numbers, by name."""
    from numcodecs import BZ2, LZ4, LZMA, Blosc, GZip, PCodec, Zlib, Zstd

    codecs: dict[str, typing.Any] = {"none": None}
    levels = {"lz4": (1, 5, 9), "lz4hc": (5,), "blosclz": (1,), "zlib": (1, 5), "zstd": (1, 3, 5)}
    for name, choices in levels.items():
        for level in choices:
            for shuffle in ("NOSHUFFLE", "SHUFFLE", "BITSHUFFLE"):
                codecs[f"blosc {name} {level} {shuffle.lower()}"] = Blosc(
                    cname=name, clevel=level, shuffle=getattr(Blosc, shuffle)
                )
    codecs.update({
        "zstd 1": Zstd(level=1),
        "lz4": LZ4(),
        "gzip 1": GZip(level=1),
        "zlib 1": Zlib(level=1),
        "bz2 1": BZ2(level=1),
        "lzma 1": LZMA(preset=1),
    })
    try:
        codecs["pcodec"] = PCodec()
    except ImportError:
        pass
    return codecs


def write_zarr_arrays(
    *,
    store: typing.Any,
    arrays: list[NumberArray[typing.Any]],
    compressor: typing.Any,
    chunks: tuple[int, ...] | None = None,
    filters: list[typing.Any] | None = None,
) -> None:
    """Writes `arrays` to a zarr store, each as one chunk unless `chunks` says otherwise."""
    import zarr

    group = zarr.group(store=store, overwrite=True)
    for position, array in enumerate(arrays):
        group.create_dataset(
            name=str(position),
            data=array,
            shape=array.shape,
            chunks=chunks or array.shape,
            compressor=compressor,
            filters=filters,
            fill_value=None,
        )


def compare_zarr(*, directory: Path) -> None:
    """
    Compares what a Zarr store can be made of: compressors, chunks, kinds of store and threads,
    on the 17 fields of a Norne-size state.

    `4 threads` is how many times faster four threads compress the arrays than one does, which is
    near one if the codec holds the interpreter lock.
    """
    import zarr
    from numcodecs import Blosc, Delta, blosc

    blosc.set_nthreads(1)
    for dtype in (np.float64, np.float32):
        arrays = make_fields(shape=NORNE_SHAPE, dtype=dtype, count=17)
        # Fields 0, 3, 6, ... are smooth, 1, 4, 7, ... have a little noise and the others much
        groups = {"smooth": arrays[0::3], "slight noise": arrays[1::3], "noise": arrays[2::3]}
        total = sum(array.nbytes for array in arrays)
        print(f"\n{np.dtype(dtype).name}, {total / 1e6:.1f} MB; sizes in % of the raw data")
        print(
            f"{'codec':<28}{'encode ms':>10}{'decode ms':>10}{'all':>7}"
            + "".join(f"{name:>14}" for name in groups)
            + f"{'4 threads':>11}"
        )
        for name, codec in make_zarr_codecs().items():
            if codec is None:
                continue
            started = time.perf_counter()
            encoded = [codec.encode(array) for array in arrays]
            middle = time.perf_counter()
            for data in encoded:
                codec.decode(data)
            finished = time.perf_counter()
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(codec.encode, arrays))
            threaded = time.perf_counter() - finished
            sizes = [
                sum(len(codec.encode(array)) for array in group)
                / sum(array.nbytes for array in group)
                for group in groups.values()
            ]
            print(
                f"{name:<28}{(middle - started) * 1e3:10.1f}{(finished - middle) * 1e3:10.1f}"
                f"{sum(map(len, encoded)) / total * 100:7.1f}"
                + "".join(f"{size * 100:14.1f}" for size in sizes)
                + f"{(middle - started) / threaded:11.1f}"
            )

        # Differences of floating point numbers are rounded, so this is exact only on their bits
        bits = [array.view(f"i{array.itemsize}") for array in arrays]
        delta = Delta(dtype=bits[0].dtype)
        codec = Blosc(cname="zstd", clevel=1, shuffle=Blosc.BITSHUFFLE)
        started = time.perf_counter()
        size = sum(len(codec.encode(delta.encode(array))) for array in bits)
        elapsed = time.perf_counter() - started
        print(
            f"{'delta of bits, blosc zstd 1':<28}{elapsed * 1e3:10.1f}{'':>10}{size / total * 100:7.1f}"
        )

    arrays = make_fields(shape=NORNE_SHAPE, dtype=np.float64, count=17)
    codec = Blosc(cname="zstd", clevel=1, shuffle=Blosc.BITSHUFFLE)

    print(f"\n{'threads of Blosc':<28}{'write ms':>10}{'read ms':>10}{'cpu ms':>8}")
    for threads in (1, 2, 4):
        blosc.set_nthreads(threads)
        path = directory / "threads.zarr"
        started, cpu = time.perf_counter(), time.process_time()
        write_zarr_arrays(store=str(path), arrays=arrays, compressor=codec)
        written = time.perf_counter()
        for _, array in zarr.open_group(str(path), mode="r").arrays():
            array[...]
        read = time.perf_counter()
        print(
            f"{threads:<28}{(written - started) * 1e3:10.1f}{(read - written) * 1e3:10.1f}"
            f"{(time.process_time() - cpu) * 1e3:8.1f}"
        )
    blosc.set_nthreads(1)

    # A field of 4 million cells, large enough for the chunks to matter, in one and three axes
    large = make_fields(shape=(40, 320, 320), dtype=np.float64, count=2)[1]
    print(
        f"\n{'32.8 MB array in chunks of':<28}{'write ms':>10}{'read ms':>10}{'layer ms':>10}"
        f"{'files':>7}{'MB':>7}{'encode peak MB':>16}"
    )
    for axes, array in (("1 axis", large), ("3 axes", large.reshape(40, 320, 320))):
        for megabytes in (0.25, 1, 4, 8, 32):
            from bores.serde.stores.utils import get_chunk_shape

            chunks = get_chunk_shape(
                array.shape, item_size=8, chunk_bytes=int(megabytes * 1024 * 1024)
            )
            path = directory / "chunks.zarr"
            write = measure_call(
                lambda path=path, array=array, chunks=chunks: write_zarr_arrays(
                    store=str(path), arrays=[array], compressor=codec, chunks=chunks
                ),
                repeats=3,
            )
            stored = typing.cast(zarr.Array, zarr.open_group(str(path), mode="r")["0"])
            layer = slice(20 * 320 * 320, 21 * 320 * 320) if array.ndim == 1 else 20
            read = measure_call(lambda stored=stored: stored[...], repeats=3)
            part = measure_call(lambda stored=stored, layer=layer: stored[layer], repeats=3)
            size, files = get_disk_use(path)
            print(
                f"{f'{axes}, {megabytes} MiB':<28}{write['wall']:10.1f}{read['wall']:10.1f}"
                f"{part['wall']:10.1f}{files:7}{size / 1e6:7.1f}{write['traced']:16.1f}"
            )

    print(f"\n{'kind of store':<28}{'write ms':>10}{'read ms':>10}{'files':>7}{'MB':>7}")
    kinds = {
        "DirectoryStore": lambda path, mode: zarr.DirectoryStore(str(path)),
        "NestedDirectoryStore": lambda path, mode: zarr.NestedDirectoryStore(str(path)),
        "ZipStore": lambda path, mode: zarr.ZipStore(str(path), mode=mode),
    }
    for name, open_kind in kinds.items():
        writes, reads = [], []
        for attempt in range(3):
            path = directory / f"{name}{attempt}{'.zip' if name == 'ZipStore' else ''}"
            started = time.perf_counter()
            store = open_kind(path, "w")
            write_zarr_arrays(store=store, arrays=arrays, compressor=codec)
            store.close()
            writes.append(time.perf_counter() - started)
            started = time.perf_counter()
            store = open_kind(path, "r")
            for _, array in zarr.open_group(store, mode="r").arrays():
                array[...]
            store.close()
            reads.append(time.perf_counter() - started)
        size, files = get_disk_use(path)
        print(
            f"{name:<28}{np.median(writes) * 1e3:10.1f}{np.median(reads) * 1e3:10.1f}"
            f"{files:7}{size / 1e6:7.1f}"
        )

    path = directory / "consolidated.zarr"
    write_zarr_arrays(store=str(path), arrays=arrays, compressor=codec)
    started = time.perf_counter()
    zarr.consolidate_metadata(str(path))
    consolidating = time.perf_counter() - started
    for label, open_group in (
        ("separate metadata", lambda: zarr.open_group(str(path), mode="r")),
        ("consolidated metadata", lambda: zarr.open_consolidated(str(path), mode="r")),
    ):
        read = measure_call(
            lambda open_group=open_group: [a[...] for _, a in open_group().arrays()]
        )
        print(f"{label:<28}{'':>10}{read['wall']:10.1f}")
    print(f"{'consolidating takes':<28}{consolidating * 1e3:10.1f}")


def compare_encodings() -> None:
    """Prints how long the search for a compact encoding takes, next to a plain copy."""
    from bores.serde.utils import dump_ndarray as dump
    from bores.serde.utils import native_ndarrays, serialize_ndarray

    cells = int(np.prod(NORNE_SHAPE))
    rng = np.random.default_rng(seed=1)
    constant_ends = np.zeros(cells)
    constant_ends[-1] = 1.0
    sparse = np.zeros(cells)
    sparse[rng.integers(low=0, high=cells, size=cells // 50)] = 1.0
    layered = np.broadcast_to(np.arange(22.0)[:, None, None], NORNE_SHAPE).copy()
    arrays = {
        "noise": rng.random(cells),
        "noise, three axes": rng.random(NORNE_SHAPE),
        "60% inactive": make_fields(shape=NORNE_SHAPE, dtype=np.float64, count=1)[0],
        "zero but for the last cell": constant_ends,
        "2% other than zero": sparse,
        "layered": layered,
        "uniform": np.ones(cells),
        "noise, not contiguous": rng.random((cells, 2))[:, 0],
    }

    def dump_natively(array: NumberArray[typing.Any]) -> None:
        with native_ndarrays(min_size=1):
            dump(array)

    calls = {"copy": np.copy, "native": dump_natively, "wire": serialize_ndarray}
    print(f"{'array':<30}" + "".join(f"{f'{name} us':>12}" for name in calls))
    for label, array in arrays.items():
        row = []
        for call in calls.values():
            times = []
            for _ in range(20):
                started = time.perf_counter()
                call(array)
                times.append(time.perf_counter() - started)
            row.append(float(np.median(times)) * 1e6)
        print(f"{label:<30}" + "".join(f"{value:12.0f}" for value in row))


def compare_streams(*, directory: Path) -> None:
    """Prints what a stream of Norne-size states costs with the writes in and off its own thread."""
    from bores.blackoil.state import BlackOilModelState
    from bores.serde import DataStream, open_store

    count = 12
    print(f"{'store':<8}{'writes':<13}{'seconds':>9}{'waiting s':>11}{'rss MB':>9}")
    for extension in (".h5", ".zarr"):
        for background_io in (False, True):

            def produce() -> typing.Iterator[BlackOilModelState]:
                for _ in range(count):
                    # A new state each time, as from a solver, so that the stream has to let go
                    yield make_item("norne64")

            with tempfile.TemporaryDirectory(dir=directory) as name:
                started = time.perf_counter()
                for _ in produce():
                    pass
                producing = time.perf_counter() - started
                before = psutil.Process().memory_info().rss
                reset_peak_rss()
                started = time.perf_counter()
                with DataStream(
                    BlackOilModelState,
                    source=produce(),
                    store=open_store(Path(name) / f"states{extension}"),
                    background_io=background_io,
                ) as stream:
                    stream.drain()
                elapsed = time.perf_counter() - started
                peak = (get_peak_rss() - before) / 1e6
            print(
                f"{extension:<8}{'background' if background_io else 'inline':<13}{elapsed:9.2f}"
                f"{elapsed - producing:11.2f}{peak:9.0f}   (threads: {threading.active_count()})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--payload", choices=PAYLOADS, action="append", help="may be repeated")
    parser.add_argument("--hdf5", action="store_true", help="compare HDF5 filters and chunks")
    parser.add_argument("--zarr", action="store_true", help="compare Zarr codecs, chunks, stores")
    parser.add_argument("--encoding", action="store_true", help="time the search for an encoding")
    parser.add_argument("--streams", action="store_true", help="time `DataStream`")
    parser.add_argument("--directory", type=Path, default=None, help="where to write the files")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    arguments = parser.parse_args()

    if arguments.worker is not None:
        payload, configuration, operation = arguments.worker
        run_worker(
            payload=payload,
            configuration=configuration,
            operation=operation,
            directory=arguments.directory,
        )
        return

    with tempfile.TemporaryDirectory(dir=arguments.directory) as name:
        directory = Path(name)
        if arguments.hdf5:
            compare_hdf5(directory=directory)
        if arguments.zarr:
            compare_zarr(directory=directory)
        if arguments.encoding:
            compare_encodings()
        if arguments.streams:
            compare_streams(directory=directory)
        if not any((arguments.hdf5, arguments.zarr, arguments.encoding, arguments.streams)):
            compare_stores(payloads=arguments.payload or PAYLOADS, directory=directory)


if __name__ == "__main__":
    main()
