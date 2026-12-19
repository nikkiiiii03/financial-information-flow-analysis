"""JIDT KSG calculators, gap-safe TE observations, and seeded surrogates."""

import os
from pathlib import Path
import shutil

import jpype
import numpy as np
import pandas as pd


PACKAGE = "infodynamics.measures.continuous.kraskov."
BASELINE_EMBEDDING = (1, 1, 1, 1)


def te_tuples(
    frame: pd.DataFrame,
    source: str,
    target: str,
    delay: int = 1,
    embed: tuple[int, int, int, int] = BASELINE_EMBEDDING,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Return X history, Y present, Y history, and tuple counts by block."""
    target_history, target_spacing, source_history, source_spacing = embed
    if min(delay, *embed) < 1:
        raise ValueError("TE histories, embedding spacings, and delay must be positive.")
    loss = max(
        1 + (target_history - 1) * target_spacing,
        delay + (source_history - 1) * source_spacing,
    )
    source_vectors = []
    target_values = []
    target_vectors = []
    block_sizes = []
    for _, block in frame.groupby("segment", sort=False):
        x = block[source].to_numpy()
        y = block[target].to_numpy()
        indices = np.arange(loss, len(block))
        source_vectors.append(np.column_stack([
            x[indices - delay - j * source_spacing] for j in range(source_history)
        ]))
        target_values.append(y[indices, None])
        target_vectors.append(np.column_stack([
            y[indices - 1 - j * target_spacing] for j in range(target_history)
        ]))
        block_sizes.append(len(indices))
    if not sum(block_sizes):
        raise ValueError("No contiguous block is long enough for the TE embedding.")
    return (
        np.concatenate(source_vectors),
        np.concatenate(target_values),
        np.concatenate(target_vectors),
        block_sizes,
    )


def surrogate_orders(
    blocks: list[int], seed: int, method: str, window: int, count: int
) -> np.ndarray:
    """Generate pooled permutations or independent within-block circular shifts."""
    if count < 1 or window < 0 or any(size < 0 for size in blocks) or sum(blocks) < 1:
        raise ValueError("Surrogates need positive counts and observations, and a nonnegative window.")
    rng = np.random.default_rng(seed)
    if method == "permutation":
        return np.asarray([rng.permutation(sum(blocks)) for _ in range(count)], dtype=np.int32)
    if method != "circular_shift":
        raise ValueError(f"Unknown surrogate method {method!r}.")

    minimum = max(6, window + 1)
    active = [size for size in blocks if size]
    shift_options = [np.arange(minimum, size - minimum + 1) for size in active]
    if any(not len(options) for options in shift_options):
        raise ValueError("A contiguous block is too short for the requested circular shift window.")
    orders = []
    for _ in range(count):
        offset = 0
        pieces = []
        for size, options in zip(active, shift_options, strict=True):
            pieces.append(offset + np.roll(np.arange(size), int(rng.choice(options))))
            offset += size
        orders.append(np.concatenate(pieces))
    return np.asarray(orders, dtype=np.int32)


def permutation_p_value(observed: float, surrogate_values: np.ndarray) -> tuple[float, int]:
    """Compute an upper-tail Monte Carlo p-value with the +1 adjustment."""
    values = np.asarray(surrogate_values, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or not np.isfinite(observed):
        raise ValueError("An observed estimate and a nonempty vector of finite surrogates are required.")
    exceedances = int(np.count_nonzero(values >= observed))
    return (exceedances + 1) / (values.size + 1), exceedances


class Jidt:
    """Load the user-supplied JIDT JAR once and construct fresh calculators."""

    def __init__(self, jar: str | Path):
        path = Path(jar).resolve(strict=True)
        if not path.is_file():
            raise ValueError("The JIDT path must identify an existing JAR file.")
        if jpype.isJVMStarted():
            loaded = jpype.JClass("java.lang.System").getProperty("java.class.path")
            classpath = [Path(item).resolve() for item in str(loaded).split(os.pathsep)]
            if path not in classpath:
                raise RuntimeError("The running JVM uses a different classpath. Start a fresh process.")
        else:
            if not os.environ.get("JAVA_HOME"):
                java = shutil.which("java")
                if java:
                    java_home = Path(java).resolve().parent.parent
                    if (java_home / "lib" / "server").is_dir():
                        os.environ["JAVA_HOME"] = str(java_home)
            try:
                jvm_path = jpype.getDefaultJVMPath()
            except jpype.JVMNotFoundException as exc:
                raise RuntimeError("Install a compatible Java runtime or set JAVA_HOME.") from exc
            jpype.startJVM(
                jvm_path,
                "-ea",
                "--enable-native-access=ALL-UNNAMED",
                classpath=[str(path)],
                convertStrings=True,
            )
        try:
            self._mi = jpype.JClass(PACKAGE + "MutualInfoCalculatorMultiVariateKraskov1")
            self._cmi = jpype.JClass(PACKAGE + "ConditionalMutualInfoCalculatorMultiVariateKraskov1")
        except TypeError as exc:
            raise RuntimeError("The selected JAR does not provide the required JIDT calculators.") from exc
        self._vector = jpype.JArray(jpype.JDouble)
        self._matrix = jpype.JArray(jpype.JDouble, 2)
        self._orders = jpype.JArray(jpype.JInt, 2)
        self.java_version = str(jpype.JClass("java.lang.System").getProperty("java.version"))

    @staticmethod
    def _properties(calculator, knn: int, window: int) -> None:
        for key, value in {
            "k": str(knn), "NORMALISE": "false", "NOISE_LEVEL_TO_ADD": "0",
            "NUM_THREADS": "1", "DYN_CORR_EXCL": str(window),
        }.items():
            calculator.setProperty(key, value)

    def estimate(
        self,
        frame: pd.DataFrame,
        measure: str = "TE",
        source: str = "SPX",
        target: str = "GLD",
        knn: int = 4,
        window: int = 1,
        delay: int = 1,
        embed: tuple[int, int, int, int] = BASELINE_EMBEDDING,
        auto: bool = False,
    ):
        """Estimate same-day MI or TE represented as CMI on pooled valid tuples."""
        if measure not in {"MI", "TE"} or (measure == "MI" and auto):
            raise ValueError("Select MI or TE. Auto-embedding applies only to TE.")
        if auto:
            embed = self._select_embedding(frame, source, target, knn, window)
        if measure == "MI":
            c = self._mi()
            x = frame[[source]].to_numpy()
            y = frame[[target]].to_numpy()
            blocks = frame.groupby("segment", sort=False).size().tolist()
        else:
            c = self._cmi()
            x, y, z, blocks = te_tuples(frame, source, target, delay, embed)
        self._properties(c, knn, window)
        if min(knn, window + 1) < 1 or sum(blocks) - min(sum(blocks), 2 * window + 1) < knn:
            raise ValueError("Too few eligible observations for the chosen KSG settings.")
        x_java = self._matrix(x.tolist())
        y_java = self._matrix(y.tolist())
        if measure == "MI":
            c.initialise(1, 1)
            c.setObservations(x_java, y_java)
        else:
            c.initialise(embed[2], 1, embed[0])
            c.setObservations(x_java, y_java, self._matrix(z.tolist()))
        result = float(c.computeAverageLocalOfObservations())
        if int(c.getNumObservations()) != sum(blocks) or not np.isfinite(result):
            raise RuntimeError("JIDT reported an unexpected observation count or nonfinite estimate.")
        return c, result, blocks, embed

    def _select_embedding(self, frame, source, target, knn, window):
        selection = max((block for _, block in frame.groupby("segment")), key=len)
        calculator = self._te_wrapper(selection, source, target, knn, window, auto=True)
        return tuple(
            int(calculator.getProperty(key)) for key in ("k_HISTORY", "k_TAU", "l_HISTORY", "l_TAU")
        )

    def _te_wrapper(self, frame, source, target, knn, window, *, auto=False):
        calculator = jpype.JClass(PACKAGE + "TransferEntropyCalculatorKraskov")()
        self._properties(calculator, knn, window)
        calculator.setProperty("ALG_NUM", "1")
        if auto:
            calculator.setProperty("AUTO_EMBED_METHOD", "MAX_CORR_AIS")
            calculator.setProperty("AUTO_EMBED_K_SEARCH_MAX", "5")
            calculator.setProperty("AUTO_EMBED_TAU_SEARCH_MAX", "1")
        calculator.initialise()
        calculator.setObservations(
            self._vector(frame[source].tolist()), self._vector(frame[target].tolist())
        )
        calculator.computeAverageLocalOfObservations()
        return calculator

    def baseline_te_wrapper(self, frame, source, target, knn, window):
        calculator = self._te_wrapper(frame, source, target, knn, window)
        return float(calculator.computeAverageLocalOfObservations())

    def active_information_storage(self, values, history, window):
        calculator = jpype.JClass(PACKAGE + "ActiveInfoStorageCalculatorKraskov")(1)
        self._properties(calculator, 4, window)
        calculator.setProperty("k_HISTORY", str(history))
        calculator.setProperty("TAU", "1")
        calculator.initialise()
        calculator.setObservations(self._vector(values.tolist()))
        value = float(calculator.computeAverageLocalOfObservations())
        return value, int(calculator.getNumObservations())

    def significance(self, calculator, measure, orders):
        """MI reorders the second variable. TE reorders the CMI first variable."""
        java_orders = self._orders(orders.tolist())
        if measure == "MI":
            distribution = calculator.computeSignificance(java_orders)
        else:
            distribution = calculator.computeSignificance(1, java_orders)
        return np.asarray(distribution.distribution, dtype=float), float(distribution.pValue)
