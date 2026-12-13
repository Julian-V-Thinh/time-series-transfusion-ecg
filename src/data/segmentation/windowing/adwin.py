"""Single-beat adaptive RR-interval segmentation (WP2).

The Niroshana et al. (2023) adaptive window is a **single beat** window around
a critical point ``R`` whose width follows the local RR interval::

    [R - ceil(eta_l * C-bar),  R + ceil(eta_r * C-bar)]

with ``C-bar`` the moving average of the last ``K`` RR intervals.  This module
implements the project's WP2 contract:

* R-peaks come from the MIT-BIH annotations (``ann``); each annotated R is
  refined to ``argmax_t |x(t) - median(x)|`` inside a small neighbourhood,
* ``C-bar`` is a sliding mean over ``K = 16`` RR intervals,
* every RR is double-checked against ``[0.45, 1.45] * C-bar``,
* pauses are capped at ``RR = 504`` samples (1.4 s at 360 Hz),
* every window length is clamped to ``L_j in [144, 540]`` samples,
* windows are kept to one R-peak whenever the local RR allows it.

Two boundary sets are exposed for backwards compatibility.  They are identical
now that each window is a single beat, but ``segments_I`` / ``segments_II``
remain available for older callers.

Per-beat context (``r_idx``, ``rr_pre``, ``rr_post``, ``length``) is attached to
:class:`RRDetection` so :mod:`src.data.segmentation.seg_gen` can persist it in the
trace next to each window.
"""


_REF_FS = 360.0


DEFAULT_FS = 360.0

DEFAULT_K = 16
DEFAULT_MIN_LEN = 144
DEFAULT_MAX_LEN = 540
DEFAULT_PAUSE_CAP = 504
DEFAULT_REFINE_HALF = 18  # +/-50 ms at 360 Hz

@dataclass
class AdaptiveRRConfig:
    """Locked Niroshana-RR single-beat variable-length segmentation parameters (360 Hz)."""

    fs: float = 360.0
    fifo_k: int = 16
    rr_min_init: int = 108  # 0.30 s (200 bpm) physiological lower bound for FIFO init
    rr_max_init: int = 720  # 2.00 s (30 bpm) physiological upper bound for FIFO init
    ratio_low: float = 0.45  # Double-check lower multiplier against mean(FIFO)
    ratio_high: float = 1.45  # Double-check upper multiplier against mean(FIFO)
    rr_cap: int = 504  # 1.40 s cap preventing extreme pauses from inflating window
    alpha_left: float = 0.38  # Pre-R fraction (P-wave + PR + Q)
    alpha_right: float = 0.52  # Post-R fraction (S + ST + T-wave)
    guard_samples: int = 36  # 100 ms clearance from adjacent R_{j-1} and R_{j+1}
    min_len: int = 144  # 0.40 s hard minimum beat length
    max_len: int = 540  # 1.50 s hard maximum beat length
    retrack_patience: int = 3  # Consecutive consistent beats to re-anchor FIFO on sustained rate shift

@dataclass
class RRDetection:
    """One beat window and its RR context."""

    r_target: int
    rr_pre: int
    rr_post: int
    rr: int
    cbar_before: float
    cbar_after: float
    status: str  # "seed" | "valid" | "short" | "long" | "pause"
    bounds_I: Tuple[int, int]
    bounds_II: Tuple[int, int]
    length: int = 0
    valid_rr: bool = True

    @property
    def r_left(self) -> int:
        """Backwards-compatible alias for the beat centre."""
        return self.r_target

    @property
    def r_right(self) -> int:
        """Backwards-compatible alias (single-beat windows have one R)."""
        return self.r_target


@dataclass
class RRSegmentationResult:
    rpeaks: List[int] = field(default_factory=list)
    intervals: List[int] = field(default_factory=list)
    detections: List[RRDetection] = field(default_factory=list)
    segments_I: List[Tuple[int, int]] = field(default_factory=list)
    segments_II: List[Tuple[int, int]] = field(default_factory=list)
    rr_trace: List[int] = field(default_factory=list)
    status_trace: List[str] = field(default_factory=list)
    cbar_trace: List[float] = field(default_factory=list)
    rr_pre_trace: List[int] = field(default_factory=list)
    rr_post_trace: List[int] = field(default_factory=list)
    length_trace: List[int] = field(default_factory=list)
    cp_min_trace: List[int] = field(default_factory=list)
    cp_max_trace: List[int] = field(default_factory=list)
    omega_trace: List[int] = field(default_factory=list)
    step_trace: List[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def critical_points(self) -> List[int]:
        """Alias used by the original ``score_record`` helper."""
        return self.rpeaks

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for status in self.status_trace:
            counts[status] = counts.get(status, 0) + 1
        return counts


def legacy_rpeak_bounds(
    r: int, cbar: float, eta_delta: float = 0.9, eta_ar: float = 5 / 11
) -> Tuple[int, int]:
    """Original single-beat boundaries (kept for comparison/audit)."""
    left = r - ceil(cbar * eta_delta * eta_ar)
    right = r + ceil(cbar * eta_delta * (1 - eta_ar))
    return int(left), int(right)


def refine_rpeaks_argmax_median(
    signal: np.ndarray,
    peaks: Sequence[int],
    half_window: int = DEFAULT_REFINE_HALF,
) -> np.ndarray:
    """Refine R-peaks to ``argmax |x(t) - median(x)|`` around each anchor.

    The median and the absolute deviation are computed once on the whole
    record, then each annotated R is snapped to the strongest deviation within
    ``+/- half_window`` samples.  Duplicate refined positions are removed.
    """
    x = np.asarray(signal, dtype=np.float32).reshape(-1)
    anchors = np.asarray(peaks, dtype=np.int64).reshape(-1)
    if x.size == 0 or anchors.size == 0:
        return np.empty(0, dtype=np.int64)

    deviation = np.abs(x - float(np.median(x)))
    refined: list[int] = []
    for peak in anchors:
        lo = max(0, int(peak) - int(half_window))
        hi = min(x.size, int(peak) + int(half_window) + 1)
        if hi <= lo:
            continue
        refined.append(lo + int(np.argmax(deviation[lo:hi])))
    if not refined:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.asarray(refined, dtype=np.int64))



class AdaptiveRRIntervalSegmenter:
    """Single-beat adaptive RR-interval segmentation."""

    def __init__(
        self,
        fs: float = DEFAULT_FS,
        *,
        detector_config: Optional[HamiltonTompkinsConfig] = None,
        rpeak_source: Any = None,
        K: int = DEFAULT_K,
        eta_w: float = 0.9,
        eta_of: float = 0.1,
        eta_cmin: float = 0.45,
        eta_cmax: float = 1.45,
        eta_l: float = 0.5,
        eta_r: float = 0.5,
        eta_s: Optional[float] = None,
        eta_delta: float = 0.9,
        eta_ar: float = 5 / 11,
        min_interval_s: float = 0.2,
        max_interval_s: float = 2.0,
        min_len: int = DEFAULT_MIN_LEN,
        max_len: int = DEFAULT_MAX_LEN,
        pause_cap: int = DEFAULT_PAUSE_CAP,
        refine_half: int = DEFAULT_REFINE_HALF,
        refine_anchor: bool = True,
    ):
        if fs <= 0 or K <= 0:
            raise ValueError("fs and K must be > 0")
        if min_len <= 0 or max_len < min_len:
            raise ValueError("Require 0 < min_len <= max_len")
        if pause_cap < min_len:
            raise ValueError("pause_cap must be >= min_len")
        self.fs = float(fs)
        self.detector = HamiltonTompkinsDetector(self.fs, detector_config)
        self.rpeak_source = rpeak_source
        self.K = int(K)
        self.eta_w, self.eta_of = float(eta_w), float(eta_of)
        self.eta_cmin, self.eta_cmax = float(eta_cmin), float(eta_cmax)
        self.eta_l, self.eta_r = float(eta_l), float(eta_r)
        self.eta_s = float(eta_s) if eta_s is not None else 3 * self.eta_w / 11
        self.eta_delta, self.eta_ar = float(eta_delta), float(eta_ar)
        self.min_interval = int(round(min_interval_s * self.fs))
        self.max_interval = int(round(max_interval_s * self.fs))
        self.min_len = int(min_len)
        self.max_len = int(max_len)
        self.pause_cap = int(pause_cap)
        self.refine_half = int(refine_half)
        self.refine_anchor = bool(refine_anchor)

    # ------------------------------------------------------------------ API
    def detect(self, signal: np.ndarray) -> np.ndarray:
        """Return R-peak sample indices from the configured source."""
        if self.rpeak_source is not None:
            result = self.rpeak_source.extract(np.asarray(signal))
            return np.asarray(result.peaks, dtype=np.int64)
        return self.detector.detect(signal, fs=self.fs)

    def segment_signal(
        self,
        signal: np.ndarray,
        *,
        record_id: str | None = None,
    ) -> RRSegmentationResult:
        """Detect/refine R-peaks then cut single-beat adaptive windows."""
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        source_meta: dict[str, Any] = {}
        if self.rpeak_source is not None:
            result = self.rpeak_source.extract(x, record_id=record_id)
            peaks = np.asarray(result.peaks, dtype=np.int64)
            source_meta = dict(result.metadata)
        else:
            peaks = self.detector.detect(x, fs=self.fs)
            source_meta = {
                "source": "detector",
                "detector": self.detector.metadata(),
            }

        if self.refine_anchor and peaks.size:
            peaks = refine_rpeaks_argmax_median(x, peaks, self.refine_half)
            source_meta["anchor_refinement"] = {
                "method": "argmax|x-median|",
                "half_window": self.refine_half,
            }

        seg = self.segment_rpeaks(peaks, len(x))
        seg.metadata = {
            **source_meta,
            "n_samples": int(len(x)),
            "K": self.K,
            "eta_cmin": self.eta_cmin,
            "eta_cmax": self.eta_cmax,
            "eta_l": self.eta_l,
            "eta_r": self.eta_r,
            "min_len": self.min_len,
            "max_len": self.max_len,
            "pause_cap": self.pause_cap,
            "window": "single_beat",
        }
        return seg

    def segment_rpeaks(
        self, rpeaks: Sequence[int], n_samples: Optional[int] = None
    ) -> RRSegmentationResult:
        """Cut one adaptive window around each R-peak.

        ``C-bar`` is the causal moving mean over the last ``K`` capped RR
        intervals.  Pauses are capped before the moving mean; the raw
        ``rr_pre``/``rr_post`` are still reported per beat.
        """
        peaks = np.unique(np.rint(np.asarray(rpeaks, dtype=np.float64)).astype(np.int64))
        if n_samples is None:
            n_samples = int(peaks[-1]) + 1 if peaks.size else 0
        n_samples = int(n_samples)
        res = RRSegmentationResult()
        if peaks.size == 0 or n_samples <= 0:
            return res

        peaks = peaks[(peaks >= 0) & (peaks < n_samples)]
        if peaks.size == 0:
            return res

        n = int(peaks.size)
        rr_raw = np.diff(peaks).astype(np.int64) if n > 1 else np.empty(0, dtype=np.int64)
        rr_eff = np.minimum(rr_raw, self.pause_cap) if rr_raw.size else rr_raw

        # Causal C-bar over the K RR intervals ending at each interval index.
        cbar = np.empty(rr_raw.size, dtype=np.float64)
        for i in range(rr_raw.size):
            lo = max(0, i - self.K + 1)
            cbar[i] = float(np.mean(rr_eff[lo : i + 1]))

        res.rpeaks = [int(p) for p in peaks]
        res.intervals = [int(v) for v in rr_raw]

        for j, r_idx in enumerate(peaks):
            rr_pre = int(rr_raw[j - 1]) if j > 0 else -1
            rr_post = int(rr_raw[j]) if j < rr_raw.size else -1
            rr_pre_eff = min(rr_pre, self.pause_cap) if rr_pre >= 0 else None
            rr_post_eff = min(rr_post, self.pause_cap) if rr_post >= 0 else None

            # C-bar context for this beat: the K intervals ending just before
            # it when available, otherwise the first K intervals of the record.
            if j > 0:
                lo = max(0, j - self.K)
                context = rr_eff[lo:j]
            elif rr_eff.size:
                context = rr_eff[: self.K]
            else:
                context = np.asarray([self.min_len], dtype=np.float64)
            cbar_beat = float(np.mean(context)) if context.size else float(self.min_len)

            # Sliding-window target length, clamped to the WP2 hard gate.
            target = int(round(np.clip(cbar_beat, self.min_len, self.max_len)))
            before = int(round(target * self.eta_l / max(self.eta_l + self.eta_r, 1e-9)))
            start = int(r_idx) - before
            end = start + target

            # Keep the window inside the record, preserving its length when
            # possible by shifting it back inside.
            if start < 0:
                end -= start
                start = 0
            if end > n_samples:
                start -= end - n_samples
                end = n_samples
            start = max(0, start)
            end = min(n_samples, end)

            # Single-beat guard: never cross the midpoints to neighbouring R.
            if j > 0:
                start = max(start, int((peaks[j - 1] + r_idx) // 2))
            if j + 1 < n:
                end = min(end, int((r_idx + peaks[j + 1]) // 2))

            # If the guard shrank the window below the gate, expand around R
            # (overlap is allowed only in this rare short-RR case).
            if end - start < self.min_len:
                start, end = self._expand_around(
                    int(r_idx), self.min_len, n_samples, start, end
                )
            if end - start > self.max_len:
                end = start + self.max_len

            length = int(end - start)
            span = (int(start), int(end))

            # Double-check every RR against [0.45, 1.45] * C-bar.
            checks: list[bool] = []
            if rr_pre >= 0:
                checks.append(self.eta_cmin * cbar_beat <= rr_pre <= self.eta_cmax * cbar_beat)
            if rr_post >= 0:
                checks.append(self.eta_cmin * cbar_beat <= rr_post <= self.eta_cmax * cbar_beat)
            valid_rr = all(checks) if checks else True

            if rr_pre < 0 and rr_post < 0:
                status = "seed"
            elif not valid_rr:
                status = "pause" if max(rr_pre, rr_post) > self.eta_cmax * cbar_beat else "short"
            else:
                status = "valid"

            det = RRDetection(
                r_idx=int(r_idx),
                rr_pre=rr_pre,
                rr_post=rr_post,
                rr=int(rr_post if rr_post >= 0 else rr_pre),
                cbar_before=float(cbar_beat),
                cbar_after=float(cbar_beat),
                status=status,
                bounds_I=span,
                bounds_II=span,
                length=length,
                valid_rr=bool(valid_rr),
            )
            res.detections.append(det)
            res.segments_I.append(span)
            res.segments_II.append(span)
            res.rr_trace.append(det.rr)
            res.status_trace.append(status)
            res.cbar_trace.append(float(cbar_beat))
            res.rr_pre_trace.append(int(rr_pre))
            res.rr_post_trace.append(int(rr_post))
            res.length_trace.append(length)
            cp_min = int(ceil(cbar_beat * self.eta_cmin))
            cp_max = int(ceil(cbar_beat * self.eta_cmax))
            res.cp_min_trace.append(cp_min)
            res.cp_max_trace.append(cp_max)
            res.omega_trace.append(int(ceil(cbar_beat * self.eta_w)))
            res.step_trace.append(int(ceil(cbar_beat * self.eta_s)))

        return res

    # --------------------------------------------------------------- helper
    @staticmethod
    def _expand_around(
        r_idx: int, min_len: int, n_samples: int, start: int, end: int
    ) -> Tuple[int, int]:
        """Expand ``[start, end)`` around ``r_idx`` until it reaches ``min_len``."""
        length = end - start
        need = max(0, min_len - length)
        start = max(0, start - need // 2)
        end = min(n_samples, start + min_len)
        if end - start < min_len:
            start = max(0, end - min_len)
        return int(start), int(end)

    def _bounds(
        self,
        r_left: int,
        r_right: int,
        cbar: float,
        n_samples: int,
        *,
        prev_peak: int | None = None,
        next_peak: int | None = None,
    ) -> Tuple[int, int]:
        """Legacy two-boundary helper retained for external callers."""
        start = max(0, r_left - int(ceil(self.eta_l * cbar)))
        end = min(n_samples, r_right + int(ceil(self.eta_r * cbar)))
        if prev_peak is not None:
            start = max(start, int(prev_peak) + 1)
        if next_peak is not None:
            end = min(end, int(next_peak))
        return int(start), int(end)


class AdaptiveRRWindower(BaseWindower):
    """Adapter exposing :class:`AdaptiveRRIntervalSegmenter` as a windower."""

    def __init__(
        self,
        segmenter: AdaptiveRRIntervalSegmenter,
        method: str = "II",
    ):
        if method not in {"I", "II"}:
            raise ValueError("method must be 'I' or 'II'")
        self.segmenter = segmenter
        self.method = method

    def apply(
        self,
        signals: np.ndarray,
        rpeaks: Optional[Sequence[int]] = None,
        *,
        record_id: str | None = None,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Cut a record into variable-length single-beat windows."""
        arr = np.asarray(signals, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"signals must be (T, leads), got {arr.shape}")

        if rpeaks is None:
            res = self.segmenter.segment_signal(arr[:, 0], record_id=record_id)
        else:
            peaks = np.asarray(rpeaks, dtype=np.int64)
            if self.segmenter.refine_anchor and peaks.size:
                peaks = refine_rpeaks_argmax_median(
                    arr[:, 0], peaks, self.segmenter.refine_half
                )
            res = self.segmenter.segment_rpeaks(peaks, len(arr))
        self._last_result = res
        spans = res.segments_I if self.method == "I" else res.segments_II
        spans = [(int(s), int(e)) for s, e in spans if e > s]
        if not spans:
            return np.empty((0,), dtype=object), []

        out = np.empty(len(spans), dtype=object)
        for i, (s, e) in enumerate(spans):
            out[i] = arr[s:e].astype(np.float32)
        return out, spans

    def last_result(self) -> RRSegmentationResult | None:
        return getattr(self, "_last_result", None)


# Aliases kept for compatibility with the original module names.
RRintervalAdaptiveWindowing = AdaptiveRRWindower
AdaptiveRRintervalWindowing = AdaptiveRRWindower




def _init_rr_fifo(r_peaks: np.ndarray, cfg: AdaptiveRRConfig) -> deque:
    """Initialize K-element FIFO buffer from early physiological RR intervals."""
    rr_fifo: deque = deque(maxlen=cfg.fifo_k)
    if len(r_peaks) >= 2:
        all_rr = np.diff(r_peaks)
        phys_rr = all_rr[(all_rr >= cfg.rr_min_init) & (all_rr <= cfg.rr_max_init)]
        if len(phys_rr) > 0:
            for val in phys_rr[: cfg.fifo_k]:
                rr_fifo.append(float(val))
        else:
            med_rr = float(np.clip(np.median(all_rr), cfg.rr_min_init, cfg.rr_cap))
            rr_fifo.append(med_rr)
    else:
        # Fallback to 75 bpm (0.80 s = 288 samples @ 360 Hz)
        rr_fifo.append(float(round(0.80 * cfg.fs)))
    return rr_fifo

def _count_neighbor_r_peaks(
    r_peaks: np.ndarray, beat_idx: int, start: int, end: int
) -> int:
    """Count how many OTHER R-peaks (k != beat_idx) fall inside [start, end)."""
    left_pos = int(np.searchsorted(r_peaks, start, side="left"))
    right_pos = int(np.searchsorted(r_peaks, end, side="left"))
    count = max(right_pos - left_pos, 0)
    if left_pos <= beat_idx < right_pos:
        count -= 1
    return max(count, 0)

def segment_adaptive_rr(
    signal: np.ndarray,
    r_peaks: Sequence[int],
    y_binary: Optional[Sequence[int]] = None,
    y_aami: Optional[Sequence[Any]] = None,
    keep_mask: Optional[Sequence[bool]] = None,
    record_id: Optional[Any] = None,
    cfg: Optional[AdaptiveRRConfig] = None,
) -> Dict[str, Any]:
    """
    Segment one already-filtered & normalized 1D ECG recording into variable-length
    single beats L_j in [144, 540] using the adapted Niroshana-RR algorithm.

    Args:
        signal: Preprocessed 1D ECG waveform (already filtered & normalized).
        r_peaks: Sorted 1D array of ALL cardiac R-peak sample indices in the record
                 (keep all true beats here so inter-beat RR timing is exact!).
        y_binary: Optional binary labels (0=Normal, 1=Abnormal) aligned with `r_peaks`.
        y_aami: Optional AAMI labels ('N','S','V','F','Q' or ints) aligned with `r_peaks`.
        keep_mask: Optional bool mask aligned with `r_peaks` selecting which beats to
                   export (e.g., True for AAMI N/S/V/F and False for Q) while still using
                   all cardiac R-peaks for exact FIFO RR estimation and neighbor guards.
        record_id: Optional record identifier (e.g. '101', '202', '232').
        cfg: AdaptiveRRConfig (uses locked defaults if None).

    Returns:
        Dict with `beats` (list of 1D float32 arrays), `lengths`, `r_idx`, `r_ratio`,
        `starts`, `ends`, `source_peak_indices`, optional `y_binary`/`y_aami`/`record_ids`,
        and `stats` (comprehensive diagnostic counters).
    """
    cfg = cfg or AdaptiveRRConfig()
    sig = np.asarray(signal, dtype=np.float32).reshape(-1)
    n_sig = len(sig)
    peaks = np.asarray(r_peaks, dtype=np.int64).reshape(-1)
    n_peaks = len(peaks)

    if n_peaks > 1 and not bool(np.all(np.diff(peaks) > 0)):
        raise ValueError("`r_peaks` must be strictly increasing sample indices.")

    y_bin_in = np.asarray(y_binary, dtype=np.int64).reshape(-1) if y_binary is not None else None
    y_aami_in = np.asarray(y_aami).reshape(-1) if y_aami is not None else None
    keep_in = np.asarray(keep_mask, dtype=bool).reshape(-1) if keep_mask is not None else None

    for name, arr in (("y_binary", y_bin_in), ("y_aami", y_aami_in), ("keep_mask", keep_in)):
        if arr is not None and len(arr) != n_peaks:
            raise ValueError(f"Length mismatch: `r_peaks` has {n_peaks}, `{name}` has {len(arr)}.")

    rr_fifo = _init_rr_fifo(peaks, cfg)
    pending_shift: List[float] = []

    beats: List[np.ndarray] = []
    lengths_out: List[int] = []
    r_idx_out: List[int] = []
    r_ratio_out: List[float] = []
    starts_out: List[int] = []
    ends_out: List[int] = []
    src_idx_out: List[int] = []
    y_bin_out: List[int] = []
    y_aami_out: List[Any] = []
    rec_out: List[Any] = []

    n_filtered_mask = 0
    n_dropped_boundary = 0
    n_dropped_too_short = 0
    n_fifo_outliers = 0
    n_fifo_rate_retracks = 0
    n_guard_clamps = 0
    n_min_len_expansions = 0
    n_max_len_trims = 0
    n_neighbor_contaminated = 0

    frac_l = cfg.alpha_left / (cfg.alpha_left + cfg.alpha_right)

    for j in range(n_peaks):
        r_cur = int(peaks[j])
        rr_mean = float(np.mean(rr_fifo))
        lo_bound = cfg.ratio_low * rr_mean
        hi_bound = cfg.ratio_high * rr_mean

        rr_prev = int(r_cur - peaks[j - 1]) if j > 0 else None
        rr_next = int(peaks[j + 1] - r_cur) if (j + 1) < n_peaks else None

        # Double-check backward RR interval against [0.45, 1.45] * RR_mean
        prev_ok = (rr_prev is not None) and (lo_bound <= rr_prev <= hi_bound)
        if rr_prev is not None:
            if prev_ok:
                rr_fifo.append(float(rr_prev))
                pending_shift.clear()
            else:
                n_fifo_outliers += 1
                # Track sustained physiological rate transitions (e.g., tachy <-> brady)
                # without letting isolated ectopic couplets or extreme pauses corrupt FIFO
                if cfg.rr_min_init <= rr_prev <= cfg.rr_max_init:
                    pending_shift.append(float(rr_prev))
                    if len(pending_shift) >= cfg.retrack_patience:
                        med_p = float(np.median(pending_shift))
                        if all(0.65 * med_p <= v <= 1.35 * med_p for v in pending_shift):
                            rr_fifo.clear()
                            for v in pending_shift:
                                rr_fifo.append(v)
                            pending_shift.clear()
                            n_fifo_rate_retracks += 1
                            rr_mean = float(np.mean(rr_fifo))
                            lo_bound = cfg.ratio_low * rr_mean
                            hi_bound = cfg.ratio_high * rr_mean
                            prev_ok = lo_bound <= rr_prev <= hi_bound
                        else:
                            # Inconsistent couplet (e.g. PVC + compensatory pause): slide window
                            pending_shift.pop(0)
                else:
                    pending_shift.clear()

        next_ok = (rr_next is not None) and (lo_bound <= rr_next <= hi_bound)

        # Determine capped effective left/right RR scales without letting pauses explode span
        rr_left_eff = float(min(rr_prev if prev_ok else rr_mean, cfg.rr_cap))
        rr_right_eff = float(min(rr_next if next_ok else rr_mean, cfg.rr_cap))

        # Skip exporting non-target beats AFTER updating FIFO so rhythm history stays exact
        if keep_in is not None and not bool(keep_in[j]):
            n_filtered_mask += 1
            continue

        left_span = int(round(cfg.alpha_left * rr_left_eff))
        right_span = int(round(cfg.alpha_right * rr_right_eff))
        start = r_cur - left_span
        end = r_cur + right_span

        # Neighbor R-peak guard bounds (zero adjacent QRS contamination)
        guard_left = (int(peaks[j - 1]) + cfg.guard_samples) if j > 0 else 0
        guard_right = (int(peaks[j + 1]) - cfg.guard_samples) if (j + 1) < n_peaks else n_sig

        if j > 0 and start < guard_left:
            start = guard_left
            n_guard_clamps += 1
        if (j + 1) < n_peaks and end > guard_right:
            end = guard_right
            n_guard_clamps += 1

        # Reject segments truncated by recording boundaries
        if start < 0 or end > n_sig:
            n_dropped_boundary += 1
            continue

        # Guard-safe proportional expansion if rapid tachycardia dips slightly below min_len
        seg_len = end - start
        if seg_len < cfg.min_len:
            need = cfg.min_len - seg_len
            max_add_l = max(0, start - max(0, guard_left))
            max_add_r = max(0, min(n_sig, guard_right) - end)
            if (max_add_l + max_add_r) >= need:
                add_l = min(max_add_l, int(round(need * frac_l)))
                add_r = min(max_add_r, need - add_l)
                # Spill remaining samples to whichever side still has guard-free room
                rem = need - (add_l + add_r)
                if rem > 0 and (max_add_l - add_l) > 0:
                    extra = min(rem, max_add_l - add_l)
                    add_l += extra
                    rem -= extra
                if rem > 0 and (max_add_r - add_r) > 0:
                    extra = min(rem, max_add_r - add_r)
                    add_r += extra
                    rem -= extra
                start -= add_l
                end += add_r
                seg_len = end - start
                n_min_len_expansions += 1

        # Enforce upper length cap while keeping R-peak proportionally anchored
        if seg_len > cfg.max_len:
            excess = seg_len - cfg.max_len
            trim_l = int(round(excess * frac_l))
            trim_r = excess - trim_l
            start += trim_l
            end -= trim_r
            seg_len = end - start
            n_max_len_trims += 1

        # Enforce minimum valid beat length and valid R-peak containment
        r_local = r_cur - start
        if seg_len < cfg.min_len or not (0 < r_local < seg_len):
            n_dropped_too_short += 1
            continue

        if _count_neighbor_r_peaks(peaks, j, start, end) > 0:
            n_neighbor_contaminated += 1

        beat = sig[start:end].copy()
        beats.append(beat)
        lengths_out.append(int(seg_len))
        r_idx_out.append(int(r_local))
        r_ratio_out.append(float(r_local / seg_len))
        starts_out.append(int(start))
        ends_out.append(int(end))
        src_idx_out.append(int(j))
        if y_bin_in is not None:
            y_bin_out.append(int(y_bin_in[j]))
        if y_aami_in is not None:
            y_aami_out.append(y_aami_in[j])
        if record_id is not None:
            rec_out.append(record_id)

    lens_arr = np.asarray(lengths_out, dtype=np.int32)
    r_idx_arr = np.asarray(r_idx_out, dtype=np.int32)
    r_ratio_arr = np.asarray(r_ratio_out, dtype=np.float32)

    stats = {
        "method": "adaptive_rr",
        "record_id": record_id,
        "n_input_rpeaks": int(n_peaks),
        "n_kept": int(len(beats)),
        "n_filtered_by_keep_mask": int(n_filtered_mask),
        "n_dropped_boundary": int(n_dropped_boundary),
        "n_dropped_too_short": int(n_dropped_too_short),
        "n_fifo_outliers_rejected": int(n_fifo_outliers),
        "n_fifo_rate_retracks": int(n_fifo_rate_retracks),
        "n_neighbor_guard_clamps": int(n_guard_clamps),
        "n_min_len_expansions": int(n_min_len_expansions),
        "n_max_len_trims": int(n_max_len_trims),
        "neighbor_rpeak_contamination_pct": (
            round(100.0 * n_neighbor_contaminated / len(beats), 4) if len(beats) > 0 else 0.0
        ),
        "len_min": int(lens_arr.min()) if len(lens_arr) else 0,
        "len_median": float(np.median(lens_arr)) if len(lens_arr) else 0.0,
        "len_p95": float(np.percentile(lens_arr, 95)) if len(lens_arr) else 0.0,
        "len_max": int(lens_arr.max()) if len(lens_arr) else 0,
        "r_ratio_mean": round(float(r_ratio_arr.mean()), 4) if len(r_ratio_arr) else 0.0,
        "r_ratio_std": round(float(r_ratio_arr.std()), 4) if len(r_ratio_arr) else 0.0,
    }

    return {
        "beats": beats,
        "lengths": lens_arr,
        "r_idx": r_idx_arr,
        "r_ratio": r_ratio_arr,
        "starts": np.asarray(starts_out, dtype=np.int64),
        "ends": np.asarray(ends_out, dtype=np.int64),
        "source_peak_indices": np.asarray(src_idx_out, dtype=np.int64),
        "y_binary": np.asarray(y_bin_out, dtype=np.int64) if y_bin_in is not None else None,
        "y_aami": np.asarray(y_aami_out) if y_aami_in is not None else None,
        "record_ids": np.asarray(rec_out) if record_id is not None else None,
        "stats": stats,
    }

