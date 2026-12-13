
def test_mapping():
    assert {k for k, v in AAMI_MAP.items() if v == "N"} == set("NLRej")
    assert {k for k, v in AAMI_MAP.items() if v == "S"} == set("AaJS")
    assert {k for k, v in AAMI_MAP.items() if v == "V"} == set("VE")
    assert {k for k, v in AAMI_MAP.items() if v == "F"} == {"F"}
    assert {k for k, v in AAMI_MAP.items() if v == "Q"} == set("/fQ")
    assert set(AAMI_MAP.values()) == set(CLASSES)

# i/o
def test_lead_selected_by_name_record_114(synth_dir):
    raw = wfdb.rdrecord(f"{synth_dir}/114")
    assert raw.sig_name == ["V5", "MLII"]              # fixture đảo thứ tự như MIT-BIH thật
    d = load_record(synth_dir, 114, "MLII", 360)
    assert np.allclose(d.signal, raw.p_signal[:, 1])    # lấy kênh MLII (chỉ số 1)
    assert not np.allclose(d.signal, raw.p_signal[:, 0])
    d2 = load_record(synth_dir, 100, "MLII", 360)
    assert np.allclose(d2.signal, wfdb.rdrecord(f"{synth_dir}/100").p_signal[:, 0])


def test_missing_lead_raises(synth_dir):
    with pytest.raises(ValueError, match="MLII"):
        load_record(synth_dir, 102, "MLII", 360)


def test_only_beats_kept(synth_dir):
    d = load_record(synth_dir, 100, "MLII", 360)
    assert not (set(d.beat_symbols.tolist()) & set("+~|!"))
    assert set(d.beat_classes.tolist()) <= set("NSVFQ")


def test_segments_shape_range_center_and_boundary(synth_dir, dcfg):
    d = load_record(synth_dir, 100, "MLII", 360)
    xn, _ = normalize_record(bandpass_filter(d.signal, dcfg), dcfg)
    segs, keep = extract_fixed_segments(xn, d.beat_samples, dcfg)
    assert segs.shape == (keep.sum(), 512) and segs.dtype == np.float32
    assert np.isfinite(segs).all() and segs.min() >= 0 and segs.max() <= 1
    assert np.array_equal(segs[:, 256], xn[d.beat_samples[keep]].astype(np.float32))
    # cửa sổ vượt biên bị bỏ
    r = d.beat_samples
    assert not keep[(r - 256 < 0) | (r + 256 > len(xn))].any()
    assert keep[(r - 256 >= 0) & (r + 256 <= len(xn))].all()
    # beat đầu (r~180) và cuối record phải bị bỏ
    assert (~keep).sum() >= 1


def test_build_arrays_and_no_patient_leak(dcfg):
    split = build_split(dcfg, seed=0)
    sets = {n: build_arrays(getattr(split, n), dcfg)[0] for n in ("gen_train", "gen_val", "test")}
    check_segment_patients(sets, split)
    assert not set(sets["gen_train"].patient) & set(sets["test"].patient)
    assert 107 not in sets["gen_train"].record and 217 not in sets["test"].record  # paced bị loại dù có MLII
    assert 202 not in sets["test"].record
    assert sum(class_distribution(sets["gen_train"]).values()) == len(sets["gen_train"].x)


#metric

def _fake_beats(n, rng, width=8.0):
    t = np.arange(512)
    return (np.exp(-0.5 * ((t - 256) / width) ** 2)[None, :] + 0.02 * rng.standard_normal((n, 512))).astype(np.float32)


def test_identical_sets_zero_psd_and_small_mmd():
    rng = np.random.default_rng(0)
    a = _fake_beats(200, rng)
    assert psd_distance(a, a, CFG) == 0.0
    r = evaluate_generation(a, _fake_beats(200, rng), CFG)
    assert abs(r["mmd2_morph"]) < 0.05


def test_different_distributions_have_larger_distance():
    rng = np.random.default_rng(0)
    real, same, other = _fake_beats(200, rng), _fake_beats(200, rng), _fake_beats(200, rng, width=30.0)
    assert psd_distance(real, other, CFG) > 5 * psd_distance(real, same, CFG)
    assert evaluate_generation(real, other, CFG)["mmd2_morph"] > evaluate_generation(real, same, CFG)["mmd2_morph"]


def test_mmd_nonneg_for_shifted_gaussians():
    rng = np.random.default_rng(1)
    assert mmd2_rbf(rng.normal(size=(100, 3)), rng.normal(size=(100, 3)) + 3.0) > 0.3


# preprocess

def _gain(cfg, f_hz, n=36000):
    t = np.arange(n) / cfg.fs
    y = bandpass_filter(np.sin(2 * np.pi * f_hz * t), cfg)
    mid = slice(n // 4, 3 * n // 4)  # tránh biên
    return np.sqrt(np.mean(y[mid] ** 2) / np.mean(np.sin(2 * np.pi * f_hz * t[mid]) ** 2))


def test_frequency_response_passband_and_stopband():
    cfg = DataConfig()
    assert 0.97 < _gain(cfg, 10.0) < 1.03            # thông dải giữa
    assert _gain(cfg, 0.05) < 0.01                   # chặn baseline wander
    assert _gain(cfg, 120.0) < 0.01                  # chặn tần số cao
    # tại tần số cắt: sosfiltfilt => |H|^2 ~ 0.5 (-6 dB), KHÔNG phải 0.707
    assert 0.4 < _gain(cfg, 40.0) < 0.6
    assert 0.4 < _gain(cfg, 0.5, n=72000) < 0.6


def test_zero_phase_keeps_peak_position():
    cfg = DataConfig()
    n = 7200
    x = np.zeros(n)
    t = np.arange(n)
    x += np.exp(-0.5 * ((t - 3600) / 4.0) ** 2)
    assert np.argmax(bandpass_filter(x, cfg)) == 3600


def test_sos_is_stable():
    sos = design_bandpass(DataConfig())
    z, p, k = signal.sos2zpk(sos)
    assert np.all(np.abs(p) < 1)


def test_normalize_range_and_stats():
    cfg = DataConfig()
    x = np.random.default_rng(0).normal(size=10000) * 3 + 5
    xn, st = normalize_record(x, cfg)
    assert xn.min() == 0.0 and xn.max() == 1.0 and np.isfinite(xn).all()
    assert st.hi > st.lo
    with pytest.raises(ValueError):
        normalize_record(np.ones(100), cfg)

# split 

def test_ds_sizes_and_disjoint_records():
    assert len(DS1) == 22 and len(DS2) == 22
    assert not set(DS1) & set(DS2)
    assert not set(DS1 + DS2) & {102, 104, 107, 217}
    assert len(set(DS1 + DS2)) + 4 == 48


def test_patient_id_201_202_same():
    assert patient_id(201) == patient_id(202) == "p201"
    assert patient_id(100) == "p100"


def test_default_drops_202_and_is_disjoint():
    s = build_split(DataConfig(), seed=0)
    assert 202 not in s.test and s.excluded["same_patient_as_ds1"] == (202,)
    check_patient_disjoint(s)
    assert not s.patients("gen_train") & s.patients("gen_val")
    assert len(s.gen_val) == 4 and len(s.gen_train) == 18 and len(s.test) == 21


def test_split_is_deterministic():
    assert build_split(DataConfig(), 7) == build_split(DataConfig(), 7)


def test_original_ds2_reports_known_overlap():
    s = build_split(replace(DataConfig(), use_original_ds2=True), seed=0)
    assert 202 in s.test and s.known_overlap == frozenset({"p201"})


def test_leak_is_detected_by_patient_not_record():
    # 201 ở train, 202 ở test: khác record id nhưng cùng bệnh nhân -> PHẢI bị bắt
    bad = Split((201,), (101,), (202,), {}, frozenset())
    with pytest.raises(AssertionError, match="p201"):
        check_patient_disjoint(bad)
    # cùng bệnh nhân nhưng được khai báo known_overlap thì cho qua
    check_patient_disjoint(Split((201,), (101,), (202,), {}, frozenset({"p201"})))



def test_every_stage2_stub_raises_not_implemented():
    z = np.zeros((2, 512), dtype=np.float32)
    calls = [
        lambda: segmentation.candidate_segments_from_rr(z[0], np.array([1]), "x"),
        lambda: segmentation.standardize_length(z[0], 512),
        lambda: segmentation.rr_plausibility_gate(0.8, 0.8),
        lambda: segmentation.jittered_fixed_segments(z[0], np.array([1]), 10),
        lambda: validity.grouped_kfold_by_patient([1], {}),
        lambda: validity.mix_nstdb_noise(z, "bw", [6.0]),
        lambda: validity.heuristic_hard_negatives(z),
        lambda: validity.train_validity_cnn_kfold({}, []),
        lambda: batching.GroupAwareBatchSampler([0], 1, 0),
        lambda: evaluation.train_context_encoder(z),
        lambda: evaluation.context_fid(z, z),
        lambda: evaluation.precision_recall_density_coverage(z, z),
        lambda: evaluation.nearest_neighbor_memorization(z, z),
        lambda: evaluation.valid_rate(z, []),
        lambda: labeling_downstream.train_aami_classifier(z, z),
        lambda: labeling_downstream.pseudo_label(z, None, 0.9),
        lambda: labeling_downstream.tstr(z, z, z, z),
        lambda: labeling_downstream.trts(z, z, z, z),
        lambda: labeling_downstream.augmentation_experiment(z, z, z, z, z, z),
    ]
    for c in calls:
        with pytest.raises(NotImplementedError):
            c()


def test_stage1_does_not_import_stage2():
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "ecggen"
    for p in src.glob("*.py"):
        assert "stage2" not in p.read_text().replace("stage2/", ""), p

