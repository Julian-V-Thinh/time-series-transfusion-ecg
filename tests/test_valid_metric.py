
# def test_mmd_numerical_verification():
#     rng = np.random.default_rng(42)
#
#     N = 128
#     T = 64
#     C = 1
#
#     # 1. Real distribution: Gaussian
#     real = rng.normal(
#         loc=0.0,
#         scale=1.0,
#         size=(N, T, C)
#     ).astype(np.float32)
#
#     # 2. Identical dataset
#     identical = real.copy()
#
#     # 3. Slight perturbation
#     near = real + rng.normal(
#         0.0, 0.01, size=real.shape
#     ).astype(np.float32)
#
#     # 4. Shifted distribution
#     shifted = real + 2.0
#
#     # 5. Different variance
#     high_variance = real * 3.0
#
#     # 6. Independent samples from the same distribution
#     same_distribution = rng.normal(
#         loc=0.0,
#         scale=1.0,
#         size=(N, T, C)
#     ).astype(np.float32)
#
#     # Run actual implementation
#     results = {
#         "identical": compute_mmd(real, identical),
#         "near": compute_mmd(real, near),
#         "shifted": compute_mmd(real, shifted),
#         "high_variance": compute_mmd(real, high_variance),
#         "same_distribution": compute_mmd(real, same_distribution),
#     }
#
#     for name, value in results.items():
#         print(f"{name:20s}: {value:.10f}")
#
#     # Assertions
#     assert np.isfinite(list(results.values())).all(), \
#         "MMD returned NaN or Inf"
#
#     assert results["identical"] >= -1e-6, \
#         "MMD should not be significantly negative"
#
#     assert results["identical"] < 1e-5, \
#         "Identical datasets should have approximately zero MMD"
#
#     assert results["near"] < results["shifted"], \
#         "Near distributions should be closer than shifted distributions"
#
#     assert results["identical"] <= results["near"] + 1e-6, \
#         "Identical data should not have greater MMD than perturbed data"
#
#     print("\nAll numerical verification tests passed.")
#
#
# def test_mmd_input_and_properties():
#     rng = np.random.default_rng(123)
#
#     X = rng.normal(size=(64, 128)).astype(np.float32)
#     Y = X + 0.1
#
#     # A. Check _as_3d
#     X3 = _as_3d(X, "X")
#
#     assert X3.shape == (64, 128, 1)
#     assert X3.dtype == np.float32
#
#     # B. Rank-2 and equivalent rank-3 inputs
#     mmd_2d = compute_mmd(X, Y)
#     mmd_3d = compute_mmd(X[..., None], Y[..., None])
#
#     np.testing.assert_allclose(
#         mmd_2d, mmd_3d, rtol=1e-5, atol=1e-7
#     )
#
#     # C. Direct TSGM vs your wrapper
#     direct = tsgm.metrics.MMDMetric()
#     direct_result = float(direct(X3, _as_3d(Y)))
#
#     wrapper_result = compute_mmd(X, Y)
#
#     np.testing.assert_allclose(
#         wrapper_result,
#         direct_result,
#         rtol=1e-5,
#         atol=1e-7
#     )
#
#     # D. Symmetry
#     forward = compute_mmd(X, Y)
#     backward = compute_mmd(Y, X)
#
#     np.testing.assert_allclose(
#         forward, backward, rtol=1e-5, atol=1e-7
#     )
#
#     print("Input and API verification passed successfully.")
