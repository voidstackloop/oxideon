//! Engine methods reachable from Python with user-sized integers: extreme inputs must return an error (or the exact
//! answer), never panic on overflow (the release profile keeps overflow checks on).
use oxideon_engines::physics::kane_lubensky_topological_mechanics::KaneLubenskyIsostaticEngine;
use oxideon_engines::science::caspt2_dmrg_multireference::MultireferenceCasEngine;
use oxideon_engines::science::drinfeld_shtukas_function_field::DrinfeldShtukaLanglandsEngine;
use oxideon_engines::science::ehrhart_macdonald_polytope::EhrhartMacdonaldPolytopeEngine;
use oxideon_engines::science::etale_cohomology::EtaleWeilZetaEngine;
use oxideon_engines::science::gilbert_lynch_cap_pacelc::GilbertLynchPacelcTheorem;
use oxideon_engines::science::iwasawa_theory::IwasawaMainConjectureEngine;
use oxideon_engines::science::mikhalkin_tropical_bezout::MikhalkinTropicalGeometryEngine;
use oxideon_engines::science::seiberg_witten::SeibergWittenMonopoleEngine;

#[test]
fn ehrhart_small_polygon_and_huge_dilation() {
    // unit lattice triangle: 2A = 1, b = 3, no interior points (Pick); 2A t^2 - b t is negative at t = 1
    let tri = EhrhartMacdonaldPolytopeEngine::new(1, 3).unwrap();
    assert_eq!(tri.ehrhart_closed_and_interior_counts(1).unwrap(), (3, 0));
    assert_eq!(tri.ehrhart_closed_and_interior_counts(2).unwrap(), (6, 0));
    assert!(tri.ehrhart_closed_and_interior_counts(u64::MAX).is_err());
}

#[test]
fn etale_point_counts_exact_and_overflow_is_an_error() {
    // y^2 = x^3 + x + 1 over F_5 has 9 points: a1 = -3; #E(F_25) = 1 + 25 - (a1^2 - 2q) = 27
    let e = EtaleWeilZetaEngine::new(5, 9).unwrap();
    assert_eq!(e.rational_point_count(2).unwrap(), 27);
    let big = EtaleWeilZetaEngine::new(1 << 40, 1 << 40).unwrap();
    assert!(big.rational_point_count(20).is_err());
    assert!(EtaleWeilZetaEngine::new(u64::MAX, 2).is_err());
}

#[test]
fn methods_with_products_error_instead_of_panicking() {
    let iw = IwasawaMainConjectureEngine::new(37, 1, 1, 0).unwrap();
    assert_eq!(iw.class_number_p_valuation(1).unwrap(), 38);
    assert!(iw.class_number_p_valuation(u32::MAX).is_err());

    let ds = DrinfeldShtukaLanglandsEngine::new(3, 5).unwrap(); // (r - 1) n = 2 n overflows
    assert!(ds.shtuka_moduli_dimension(usize::MAX).is_err());

    let mk = MikhalkinTropicalGeometryEngine::new(3).unwrap();
    assert!(mk.genus_bezout_and_tropical_eval(usize::MAX, &[0.0], 1.0).is_err());

    let kl = KaneLubenskyIsostaticEngine::new(2);
    assert!(kl.maxwell_calladine_index(usize::MAX, 0).is_err());
    assert_eq!(kl.maxwell_calladine_index(100, 200).unwrap(), (0, true));

    let q = GilbertLynchPacelcTheorem::new(usize::MAX).unwrap();
    assert!(q.verify_strong_quorum(usize::MAX, usize::MAX).is_err());
    assert_eq!(GilbertLynchPacelcTheorem::new(5).unwrap().verify_strong_quorum(3, 3).unwrap(), (1, true, true));

    assert!(MultireferenceCasEngine::singlet_weyl_csf_dimension(2, u64::MAX).is_err());
}

#[test]
fn adjunction_inequality_is_exact_at_i64_extremes() {
    let _ = SeibergWittenMonopoleEngine::new();
    assert!(SeibergWittenMonopoleEngine::satisfies_adjunction_inequality(i64::MAX, 0, i64::MIN + 1));
    assert!(!SeibergWittenMonopoleEngine::satisfies_adjunction_inequality(2, 0, i64::MIN));
}
