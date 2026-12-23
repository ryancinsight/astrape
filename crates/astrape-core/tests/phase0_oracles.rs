//! Phase 0 independent analytical & discrete-identity oracles for Astrape.

use aequitas::systems::si::quantities::{
    ElectricFieldStrength, ElectricalConductivity, Length, MagneticFluxDensity,
    MagneticFluxDensityRate, Time,
};
use astrape::{AstrapeError, YeeMaxwell};
use horae::integration::partitioned::PartitionedSystem;
use proteus::OhmicMedium;

fn vacuum_box(cells: [usize; 3], spacing: [f64; 3]) -> YeeMaxwell<f64> {
    YeeMaxwell::new(cells, spacing.map(Length::from_base), OhmicMedium::vacuum()).unwrap()
}

fn dot(a: &[Vec<f64>; 3], b: &[Vec<f64>; 3]) -> f64 {
    a.iter()
        .zip(b.iter())
        .flat_map(|(x, y)| x.iter().zip(y.iter()))
        .map(|(u, v)| u * v)
        .sum()
}

#[test]
fn rejects_invalid_layout_and_cfl_violations() {
    let spacing = [1e-3, 1e-3, 1e-3].map(Length::from_base);
    assert_eq!(
        YeeMaxwell::new([0, 4, 4], spacing, OhmicMedium::vacuum()).unwrap_err(),
        AstrapeError::InvalidLayout
    );

    let op = vacuum_box([8, 8, 8], [1e-3, 1e-3, 1e-3]);
    let limit = op.cfl_limit().into_base();
    assert!(op.validate_dt(Time::from_base(0.5 * limit)).is_ok());
    assert_eq!(
        op.validate_dt(Time::from_base(1.01 * limit)),
        Err(AstrapeError::InvalidTimestep)
    );
    assert_eq!(
        op.validate_dt(Time::from_base(0.0)),
        Err(AstrapeError::InvalidTimestep)
    );
    assert_eq!(
        op.validate_dt(Time::from_base(f64::NAN)),
        Err(AstrapeError::InvalidTimestep)
    );
}

#[test]
fn discrete_adjoint_and_divergence_of_curl_hold() {
    let op = vacuum_box([5, 4, 6], [1.0, 1.3, 0.8]);
    let mut f = op.zero_fields();
    let mut curl_e = op.zero_fields().b;
    let mut ct_b = op.zero_fields().e;

    for axis in 0..3 {
        for (i, v) in f.e[axis].iter_mut().enumerate() {
            *v = ((i * 17 + axis * 31) as f64 * 0.13).sin();
        }
        for (i, v) in f.b[axis].iter_mut().enumerate() {
            *v = ((i * 23 + axis * 19) as f64 * 0.11).cos();
        }
    }

    let [c0, c1, c2] = &mut curl_e;
    op.curl_e(
        [&f.e[0], &f.e[1], &f.e[2]],
        [&mut c0[..], &mut c1[..], &mut c2[..]],
    )
    .unwrap();
    let [t0, t1, t2] = &mut ct_b;
    op.curl_transpose_b(
        [&f.b[0], &f.b[1], &f.b[2]],
        [&mut t0[..], &mut t1[..], &mut t2[..]],
    )
    .unwrap();

    let lhs = dot(&curl_e, &f.b);
    let rhs = dot(&f.e, &ct_b);
    let scale = lhs.abs().max(rhs.abs()).max(1.0);
    assert!(
        (lhs - rhs).abs() < 1e-12 * scale,
        "adjoint mismatch: lhs={lhs}, rhs={rhs}"
    );

    // Divergence of curl on faces must vanish to machine precision.
    let mut div = vec![0.0_f64; 5 * 4 * 6];
    op.curl()
        .face_divergence_into([&curl_e[0], &curl_e[1], &curl_e[2]], &mut div)
        .unwrap();
    let max_div = div.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    assert!(max_div < 1e-12, "max |div(curl E)| = {max_div}");
}

#[test]
fn partitioned_leapfrog_is_time_reversible_and_bounds_energy() {
    let mut op = vacuum_box([6, 6, 6], [1e-2, 1e-2, 1e-2]);
    let mut fields = op.zero_fields();
    let ez_shape = op.curl().edge_shapes()[2];
    let ez_idx = (3 * ez_shape[1] + 3) * ez_shape[2] + 3;
    fields.e[2][ez_idx] = 1.0;

    let initial_energy = op.field_energy(&fields).into_base();
    let dt = Time::from_base(0.5 * op.cfl_limit().into_base());
    let neg_dt = Time::from_base(-dt.into_base());
    let half_dt = Time::from_base(0.5 * dt.into_base());
    let neg_half_dt = Time::from_base(-half_dt.into_base());

    // Advance 40 symplectic Strang steps: kick(h/2), drift(h), kick(h/2).
    // (Using separate borrow snapshots for primal/dual since fields stores both.)
    let mut e_state = fields.clone();
    let mut b_state = fields.clone();
    for _ in 0..40 {
        op.kick(&e_state, &mut b_state, half_dt).unwrap();
        op.drift(&mut e_state, &b_state, dt).unwrap();
        op.kick(&e_state, &mut b_state, half_dt).unwrap();
    }

    let mut combined = e_state.clone();
    combined.b = b_state.b.clone();
    let energy_after = op.field_energy(&combined).into_base();
    let rel_drift = (energy_after - initial_energy).abs() / initial_energy;
    assert!(rel_drift < 0.05, "unexpected energy drift: {rel_drift}");

    // Reverse 40 steps: must recover initial Ez to near machine precision.
    for _ in 0..40 {
        op.kick(&e_state, &mut b_state, neg_half_dt).unwrap();
        op.drift(&mut e_state, &b_state, neg_dt).unwrap();
        op.kick(&e_state, &mut b_state, neg_half_dt).unwrap();
    }
    let recovery_err = (e_state.e[2][ez_idx] - 1.0).abs();
    assert!(
        recovery_err < 1e-12,
        "leapfrog reversibility error: {recovery_err}"
    );
}

#[test]
fn conductive_decay_and_peak_vs_rms_power_deposition() {
    let vac = OhmicMedium::<f64>::vacuum();
    let sigma = ElectricalConductivity::from_base(0.5);
    let medium = OhmicMedium::new(vac.permittivity(), vac.permeability(), sigma).unwrap();
    let op = YeeMaxwell::new([4, 4, 4], [1e-3; 3].map(Length::from_base), medium).unwrap();

    // Crank-Nicolson conductive decay agrees with exact exp(-sigma * t / eps) for small a.
    let dt = Time::from_base(1e-13);
    let mut e = vec![ElectricFieldStrength::from_base(10.0_f64); 4];
    for _ in 0..10 {
        op.advance_uniform_ohmic(&mut e, dt).unwrap();
    }
    let exact = 10.0 * (-sigma.into_base() * 1e-12 / vac.permittivity().into_base()).exp();
    assert!((e[0].into_base() - exact).abs() / exact < 1e-3);

    // Peak amplitude power deposition must be exactly half of RMS at equal numeric amplitude.
    let amp = ElectricFieldStrength::from_base(12.0);
    let p_rms = op.rms_power_density(amp).into_base();
    let p_peak = op.peak_power_density(amp).into_base();
    assert_eq!(p_rms, 0.5 * 144.0);
    assert_eq!(p_peak, 0.5 * p_rms);
}

#[test]
fn f32_adjoint_and_cfl_parity() {
    let op = YeeMaxwell::new(
        [4, 4, 4],
        [1e-2_f32, 1.2e-2_f32, 0.9e-2_f32].map(Length::from_base),
        OhmicMedium::<f32>::vacuum(),
    )
    .unwrap();
    let limit = op.cfl_limit().into_base();
    assert!(op.validate_dt(Time::from_base(0.5 * limit)).is_ok());
    assert_eq!(
        op.validate_dt(Time::from_base(1.05 * limit)),
        Err(AstrapeError::InvalidTimestep)
    );

    let mut f = op.zero_fields();
    let mut curl_e = op.zero_fields().b;
    let mut ct_b = op.zero_fields().e;
    for axis in 0..3 {
        for (i, v) in f.e[axis].iter_mut().enumerate() {
            *v = ((i * 11 + axis * 7) as f32 * 0.21).sin();
        }
        for (i, v) in f.b[axis].iter_mut().enumerate() {
            *v = ((i * 13 + axis * 5) as f32 * 0.17).cos();
        }
    }
    let [c0, c1, c2] = &mut curl_e;
    op.curl_e(
        [&f.e[0], &f.e[1], &f.e[2]],
        [&mut c0[..], &mut c1[..], &mut c2[..]],
    )
    .unwrap();
    let [t0, t1, t2] = &mut ct_b;
    op.curl_transpose_b(
        [&f.b[0], &f.b[1], &f.b[2]],
        [&mut t0[..], &mut t1[..], &mut t2[..]],
    )
    .unwrap();

    let dot32 = |a: &[Vec<f32>; 3], b: &[Vec<f32>; 3]| -> f32 {
        a.iter()
            .zip(b.iter())
            .flat_map(|(x, y)| x.iter().zip(y.iter()))
            .map(|(u, v)| u * v)
            .sum()
    };
    let lhs = dot32(&curl_e, &f.b);
    let rhs = dot32(&f.e, &ct_b);
    let scale = lhs.abs().max(rhs.abs()).max(1.0);
    assert!(
        (lhs - rhs).abs() < 1e-4 * scale,
        "f32 adjoint: {lhs} vs {rhs}"
    );
}

#[test]
fn pec_cavity_tm110_oscillation_matches_discrete_dispersion() {
    let n = 12usize;
    let dx = 0.01_f64;
    let mut op = vacuum_box([n, n, 2], [dx, dx, dx]);
    let mut e_state = op.zero_fields();
    let mut b_state = op.zero_fields();

    let ez_shape = op.curl().edge_shapes()[2];
    let pi = core::f64::consts::PI;
    for i in 1..n {
        for j in 1..n {
            for k in 0..2 {
                let idx = (i * ez_shape[1] + j) * ez_shape[2] + k;
                e_state.e[2][idx] =
                    (pi * i as f64 / n as f64).sin() * (pi * j as f64 / n as f64).sin();
            }
        }
    }

    let c = op.wave_speed().into_base();
    let dt_val = 0.4 * op.cfl_limit().into_base();
    let dt = Time::from_base(dt_val);
    let half_dt = Time::from_base(0.5 * dt_val);

    // Exact Yee discrete angular frequency for TM110 mode:
    // sin(omega * dt / 2) = c * dt * sqrt( (sin(pi/(2n))/dx)^2 + (sin(pi/(2n))/dx)^2 ).
    let s = (pi / (2.0 * n as f64)).sin() / dx;
    let omega_d = (2.0 / dt_val) * (c * dt_val * (s * s + s * s).sqrt()).asin();

    let probe = ((n / 2) * ez_shape[1] + (n / 2)) * ez_shape[2];
    let e0 = e_state.e[2][probe];
    let steps = 50usize;
    let mut max_err = 0.0_f64;
    for step in 1..=steps {
        op.kick(&e_state, &mut b_state, half_dt).unwrap();
        op.drift(&mut e_state, &b_state, dt).unwrap();
        op.kick(&e_state, &mut b_state, half_dt).unwrap();
        let expected = e0 * (omega_d * (step as f64) * dt_val).cos();
        max_err = max_err.max((e_state.e[2][probe] - expected).abs());
    }
    assert!(
        max_err < 1e-12,
        "TM110 mode deviated from discrete dispersion: max_err={max_err}"
    );
}

#[test]
fn typed_field_accessors_and_curl_e_match_raw_kernels() {
    let op = vacuum_box([4, 4, 4], [1e-2, 1e-2, 1e-2]);
    let mut fields = op.zero_fields();
    fields.set_e_at(2, 5, ElectricFieldStrength::from_base(3.5));
    fields.set_b_at(0, 2, MagneticFluxDensity::from_base(-1.25));
    assert_eq!(fields.e_at(2, 5).into_base(), 3.5);
    assert_eq!(fields.b_at(0, 2).into_base(), -1.25);

    let es = op.curl().edge_shapes();
    let fs = op.curl().face_shapes();
    let e_typed: [Vec<ElectricFieldStrength<f64>>; 3] = [
        fields.e[0]
            .iter()
            .copied()
            .map(ElectricFieldStrength::from_base)
            .collect(),
        fields.e[1]
            .iter()
            .copied()
            .map(ElectricFieldStrength::from_base)
            .collect(),
        fields.e[2]
            .iter()
            .copied()
            .map(ElectricFieldStrength::from_base)
            .collect(),
    ];
    let mut out_typed: [Vec<MagneticFluxDensityRate<f64>>; 3] = [
        vec![MagneticFluxDensityRate::from_base(0.0); fs[0][0] * fs[0][1] * fs[0][2]],
        vec![MagneticFluxDensityRate::from_base(0.0); fs[1][0] * fs[1][1] * fs[1][2]],
        vec![MagneticFluxDensityRate::from_base(0.0); fs[2][0] * fs[2][1] * fs[2][2]],
    ];
    let [o0, o1, o2] = &mut out_typed;
    op.curl_e_typed(
        [&e_typed[0], &e_typed[1], &e_typed[2]],
        [&mut o0[..], &mut o1[..], &mut o2[..]],
    )
    .unwrap();

    let mut out_raw = op.zero_fields().b;
    let [r0, r1, r2] = &mut out_raw;
    op.curl_e(
        [&fields.e[0], &fields.e[1], &fields.e[2]],
        [&mut r0[..], &mut r1[..], &mut r2[..]],
    )
    .unwrap();
    for axis in 0..3 {
        assert_eq!(out_typed[axis].len(), out_raw[axis].len());
        for (t, &r) in out_typed[axis].iter().zip(out_raw[axis].iter()) {
            assert_eq!(t.into_base(), r);
        }
    }
    assert_eq!(e_typed[0].len(), es[0][0] * es[0][1] * es[0][2]);
}
