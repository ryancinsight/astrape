//! Phase 0 independent analytical & discrete-identity oracles for Astrape.

use aequitas::systems::si::quantities::{
    ElectricFieldStrength, ElectricalConductivity, Length, Time,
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

    let initial_energy = op.field_energy(&fields);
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
    let energy_after = op.field_energy(&combined);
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
    let mut e = vec![10.0_f64; 4];
    for _ in 0..10 {
        op.advance_uniform_ohmic(&mut e, dt).unwrap();
    }
    let exact = 10.0 * (-sigma.into_base() * 1e-12 / vac.permittivity().into_base()).exp();
    assert!((e[0] - exact).abs() / exact < 1e-3);

    // Peak amplitude power deposition must be exactly half of RMS at equal numeric amplitude.
    let amp = ElectricFieldStrength::from_base(12.0);
    let p_rms = op.rms_power_density(amp).into_base();
    let p_peak = op.peak_power_density(amp).into_base();
    assert_eq!(p_rms, 0.5 * 144.0);
    assert_eq!(p_peak, 0.5 * p_rms);
}
