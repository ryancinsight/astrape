//! Electromagnetic field-balance kernel for Atlas (Phase 0 vertical slice).
//!
//! Owns staggered Yee edge/face Maxwell balance using `leto-ops` curl pairs,
//! `proteus` isotropic Ohmic constitutive parameters, `horae` partitioned
//! leapfrog stepping, and `aequitas` typed SI quantities.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use aequitas::systems::si::quantities::{
    ElectricFieldStrength, Energy, Length, MagneticFluxDensity, MagneticFluxDensityRate, Time,
    Velocity, VolumetricPowerDensity,
};
use eunomia::RealField;
use horae::integration::partitioned::{PartitionedSystem, ReversiblePartitionedSystem};
use leto_ops::{Spacing3, YeeCurl};
use proteus::OhmicMedium;

/// Errors raised when validating an electromagnetic problem before allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AstrapeError {
    /// Grid dimensions or spacings were rejected by `leto-ops`.
    InvalidLayout,
    /// Timestep is nonfinite, nonpositive, or violates the 3D Yee CFL limit.
    InvalidTimestep,
    /// Field buffer length does not match the validated Yee layout.
    ShapeMismatch,
}

impl core::fmt::Display for AstrapeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidLayout => f.write_str("invalid Yee grid dimensions or spacing"),
            Self::InvalidTimestep => {
                f.write_str("timestep must be finite, positive, and satisfy the 3D Yee CFL limit")
            }
            Self::ShapeMismatch => f.write_str("field buffer shape does not match Yee layout"),
        }
    }
}

impl core::error::Error for AstrapeError {}

/// Staggered edge-electric (`E`) and face-magnetic (`B`) field arrays.
#[derive(Clone, Debug)]
pub struct YeeFields<T> {
    /// Electric field components on Yee edges in `x, y, z` order.
    pub e: [Vec<T>; 3],
    /// Magnetic flux density components on Yee faces in `x, y, z` order.
    pub b: [Vec<T>; 3],
    scratch: [Vec<T>; 3],
}

impl<T: RealField> YeeFields<T> {
    /// Allocate zero-initialized edge and face buffers for `curl`.
    #[must_use]
    pub fn zeros(curl: &YeeCurl<T>) -> Self {
        let es = curl.edge_shapes();
        let fs = curl.face_shapes();
        let len = |s: [usize; 3]| s[0] * s[1] * s[2];
        Self {
            e: es.map(|s| vec![T::ZERO; len(s)]),
            b: fs.map(|s| vec![T::ZERO; len(s)]),
            scratch: [
                vec![T::ZERO; len(fs[0]).max(len(es[0]))],
                vec![T::ZERO; len(fs[1]).max(len(es[1]))],
                vec![T::ZERO; len(fs[2]).max(len(es[2]))],
            ],
        }
    }

    /// Read a typed electric-field edge sample.
    #[inline]
    #[must_use]
    pub fn e_at(&self, axis: usize, index: usize) -> ElectricFieldStrength<T> {
        ElectricFieldStrength::from_base(self.e[axis][index])
    }

    /// Write a typed electric-field edge sample.
    #[inline]
    pub fn set_e_at(&mut self, axis: usize, index: usize, value: ElectricFieldStrength<T>) {
        self.e[axis][index] = value.into_base();
    }

    /// Read a typed magnetic-flux-density face sample.
    #[inline]
    #[must_use]
    pub fn b_at(&self, axis: usize, index: usize) -> MagneticFluxDensity<T> {
        MagneticFluxDensity::from_base(self.b[axis][index])
    }

    /// Write a typed magnetic-flux-density face sample.
    #[inline]
    pub fn set_b_at(&mut self, axis: usize, index: usize, value: MagneticFluxDensity<T>) {
        self.b[axis][index] = value.into_base();
    }
}

/// Homogeneous isotropic Ohmic Yee Maxwell operator with PEC outer walls.
#[derive(Clone, Copy, Debug)]
pub struct YeeMaxwell<T> {
    cells: [usize; 3],
    spacing: [Length<T>; 3],
    medium: OhmicMedium<T>,
    curl: YeeCurl<T>,
}

/// Exact PEC tangential-edge projection mask `P` on the outer box boundary.
#[inline]
#[must_use]
pub fn pec_edge_mask(cells: [usize; 3], axis: usize, p: [usize; 3]) -> bool {
    for other in 0..3 {
        if other != axis && (p[other] == 0 || p[other] == cells[other]) {
            return false;
        }
    }
    true
}

impl<T: RealField> YeeMaxwell<T> {
    /// Validate grid layout and material parameters before allocation.
    ///
    /// # Errors
    /// Returns [`AstrapeError::InvalidLayout`] for invalid extents or spacings.
    pub fn new(
        cells: [usize; 3],
        spacing: [Length<T>; 3],
        medium: OhmicMedium<T>,
    ) -> Result<Self, AstrapeError> {
        let meters = spacing.map(|s| s.into_base());
        let curl = YeeCurl::new(cells, Spacing3::from_metres_array(meters))
            .map_err(|_| AstrapeError::InvalidLayout)?;
        Ok(Self {
            cells,
            spacing,
            medium,
            curl,
        })
    }

    /// Validated Yee curl operator.
    #[must_use]
    pub const fn curl(&self) -> &YeeCurl<T> {
        &self.curl
    }

    /// Cell extents.
    #[must_use]
    pub const fn cells(&self) -> [usize; 3] {
        self.cells
    }

    /// Cell spacings.
    #[must_use]
    pub const fn spacing(&self) -> [Length<T>; 3] {
        self.spacing
    }

    /// Constitutive Ohmic medium bundle.
    #[must_use]
    pub const fn medium(&self) -> &OhmicMedium<T> {
        &self.medium
    }

    /// Phase speed `c = 1 / sqrt(ε μ)` in the configured medium.
    #[must_use]
    pub fn wave_speed(&self) -> Velocity<T> {
        let eps = self.medium.permittivity().into_base();
        let mu = self.medium.permeability().into_base();
        Velocity::from_base(T::ONE / (eps * mu).sqrt())
    }

    /// Maximum stable 3D Yee leapfrog timestep `1 / (c * sqrt(sum(1/dx_i^2)))`.
    #[must_use]
    pub fn cfl_limit(&self) -> Time<T> {
        let c = self.wave_speed().into_base();
        let inv_sq = self.spacing.iter().fold(T::ZERO, |acc, s| {
            let inv = T::ONE / s.into_base();
            acc + inv * inv
        });
        Time::from_base(T::ONE / (c * inv_sq.sqrt()))
    }

    /// Validate that `dt` is finite, strictly positive, and within the CFL limit.
    ///
    /// # Errors
    /// Returns [`AstrapeError::InvalidTimestep`] otherwise.
    pub fn validate_dt(&self, dt: Time<T>) -> Result<(), AstrapeError> {
        let h = dt.into_base();
        let limit = self.cfl_limit().into_base();
        if !h.is_finite() || h <= T::ZERO || h > limit {
            return Err(AstrapeError::InvalidTimestep);
        }
        Ok(())
    }

    /// Allocate zeroed field arrays matching this layout.
    #[must_use]
    pub fn zero_fields(&self) -> YeeFields<T> {
        YeeFields::zeros(&self.curl)
    }

    /// Compute forward projected curl `C P E` into `out`.
    ///
    /// # Errors
    /// Returns [`AstrapeError::ShapeMismatch`] if buffer lengths do not match.
    pub fn curl_e(&self, e: [&[T]; 3], out: [&mut [T]; 3]) -> Result<(), AstrapeError> {
        let cells = self.cells;
        self.curl
            .curl_into(e, out, |axis, p| pec_edge_mask(cells, axis, p))
            .map_err(|_| AstrapeError::ShapeMismatch)
    }

    /// Compute projected Euclidean transpose `P C^T B` into `out`.
    ///
    /// # Errors
    /// Returns [`AstrapeError::ShapeMismatch`] if buffer lengths do not match.
    pub fn curl_transpose_b(&self, b: [&[T]; 3], out: [&mut [T]; 3]) -> Result<(), AstrapeError> {
        let cells = self.cells;
        self.curl
            .transpose_into(b, out, |axis, p| pec_edge_mask(cells, axis, p))
            .map_err(|_| AstrapeError::ShapeMismatch)
    }

    /// Compute forward projected curl `C P E` with typed SI field buffers.
    ///
    /// # Errors
    /// Returns [`AstrapeError::ShapeMismatch`] if buffer lengths do not match.
    pub fn curl_e_typed(
        &self,
        e: [&[ElectricFieldStrength<T>]; 3],
        out: [&mut [MagneticFluxDensityRate<T>]; 3],
    ) -> Result<(), AstrapeError> {
        let e_raw: [Vec<T>; 3] = [
            e[0].iter().map(|v| v.into_base()).collect(),
            e[1].iter().map(|v| v.into_base()).collect(),
            e[2].iter().map(|v| v.into_base()).collect(),
        ];
        let mut out_raw: [Vec<T>; 3] = [
            vec![T::ZERO; out[0].len()],
            vec![T::ZERO; out[1].len()],
            vec![T::ZERO; out[2].len()],
        ];
        let [o0, o1, o2] = &mut out_raw;
        self.curl_e(
            [&e_raw[0], &e_raw[1], &e_raw[2]],
            [&mut o0[..], &mut o1[..], &mut o2[..]],
        )?;
        for (dst, src) in out.into_iter().zip(out_raw.iter()) {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = MagneticFluxDensityRate::from_base(s);
            }
        }
        Ok(())
    }

    /// Exact Ohmic decay step with centered Crank–Nicolson conduction for
    /// uniform electric-field samples `E^{n+1} = ((1 - a)/(1 + a)) E^n`
    /// where `a = σ dt / (2 ε)`.
    ///
    /// # Errors
    /// Returns [`AstrapeError::InvalidTimestep`] if `dt` fails validation.
    pub fn advance_uniform_ohmic(
        &self,
        e: &mut [ElectricFieldStrength<T>],
        dt: Time<T>,
    ) -> Result<(), AstrapeError> {
        self.validate_dt(dt)?;
        let sigma = self.medium.conductivity().into_base();
        let eps = self.medium.permittivity().into_base();
        let a = sigma * dt.into_base() / (T::from_f64(2.0) * eps);
        let factor = (T::ONE - a) / (T::ONE + a);
        for v in e {
            *v = ElectricFieldStrength::from_base(v.into_base() * factor);
        }
        Ok(())
    }

    /// Volumetric Ohmic power density `p = σ |E_rms|^2` from an RMS electric field.
    #[must_use]
    pub fn rms_power_density(&self, e_rms: ElectricFieldStrength<T>) -> VolumetricPowerDensity<T> {
        let sigma = self.medium.conductivity().into_base();
        let e = e_rms.into_base();
        VolumetricPowerDensity::from_base(sigma * e * e)
    }

    /// Time-averaged volumetric Ohmic power density `p = (1/2) σ |E_peak|^2`
    /// from a harmonic peak electric field amplitude.
    #[must_use]
    pub fn peak_power_density(
        &self,
        e_peak: ElectricFieldStrength<T>,
    ) -> VolumetricPowerDensity<T> {
        let sigma = self.medium.conductivity().into_base();
        let e = e_peak.into_base();
        VolumetricPowerDensity::from_base(T::from_f64(0.5) * sigma * e * e)
    }

    /// Total discrete electromagnetic field energy `0.5 * (ε ||E||^2 + μ^-1 ||B||^2) * dV`.
    #[must_use]
    pub fn field_energy(&self, fields: &YeeFields<T>) -> Energy<T> {
        let eps = self.medium.permittivity().into_base();
        let inv_mu = T::ONE / self.medium.permeability().into_base();
        let dv =
            self.spacing[0].into_base() * self.spacing[1].into_base() * self.spacing[2].into_base();
        let e_sq = fields
            .e
            .iter()
            .flat_map(|c| c.iter())
            .fold(T::ZERO, |acc, &v| acc + v * v);
        let b_sq = fields
            .b
            .iter()
            .flat_map(|c| c.iter())
            .fold(T::ZERO, |acc, &v| acc + v * v);
        Energy::from_base(T::from_f64(0.5) * dv * (eps * e_sq + inv_mu * b_sq))
    }
}

/// Autonomous lossless Maxwell system implementing Horae's reversible
/// partitioned contract (`Primal = E`, `Dual = B`).
impl<T: RealField> PartitionedSystem<T> for YeeMaxwell<T> {
    type Primal = YeeFields<T>;
    type Dual = YeeFields<T>;
    type Error = AstrapeError;

    /// Faraday update: `B <- B - h * C P E`.
    fn kick(
        &mut self,
        primal: &Self::Primal,
        dual: &mut Self::Dual,
        h: Time<T>,
    ) -> Result<(), Self::Error> {
        let dt = h.into_base();
        let e_refs = [&primal.e[0][..], &primal.e[1][..], &primal.e[2][..]];
        let fs = self.curl.face_shapes();
        let [s0, s1, s2] = &mut dual.scratch;
        let out_refs = [
            &mut s0[..fs[0][0] * fs[0][1] * fs[0][2]],
            &mut s1[..fs[1][0] * fs[1][1] * fs[1][2]],
            &mut s2[..fs[2][0] * fs[2][1] * fs[2][2]],
        ];
        self.curl_e(e_refs, out_refs)?;
        for (axis, shape) in fs.iter().enumerate() {
            let n = shape[0] * shape[1] * shape[2];
            for i in 0..n {
                dual.b[axis][i] -= dt * dual.scratch[axis][i];
            }
        }
        Ok(())
    }

    /// Ampère update: `E <- E + (h / (ε μ)) * P C^T B`.
    fn drift(
        &mut self,
        primal: &mut Self::Primal,
        dual: &Self::Dual,
        h: Time<T>,
    ) -> Result<(), Self::Error> {
        let coeff = h.into_base()
            / (self.medium.permittivity().into_base() * self.medium.permeability().into_base());
        let b_refs = [&dual.b[0][..], &dual.b[1][..], &dual.b[2][..]];
        let es = self.curl.edge_shapes();
        let [s0, s1, s2] = &mut primal.scratch;
        let out_refs = [
            &mut s0[..es[0][0] * es[0][1] * es[0][2]],
            &mut s1[..es[1][0] * es[1][1] * es[1][2]],
            &mut s2[..es[2][0] * es[2][1] * es[2][2]],
        ];
        self.curl_transpose_b(b_refs, out_refs)?;
        for (axis, shape) in es.iter().enumerate() {
            let n = shape[0] * shape[1] * shape[2];
            for i in 0..n {
                primal.e[axis][i] += coeff * primal.scratch[axis][i];
            }
        }
        Ok(())
    }
}

impl<T: RealField> ReversiblePartitionedSystem<T> for YeeMaxwell<T> {}
