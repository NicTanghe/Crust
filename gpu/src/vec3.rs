#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, cuda_core::DeviceCopy)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

const _: () = {
    assert!(size_of::<Vec3>() == 12);
    assert!(align_of::<Vec3>() == 4);
};

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    #[inline]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    /// For directions known to have finite, positive squared length.
    #[inline]
    pub fn normalize(self) -> Self {
        self * (1.0 / self.length())
    }

    /// Reflect an incident direction about a unit surface normal.
    #[inline]
    pub fn reflect(self, normal: Self) -> Self {
        self - normal * (2.0 * self.dot(normal))
    }

    /// Reject degenerate geometry before using its normal for shading.
    #[inline]
    pub fn try_normalize(self) -> Option<Self> {
        let squared = self.length_squared();
        if squared > 0.0 && squared < f32::INFINITY {
            Some(self * (1.0 / squared.sqrt()))
        } else {
            None
        }
    }
}

impl core::ops::Add for Vec3 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl core::ops::Sub for Vec3 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl core::ops::Mul<f32> for Vec3 {
    type Output = Self;

    #[inline]
    fn mul(self, scale: f32) -> Self {
        Self::new(self.x * scale, self.y * scale, self.z * scale)
    }
}

impl core::ops::Neg for Vec3 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reflection_preserves_tangent_and_reverses_normal() {
        let v = Vec3::new(0.6, -0.8, 0.);
        assert_eq!(v.reflect(Vec3::Y), Vec3::new(0.6, 0.8, 0.));
        let n = Vec3::new(-2., 1., 3.).normalize();
        let reflected = v.reflect(n);
        assert!((reflected.reflect(n) - v).length() < 1e-6);
        assert!((reflected.dot(n) + v.dot(n)).abs() < 1e-6);
        assert!((reflected.length() - 1.).abs() < 1e-6);
    }
}
