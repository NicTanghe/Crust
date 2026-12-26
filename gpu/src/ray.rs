use crate::vec3::Vec3;

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, cuda_core::DeviceCopy)]
pub struct Ray {
    pub origin: Vec3,
    pub t_min: f32,
    pub direction: Vec3,
    pub t_max: f32,
}

const _: () = {
    assert!(size_of::<Ray>() == 32);
    assert!(align_of::<Ray>() == 16);

    assert!(std::mem::offset_of!(Ray, origin) == 0);
    assert!(std::mem::offset_of!(Ray, t_min) == 12);
    assert!(std::mem::offset_of!(Ray, direction) == 16);
    assert!(std::mem::offset_of!(Ray, t_max) == 28);
};

impl Ray {
    #[inline]
    pub const fn new(origin: Vec3, direction: Vec3, t_min: f32, t_max: f32) -> Self {
        Self {
            origin,
            direction,
            t_min,
            t_max,
        }
    }

    #[inline]
    pub fn at(self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }
    /// Two-sided Möller–Trumbore for the unit-scale demo. A miss returns infinity.
    #[inline]
    pub fn triangle_distance(self, a: Vec3, ab: Vec3, ac: Vec3) -> f32 {
        let p = self.direction.cross(ac);
        let det = ab.dot(p);
        if det.abs() < 1e-7 {
            return f32::INFINITY;
        }
        let inv = 1.0 / det;
        let offset = self.origin - a;
        let u = offset.dot(p) * inv;
        if u < 0.0 || u > 1.0 {
            return f32::INFINITY;
        }
        let q = offset.cross(ab);
        let v = self.direction.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return f32::INFINITY;
        }
        ac.dot(q) * inv
    }
}
