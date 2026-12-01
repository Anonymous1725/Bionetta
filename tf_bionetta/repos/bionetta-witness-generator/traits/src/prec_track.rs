use crate::{
    domains::Int256,
    shaped_array::{Array, Array2d, Array3d},
};

/// Trait for differentiation between types precision of which should be traced
/// and those that are not
pub trait TrackerSpecializator {
    fn out(&self) -> u32;
}

/// Auxiliar trait to display max precisions of appopriate layer's fields.
/// Intended for internal use inside derive macro
pub trait DisplayPrecisions {
    fn display_precisions(&self);
}

impl<T> DisplayPrecisions for Box<T>
where
    T: DisplayPrecisions,
{
    fn display_precisions(&self) {
        self.as_ref().display_precisions();
    }
}

/// Auxiliar trait to return maximum precision of some field of layer.
/// Intended for internal use inside derive macro
pub trait MaxPrecision {
    fn max_precision(&self) -> u32;
}

impl<T> MaxPrecision for T
where
    T: TrackerSpecializator,
{
    fn max_precision(&self) -> u32 {
        self.out()
    }
}
// ------------------------------------------
// Impls for ignored types

impl TrackerSpecializator for u8 {
    fn out(&self) -> u32 {
        0
    }
}
impl TrackerSpecializator for u32 {
    fn out(&self) -> u32 {
        0
    }
}
impl TrackerSpecializator for i32 {
    fn out(&self) -> u32 {
        0
    }
}
impl TrackerSpecializator for u64 {
    fn out(&self) -> u32 {
        0
    }
}
impl TrackerSpecializator for i64 {
    fn out(&self) -> u32 {
        0
    }
}
impl TrackerSpecializator for Int256 {
    fn out(&self) -> u32 {
        0
    }
}
impl<const LENGTH: usize, T> TrackerSpecializator for [T; LENGTH] {
    fn out(&self) -> u32 {
        0
    }
}
impl<T> TrackerSpecializator for &[T] {
    fn out(&self) -> u32 {
        0
    }
}

// ------------------------------------------

impl<const LENGTH: usize, T> TrackerSpecializator for Array<LENGTH, T> {
    fn out(&self) -> u32 {
        0
    }
}

impl<const WIDHT: usize, const HEIGHT: usize, T> TrackerSpecializator
    for Array2d<WIDHT, HEIGHT, T>
{
    fn out(&self) -> u32 {
        0
    }
}

impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, T> TrackerSpecializator
    for Array3d<WIDTH, HEIGHT, CHANNELS, T>
{
    fn out(&self) -> u32 {
        0
    }
}
