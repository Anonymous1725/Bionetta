use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256,
    introspect::CircuitNode,
    numeric::DeserializeWeight,
    shaped_array::{Array, Array3d},
};

#[derive(CircuitIntrospect)]
pub struct BatchNormThroughChannels<const LENGTH: usize, const CHANNELS: usize> {
    pub inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,
    pub out: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,
}

impl<const LENGTH: usize, const CHANNELS: usize> BatchNormThroughChannels<LENGTH, CHANNELS> {
    pub fn process(
        inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,
        multiplier: &[[u64; 4]; CHANNELS],
        adder: &[[u64; 4]; CHANNELS],
        layer: &mut Self,
    ) {
        for i in 0..CHANNELS {
            for j in 0..LENGTH {
                for k in 0..LENGTH {
                    layer.out[i][j][k] = inp[i][j][k] * multiplier[i].deserialize_weight()
                        + adder[i].deserialize_weight();
                }
            }
        }

        layer.inp = inp;
    }

    pub fn constraints() -> u64 {
        0 // If there no activation
    }
}

#[derive(CircuitIntrospect)]
pub struct BatchNormVec<const SIZE: usize> {
    pub inp: Array<SIZE, Int256>,
    pub out: Array<SIZE, Int256>,
}

impl<const SIZE: usize> BatchNormVec<SIZE> {
    pub fn process(
        inp: Array<SIZE, Int256>,
        multiplier: &[[u64; 4]; SIZE],
        adder: &[[u64; 4]; SIZE],
        layer: &mut Self,
    ) {
        for i in 0..SIZE {
            layer.out[i] =
                inp[i] * multiplier[i].deserialize_weight() + adder[i].deserialize_weight();
        }

        layer.inp = inp;
    }
}

#[cfg(feature = "prec_track")]
mod batch_prec_track {

    use super::*;
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<const LENGTH: usize, const CHANNELS: usize> TrackerSpecializator
        for BatchNormThroughChannels<LENGTH, CHANNELS>
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| {
                res = max(res, x.abs().bits());
            });
            res
        }
    }
}
