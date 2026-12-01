use macro_utils::CircuitIntrospect;
use traits::{domains::Int256, introspect::CircuitNode, shaped_array::Array3d};

#[derive(CircuitIntrospect)]
pub struct TensorAdd<const HEIGHT: usize, const WIDTH: usize, const CHANNELS: usize> {
    pub in1: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
    pub in2: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
    pub out: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
}

impl<const HEIGHT: usize, const WIDTH: usize, const CHANNELS: usize>
    TensorAdd<HEIGHT, WIDTH, CHANNELS>
{
    pub fn process(
        in1: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
        in2: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
        layer: &mut Self,
    ) {
        for i in 0..CHANNELS {
            for j in 0..WIDTH {
                for k in 0..HEIGHT {
                    layer.out[i][j][k] = in1[i][j][k] + in2[i][j][k];
                }
            }
        }

        layer.in1 = in1;
        layer.in2 = in2;
    }

    pub fn constraints() -> u64 {
        0
    }
}

#[cfg(feature = "prec_track")]
mod tensor_add_prec_track {

    use super::*;
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<const HEIGHT: usize, const WIDTH: usize, const CHANNELS: usize> TrackerSpecializator
        for TensorAdd<HEIGHT, WIDTH, CHANNELS>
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
