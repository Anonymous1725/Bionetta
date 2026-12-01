use crate::float::float_func::inverse;
use macro_utils::CircuitIntrospect;
use traits::{domains::Int256, introspect::CircuitNode, shaped_array::Array3d};

pub const fn width_div(width: usize) -> usize {
    width >> 1
}

#[macro_export]
macro_rules! MacroAveragePooling2D{
    ($WIDTH: expr, $HEIGHT: expr, $CHANNELS: expr, $LOWEST_PREC: expr) => {
        $crate::layers::avg_pool2d::AveragePooling2D<
        $WIDTH,
        $HEIGHT,
        $CHANNELS,
        {$crate::layers::avg_pool2d::width_div($WIDTH)}, // WIDTH_DIV_2
        {$crate::layers::avg_pool2d::width_div($HEIGHT)}, // HEIGHT_DIV_2
        $LOWEST_PREC,
        >
    };
}

#[derive(CircuitIntrospect)]
pub struct AveragePooling2D<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const WIDTH_DIV_2: usize,
    const HEIGHT_DIV_2: usize,
    const LOWEST_PREC: usize,
> {
    pub inp: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
    pub out: Array3d<HEIGHT_DIV_2, WIDTH_DIV_2, CHANNELS, Int256>,
}

impl<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const WIDTH_DIV_2: usize,
    const HEIGHT_DIV_2: usize,
    const LOWEST_PREC: usize,
> AveragePooling2D<WIDTH, HEIGHT, CHANNELS, WIDTH_DIV_2, HEIGHT_DIV_2, LOWEST_PREC>
{
    pub fn process(inp: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>, layer: &mut Self) {
        let inv4 = inverse((Int256::ONE << 2) << (LOWEST_PREC as u8), LOWEST_PREC as u8);

        for r in 0..CHANNELS {
            for i in 0..WIDTH_DIV_2 {
                for j in 0..HEIGHT_DIV_2 {
                    layer.out[r][i][j] = inv4
                        * (inp[r][2 * i][2 * j]
                            + inp[r][2 * i + 1][2 * j]
                            + inp[r][2 * i][2 * j + 1]
                            + inp[r][2 * i + 1][2 * j + 1]);
                }
            }
        }

        layer.inp = inp.into();
    }
}

#[cfg(feature = "prec_track")]
mod dense_prec_tracker {

    use super::AveragePooling2D;
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<
        const WIDTH: usize,
        const HEIGHT: usize,
        const CHANNELS: usize,
        const WIDTH_DIV_2: usize,
        const HEIGHT_DIV_2: usize,
        const LOWEST_PREC: usize,
    > TrackerSpecializator
        for AveragePooling2D<WIDTH, HEIGHT, CHANNELS, WIDTH_DIV_2, HEIGHT_DIV_2, LOWEST_PREC>
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }
}
