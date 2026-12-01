use crate::{float::float_func::inverse, int::arithmetic::GetSumOfNElements};
use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256,
    introspect::CircuitNode,
    shaped_array::{Array, Array3d},
};

#[derive(CircuitIntrospect)]
pub struct GlobalAveragePooling2D<
    const LENGTH: usize,
    const CHANNELS: usize,
    const LOWEST_PREC: usize,
    const LENGTH_SQUARE: usize,
> {
    pub inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,
    pub out: Array<CHANNELS, Int256>,
    pub inv: Int256,
    pub sums: Array<CHANNELS, GetSumOfNElements<LENGTH_SQUARE>>,
}
impl<
    const LENGTH: usize,
    const CHANNELS: usize,
    const LOWEST_PREC: usize,
    const LENGTH_SQUARE: usize,
> GlobalAveragePooling2D<LENGTH, CHANNELS, LOWEST_PREC, LENGTH_SQUARE>
{
    pub fn process(inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>, layer: &mut Self) {
        let inv: Int256 = inverse(
            Int256::from(LENGTH_SQUARE) << LOWEST_PREC,
            LOWEST_PREC as u8,
        );

        (0..CHANNELS).for_each(|r| {
            let mut sum_inp = [Int256::ZERO; LENGTH_SQUARE];

            for i in 0..LENGTH {
                for j in 0..LENGTH {
                    sum_inp[j + i * LENGTH] = inp[r][i][j];
                }
            }

            GetSumOfNElements::<LENGTH_SQUARE>::process(sum_inp.into(), &mut layer.sums[r]);
            layer.out[r] = layer.sums[r].out * inv;
        });

        layer.inp = inp;
        layer.inv = inv;
    }

    pub fn constraints() -> u64 {
        0
    }
}

#[cfg(feature = "prec_track")]
mod dense_prec_tracker {

    use super::GlobalAveragePooling2D;
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<
        const LENGTH: usize,
        const CHANNELS: usize,
        const LOWEST_PREC: usize,
        const LENGTH_SQUARE: usize,
    > TrackerSpecializator
        for GlobalAveragePooling2D<LENGTH, CHANNELS, LOWEST_PREC, LENGTH_SQUARE>
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }
}
