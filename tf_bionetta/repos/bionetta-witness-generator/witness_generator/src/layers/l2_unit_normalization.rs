use crate::{
    float::float::{FloatInverse, FloatSqrt},
    int::arithmetic::GetSumOfNElements,
};
use macro_utils::CircuitIntrospect;
use traits::{domains::Int256, introspect::CircuitNode, numeric::FIELD_BITS, shaped_array::Array};

#[derive(CircuitIntrospect)]
pub struct L2UnitNormalization<const LENGTH: usize, const PREC: u8> {
    pub inp: Array<LENGTH, Int256>,
    pub out: Array<LENGTH, Int256>,
    pub sum: GetSumOfNElements<LENGTH>,
    pub sqrt: FloatSqrt<FIELD_BITS, 63>,
    pub inv: FloatInverse<FIELD_BITS, 63, PREC>,
}

impl<const LENGTH: usize, const PREC: u8> L2UnitNormalization<LENGTH, PREC> {
    pub fn process(inp: Array<LENGTH, Int256>, layer: &mut Self) {
        let mut sum_inp: [Int256; LENGTH] = [Int256::ZERO; LENGTH];
        for i in 0..LENGTH {
            sum_inp[i] = inp[i] * inp[i];
        }

        GetSumOfNElements::<LENGTH>::process(sum_inp.into(), &mut layer.sum);

        layer.sqrt = FloatSqrt::<FIELD_BITS, 63>::new(layer.sum.out);
        layer.inv = FloatInverse::<FIELD_BITS, 63, PREC>::new(layer.sqrt.out);

        for i in 0..LENGTH {
            layer.out[i] = inp[i] * layer.inv.out;
        }

        layer.inp = inp;
    }
}

#[cfg(feature = "prec_track")]
mod l2_prec_tracker {

    use super::L2UnitNormalization;
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<const N: usize, const PREC: u8> TrackerSpecializator for L2UnitNormalization<N, PREC> {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }
}
