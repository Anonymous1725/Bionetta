use crate::{bitify::comparators::LessThan, int::arithmetic::GetSumOfNElements};
use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256,
    introspect::CircuitNode,
    numeric::FIELD_BITS,
    shaped_array::Array,
};

#[derive(CircuitIntrospect)]
pub struct VerifyDist<const SIZE: usize> {
    pub in1: Array<SIZE, Int256>,
    pub in2: Array<SIZE, Int256>,
    pub threshold: Int256,
    pub out: u8,
    pub sum: GetSumOfNElements<SIZE>,
    pub le: LessThan<FIELD_BITS>,
}

impl<const SIZE: usize> VerifyDist<SIZE> {
    pub fn process(
        in1: Array<SIZE, Int256>,
        in2: Array<SIZE, Int256>,
        threshold: Int256,
        layer: &mut Self,
    ) {
        layer.threshold = threshold;
        let sum_inp = core::array::from_fn(|i| (in1[i] - in2[i]) * (in1[i] - in2[i]));
        GetSumOfNElements::process(sum_inp.into(), &mut layer.sum);

        layer.le = LessThan::<FIELD_BITS>::new(layer.sum.out, threshold);
        layer.out = layer.le.out;

        layer.in1 = in1;
        layer.in2 = in2;
    }

    pub fn constraints() -> u64 {
        (SIZE + FIELD_BITS) as u64
    }
}

#[cfg(feature = "prec_track")]
mod verify_dist_prec_tracker {

    use super::VerifyDist;
    use traits::prec_track::TrackerSpecializator;

    impl<const SIZE: usize> TrackerSpecializator for VerifyDist<SIZE> {
        fn out(&self) -> u32 {
            0
        }
    }
}
