use crate::{
    activation::{generic::NewActivation, relu6::ReLU6withCutPrecision},
    float::{float::CutPrecision, float_func::inverse},
};
use macro_utils::CircuitIntrospect;
use traits::{domains::Int256, introspect::CircuitNode};

#[derive(CircuitIntrospect)]
pub struct HardSwishwithCutPrecision<
    const PREC_NEW: usize,
    const PREC_OLD: usize,
    const PREC_CUT: usize, // = 2*PREC_NEW+PREC_OLD
> {
    inp: Int256,
    out: Int256,
    relu6: ReLU6withCutPrecision<PREC_NEW, PREC_OLD>,
    mult: Int256,
    cut: CutPrecision<PREC_NEW, PREC_CUT>,
}

impl<const PREC_NEW: usize, const PREC_OLD: usize, const PREC_CUT: usize>
    HardSwishwithCutPrecision<PREC_NEW, PREC_OLD, PREC_CUT>
{
    pub fn new(inp: Int256) -> Self {
        let relu6: ReLU6withCutPrecision<PREC_NEW, PREC_OLD> =
            ReLU6withCutPrecision::new(inp + (Int256::from(3) << PREC_OLD));

        let bitsSixth: Int256 =
            inverse(Int256::from((6 << (PREC_NEW as u8)) as u64), PREC_NEW as u8);

        let mult = bitsSixth * relu6.out() * inp;

        let cut: CutPrecision<PREC_NEW, PREC_CUT> = CutPrecision::new(mult);

        let out = cut.out;

        HardSwishwithCutPrecision {
            inp,
            out,
            relu6,
            mult,
            cut,
        }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }
}

impl<const PREC_NEW: usize, const PREC_OLD: usize, const PREC_CUT: usize> NewActivation
    for HardSwishwithCutPrecision<PREC_NEW, PREC_OLD, PREC_CUT>
{
    const ABSOLUTE_PRECISION: usize = PREC_NEW;

    fn new(input: Int256) -> Self {
        Self::new(input)
    }

    fn out(&self) -> &Int256 {
        &self.out
    }
}
