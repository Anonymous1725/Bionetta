use crate::{activation::generic::NewActivation, float::float_func::abs_in_bits1};
use macro_utils::CircuitIntrospect;
use traits::{
    auxfunc::mod_inverse, domains::Int256, introspect::CircuitNode, numeric::FIELD_BITS,
    shaped_array::Array,
};

#[derive(CircuitIntrospect)]
pub struct LeakyReLUwithCutPrecision<
    const PREC_NEW: usize,
    const PREC_OLD: usize,
    const ALPHA: usize,
> {
    pub inp: Int256,
    pub out: Int256,
    pub absInBits: Array<{ FIELD_BITS - 1 }, u8>,
    pub inv: Int256,
    pub sign: u8,
}
impl<const PREC_NEW: usize, const PREC_OLD: usize, const ALPHA: usize>
    LeakyReLUwithCutPrecision<PREC_NEW, PREC_OLD, ALPHA>
{
    pub fn new(inp: Int256) -> Self {
        let abs: Int256 = inp.abs();
        let absInBits: [u8; FIELD_BITS - 1] = abs_in_bits1(abs);

        let inv: Int256;
        let sign: u8;
        if inp - abs == Int256::ZERO {
            sign = 1;
            inv = Int256::ZERO;
        } else {
            sign = 0;
            inv = mod_inverse(inp - abs);
        }
        let mut bits2Num: Int256 = Int256::ZERO;
        let mut bits2NumA: Int256 = Int256::ZERO;
        let mut pow = Int256::ONE;
        for i in 0..(FIELD_BITS - 1) {
            if i <= FIELD_BITS - 2 - (PREC_OLD - PREC_NEW) as usize {
                bits2Num = if absInBits[(PREC_OLD - PREC_NEW) as usize + i] == 1 {
                    bits2Num + pow
                } else {
                    bits2Num
                };
            }
            if i as isize
                <= FIELD_BITS as isize
                    - 2
                    - (PREC_OLD as isize - PREC_NEW as isize + ALPHA as isize)
            {
                bits2NumA = if absInBits[PREC_OLD - PREC_NEW + ALPHA + i] == 1 {
                    bits2NumA + pow
                } else {
                    bits2NumA
                };
            }
            pow = pow << 1;
        }
        let out: Int256 = if sign == 1 {
            bits2Num
        } else {
            Int256::ZERO - bits2NumA
        };
        LeakyReLUwithCutPrecision {
            inp,
            out,
            absInBits: absInBits.into(),
            inv,
            sign,
        }
    }
}

impl<const PREC_NEW: usize, const PREC_OLD: usize, const ALPHA: usize> NewActivation
    for LeakyReLUwithCutPrecision<PREC_NEW, PREC_OLD, ALPHA>
{
    const ABSOLUTE_PRECISION: usize = PREC_NEW;

    fn new(input: Int256) -> Self {
        Self::new(input)
    }

    fn out(&self) -> &Int256 {
        &self.out
    }
}
