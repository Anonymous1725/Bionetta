use crate::{
    activation::generic::NewActivation,
    float::float_func::{abs_in_bits, inverse},
};
use macro_utils::CircuitIntrospect;
use traits::{
    auxfunc::mod_inverse, domains::Int256, introspect::CircuitNode, numeric::FIELD_BITS,
    shaped_array::Array,
};

#[derive(CircuitIntrospect)]
pub struct HardSigmoidwithCutPrecision<const PREC_NEW: usize, const PREC_OLD: usize> {
    inp: Int256,
    out: Int256,
    absInBits: Array<{ FIELD_BITS - 1 }, u8>,
    inv: Int256,
    invHighBits: Int256,
    highBits: u8,
    temp: u8,
    invLowBits: Int256,
    lowBits: u8,
    sign1: u8,
    sign: u8,
    bits1: Int256,
    out1: Int256,
}

impl<const PREC_NEW: usize, const PREC_OLD: usize> HardSigmoidwithCutPrecision<PREC_NEW, PREC_OLD> {
    pub fn new(inp: Int256) -> Self {
        let bitsSixth: Int256 =
            inverse(Int256::from((6 << (PREC_NEW as u8)) as u64), PREC_NEW as u8);

        let PREC_INCR = PREC_OLD + PREC_NEW;

        let bits3old = Int256::from(3) << PREC_OLD;

        let changed_inp = (inp + bits3old) * bitsSixth;

        let absInBits: [u8; FIELD_BITS - 1] = abs_in_bits(changed_inp);
        let mut abs: Int256 = Int256::ZERO;
        let mut pow: Int256 = Int256::ONE;
        for i in 0..(FIELD_BITS - 1) {
            abs = if absInBits[i] == 0 { abs } else { abs + pow };
            pow = pow << 1;
        }
        let inv: Int256;
        let sign: u8;
        if changed_inp - abs == Int256::ZERO {
            sign = 1;
            inv = Int256::ZERO;
        } else {
            sign = 0;
            inv = mod_inverse(changed_inp - abs);
        }
        let mut bits2Num: Int256 = Int256::ZERO;
        pow = Int256::ONE;
        for i in 0..(FIELD_BITS - 1) {
            if i <= FIELD_BITS - 2 - (PREC_INCR - PREC_NEW) as usize {
                bits2Num = if absInBits[(PREC_INCR - PREC_NEW) as usize + i] == 1 {
                    bits2Num + pow
                } else {
                    bits2Num
                };
            }
            pow = pow << 1;
        }

        let mut sum_high_bits = 0;
        for i in (PREC_INCR)..253 {
            sum_high_bits += absInBits[i];
        }

        let mut sum_low_bits = 0;
        for i in 0..(PREC_INCR - 1) {
            sum_low_bits += absInBits[i];
        }

        let invHighBits = if sum_low_bits != 0 {
            mod_inverse(Int256::from(sum_high_bits))
        } else {
            Int256::from(0)
        };

        let highBits = if sum_high_bits != 0 { 0 } else { 1 };

        let temp = absInBits[PREC_INCR] * sum_low_bits;

        let invLowBits = if temp != 0 {
            mod_inverse(Int256::from(temp))
        } else {
            Int256::from(0)
        };

        let lowBits = if temp != 0 { 0 } else { 1 };

        let sign1 = lowBits * highBits;

        let bits1 = Int256::from(1 << PREC_NEW);

        let out1 = (bits2Num - bits1) * Int256::from(sign1) + bits1;
        let out = out1 * Int256::from(sign);

        HardSigmoidwithCutPrecision {
            inp,
            out,
            absInBits: absInBits.into(),
            inv,
            invHighBits,
            highBits,
            temp,
            invLowBits,
            lowBits,
            sign1,
            sign,
            bits1,
            out1,
        }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }
}

impl<const PREC_NEW: usize, const PREC_OLD: usize> NewActivation
    for HardSigmoidwithCutPrecision<PREC_NEW, PREC_OLD>
{
    const ABSOLUTE_PRECISION: usize = PREC_NEW;

    fn new(input: Int256) -> Self {
        Self::new(input)
    }

    fn out(&self) -> &Int256 {
        &self.out
    }
}
