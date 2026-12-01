use crate::{
    activation::generic::NewActivation,
    bitify::num2bits::{Bits2Num, Num2Bits},
};
use macro_utils::CircuitIntrospect;
use traits::{domains::Int256, introspect::CircuitNode};

#[derive(CircuitIntrospect)]
pub struct ReLUwithCutPrecision<const PREC_NEW: usize, const PREC_OLD: usize> {
    inp: Int256,
    out: Int256,
    num2Bits: Num2Bits<254>,
    bits2Num: Bits2Num<253>,
}

impl<const PREC_NEW: usize, const PREC_OLD: usize> ReLUwithCutPrecision<PREC_NEW, PREC_OLD> {
    pub fn new(input: Int256) -> Self {
        assert!(PREC_NEW < PREC_OLD);

        let n2b: Num2Bits<254> = Num2Bits::new(input);
        let mut b2n_input: [u8; 253] = [0; 253];
        let diff: usize = PREC_OLD - PREC_NEW;

        for i in 0..253 {
            if i > 252 - diff {
                b2n_input[i] = 0;
            } else {
                b2n_input[i] = n2b.out()[diff + i];
            }
        }
        let b2n: Bits2Num<253> = Bits2Num::new(b2n_input.into());
        let output: Int256 = if n2b.out()[253].eq(&0) {
            b2n.out()
        } else {
            Int256::ZERO
        };

        ReLUwithCutPrecision {
            inp: input,
            out: output,
            num2Bits: n2b,
            bits2Num: b2n,
        }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }
}

impl<const PREC_NEW: usize, const PREC_OLD: usize> NewActivation
    for ReLUwithCutPrecision<PREC_NEW, PREC_OLD>
{
    const ABSOLUTE_PRECISION: usize = PREC_NEW;

    fn new(input: Int256) -> Self {
        Self::new(input)
    }

    fn out(&self) -> &Int256 {
        &self.out
    }
}
