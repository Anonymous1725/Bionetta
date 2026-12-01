use macro_utils::CircuitIntrospect;
use traits::domains::Int256;
use traits::{introspect::CircuitNode, numeric::FIELD_CHAR, shaped_array::Array};

#[derive(CircuitIntrospect)]
pub struct Num2Bits<const LEN: usize> {
    inp: Int256,
    out: Array<LEN, u8>,
}

impl<const LEN: usize> Num2Bits<LEN> {
    pub fn new(inp: Int256) -> Self {
        let mut out: [u8; LEN] = [0; LEN];
        let mut bit_pointer: Int256 = Int256::ONE;
        let conv: Int256 = if inp < Int256::ZERO {
            FIELD_CHAR + inp
        } else {
            inp
        };
        for i in 0..LEN {
            out[i] = ((conv & bit_pointer) == bit_pointer) as u8;
            bit_pointer = bit_pointer << 1;
        }
        Num2Bits {
            inp,
            out: out.into(),
        }
    }

    pub fn out(&self) -> &[u8; LEN] {
        &self.out.data
    }
}

#[derive(CircuitIntrospect)]
pub struct Bits2Num<const LEN: usize> {
    inp: Array<LEN, u8>,
    out: Int256,
}

impl<const LEN: usize> Bits2Num<LEN> {
    pub fn new(inp: Array<LEN, u8>) -> Bits2Num<LEN> {
        let mut out: Int256 = Int256::ZERO;
        let mut bit: Int256 = Int256::ONE;
        for i in 0..LEN {
            out = if inp[i] == 1 { out | bit } else { out };
            bit = bit << 1;
        }
        Bits2Num { inp, out }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }
}
