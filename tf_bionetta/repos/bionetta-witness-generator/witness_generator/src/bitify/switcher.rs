use macro_utils::CircuitIntrospect;
use traits::{domains::Int256, introspect::CircuitNode, shaped_array::Array};

#[derive(CircuitIntrospect)]
pub struct Switcher {
    cond: u8,
    inp: Array<2, Int256>,
    out: Array<2, Int256>,
    aux: Int256,
}

impl Switcher {
    pub fn new(cond: u8, lhs: Int256, rhs: Int256) -> Switcher {
        let b: bool = cond == 1;
        let aux: Int256;
        let out1: Int256;
        let out2: Int256;

        if b {
            out1 = rhs;
            out2 = lhs;
            aux = rhs - lhs;
        } else {
            out1 = lhs;
            out2 = rhs;
            aux = Int256::ZERO;
        }

        Switcher {
            cond,
            inp: [lhs, rhs].into(),
            out: [out1, out2].into(),
            aux,
        }
    }

    pub fn out(&self) -> &[Int256; 2] {
        &self.out.data
    }
}
