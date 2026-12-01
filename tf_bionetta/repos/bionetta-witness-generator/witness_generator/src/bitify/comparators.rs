use crate::bitify::num2bits::Num2Bits;
use macro_utils::CircuitIntrospect;
use traits::{auxfunc::mod_inverse, domains::Int256, introspect::CircuitNode, shaped_array::Array};

#[derive(CircuitIntrospect)]
pub struct IsZero {
    pub inp: Int256,
    pub out: u8,
    pub inv: Int256,
}

impl IsZero {
    pub fn new(inp: Int256) -> Self {
        let out: u8 = if inp.eq(&Int256::ZERO) { 1 } else { 0 };
        let inv: Int256 = mod_inverse(inp);

        IsZero { inp, out, inv }
    }

    pub fn out(&self) -> u8 {
        self.out
    }
}
#[derive(CircuitIntrospect)]
pub struct IsEqual {
    pub inp: Array<2, Int256>,
    pub out: u8,
    pub isZero: IsZero,
}

impl IsEqual {
    pub fn new(inp: Array<2, Int256>) -> Self {
        let is_zero: IsZero = IsZero::new(inp[1] - inp[0]);
        let out: u8 = is_zero.out;

        IsEqual {
            inp,
            out,
            isZero: is_zero,
        }
    }

    pub fn out(&self) -> u8 {
        self.out
    }
}

/// Increment your LEN parameter by 1 before constructing this struct.
/// We need LEN + 1 to be passed as Num2Bits parameters, but
/// rust does not support arithmetic expression on constant generic parameters.
#[derive(CircuitIntrospect)]
pub struct LessThan<const LEN: usize> {
    pub inp: Array<2, Int256>,
    pub out: u8,
    pub n2b: Num2Bits<LEN>,
}

impl<const LEN: usize> LessThan<LEN> {
    pub fn new(lhs: Int256, rhs: Int256) -> LessThan<LEN> {
        let tmp = Int256::ONE << ((LEN - 1) as u8);
        let n2b_input: Int256 = lhs + tmp - rhs;
        let mut result: LessThan<LEN> = LessThan {
            inp: [lhs, rhs].into(),
            out: 0,
            n2b: Num2Bits::new(n2b_input),
        };
        result.out = 1 - result.n2b.out()[LEN - 1];

        result
    }

    pub fn out(&self) -> u8 {
        self.out
    }
}

/// Increment your LEN parameter by 1 before constructing this struct.
/// We need LEN + 1 to be passed as Num2Bits parameters, but
/// rust does not support arithmetic expression on constant generic parameters.
#[derive(CircuitIntrospect)]
pub struct LessEqThan<const LEN: usize> {
    pub inp: Array<2, Int256>,
    pub out: u8,
    pub lessThan: LessThan<LEN>,
}

impl<const LEN: usize> LessEqThan<LEN> {
    pub fn new(lhs: Int256, rhs: Int256) -> LessEqThan<LEN> {
        let mut result: LessEqThan<LEN> = LessEqThan {
            inp: [lhs, rhs].into(),
            out: 0,
            lessThan: LessThan::new(lhs, rhs + Int256::ONE),
        };
        result.out = result.lessThan.out;

        result
    }

    pub fn out(&self) -> u8 {
        self.out
    }
}

/// !!! Increment your LEN parameter by 1 before constructing this struct
#[derive(CircuitIntrospect)]
pub struct GreaterThan<const LEN: usize> {
    pub inp: Array<2, Int256>,
    pub out: u8,
    pub lt: LessThan<LEN>,
}

impl<const LEN: usize> GreaterThan<LEN> {
    pub fn new(lhs: Int256, rhs: Int256) -> GreaterThan<LEN> {
        let mut result: GreaterThan<LEN> = GreaterThan {
            inp: [lhs, rhs].into(),
            out: 0_u8,
            lt: LessThan::new(rhs, lhs),
        };
        result.out = result.lt.out;

        result
    }

    pub fn out(&self) -> u8 {
        self.out
    }
}

/// !!! Increment your LEN parameter by 1 before constructing this struct
#[derive(CircuitIntrospect)]
pub struct GreaterEqThan<const LEN: usize> {
    pub inp: Array<2, Int256>,
    pub out: u8,
    pub lt: LessThan<LEN>,
}

impl<const LEN: usize> GreaterEqThan<LEN> {
    pub fn new(lhs: Int256, rhs: Int256) -> GreaterEqThan<LEN> {
        let mut result: GreaterEqThan<LEN> = GreaterEqThan {
            inp: [lhs, rhs].into(),
            out: 0_u8,
            lt: LessThan::new(rhs, lhs + Int256::ONE),
        };
        result.out = result.lt.out;

        result
    }

    pub fn out(&self) -> u8 {
        self.out
    }
}
