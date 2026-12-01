use macro_utils::{CircuitIntrospect, CircuitIntrospectDynamic};
use traits::{
    auxfunc::field_sum,
    domains::Int256,
    introspect::CircuitNode,
    shaped_array::{Array, ShapedArray, ShapedVec},
};

#[derive(CircuitIntrospect)]
pub struct GetSumOfNElements<const LEN: usize> {
    pub inp: Array<LEN, Int256>,
    pub out: Int256,
}

impl<const LEN: usize> GetSumOfNElements<LEN> {
    pub fn process(inp: Array<LEN, Int256>, layer: &mut Self) {
        layer.out = inp.iter().fold(Int256::ZERO, |acc, &x| field_sum(acc, x));
        layer.inp = inp;
    }
}
#[derive(CircuitIntrospectDynamic)]
pub struct GetSumOfNElementsVec {
    inp: ShapedVec<Int256>,
    pub out: Int256,
}

impl GetSumOfNElementsVec {
    pub fn new(inp: Vec<Int256>) -> Self {
        GetSumOfNElementsVec {
            out: inp.iter().fold(Int256::ZERO, |acc, &x| field_sum(acc, x)),
            inp: ShapedVec::from(inp),
        }
    }
}
