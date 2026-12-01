use crate::int::arithmetic::GetSumOfNElements;
use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256,
    introspect::CircuitNode,
    shaped_array::{Array, Array2d},
};

// NOT SURE BUT LOOKS LIKE THESE ARE NOT USED

#[derive(CircuitIntrospect)]
pub struct MatrVecMul<const MATR_ROW: usize, const MATR_COL: usize, const VEC_SIZE: usize> {
    pub matr: Array2d<MATR_COL, MATR_ROW, i64>,
    pub vec: Array<VEC_SIZE, Int256>,

    pub out: Array<MATR_ROW, Int256>,
    pub sum: Array<MATR_ROW, GetSumOfNElements<VEC_SIZE>>,
}

impl<const MATR_ROW: usize, const MATR_COL: usize, const VEC_SIZE: usize>
    MatrVecMul<MATR_ROW, MATR_COL, VEC_SIZE>
{
    pub fn process(
        matr: Array2d<MATR_COL, MATR_ROW, i64>,
        vec: Array<VEC_SIZE, Int256>,
        layer: &mut Self,
    ) {
        assert!(MATR_COL == VEC_SIZE);

        (0..MATR_ROW).for_each(|i| {
            let inp: [Int256; VEC_SIZE] =
                core::array::from_fn(|k| Int256::from(matr[i][k]) * vec[k]);
            GetSumOfNElements::process(inp.into(), &mut layer.sum[i]);
            layer.out[i] = layer.sum[i].out;
        });
        layer.matr = matr;
        layer.vec = vec;
    }
}

#[derive(CircuitIntrospect)]
pub struct VecAdd<const LENGTH: usize> {
    pub in1: Array<LENGTH, Int256>,
    pub in2: Array<LENGTH, Int256>,
    pub out: Array<LENGTH, Int256>,
}

impl<const LENGTH: usize> VecAdd<LENGTH> {
    pub fn process(in1: Array<LENGTH, Int256>, in2: Array<LENGTH, &str>, layer: &mut Self) {
        let casted: [Int256; LENGTH] =
            core::array::from_fn(|i| Int256::from_str_radix(in2[i], 10).unwrap());

        (0..LENGTH).for_each(|i| {
            layer.out[i] = in1[i] + casted[i];
        });

        layer.in1 = in1;
        layer.in2 = casted.into();
    }
}
