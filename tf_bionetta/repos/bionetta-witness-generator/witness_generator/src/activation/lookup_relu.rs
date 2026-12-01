use crate::{activation::generic::NewActivation, float::float_func::abs_in_chunks};
use macro_utils::CircuitIntrospect;
use traits::numeric::chunk_num;
use traits::processing::Lookupable;
use traits::shaped_array::ShapedArray;
use traits::{auxfunc::mod_inverse, domains::Int256, introspect::CircuitNode, shaped_array::Array};

pub const fn chunks_total_local(length: usize, chunk_size: usize) -> usize {
    length * chunk_num(chunk_size)
}

#[derive(CircuitIntrospect)]
pub struct LookupReLU<
    const CHUNK_NEW: usize,
    const CHUNK_OLD: usize,
    const CHUNK_SIZE: usize,
    const CHUNK_NUM: usize, // = (FIELD_BITS - 1) / (CHUNK_SIZE as usize)
> {
    pub inp: Int256,
    pub out: Int256,
    pub l00k4p: Array<CHUNK_NUM, u32>,
    pub inv: Int256,
    pub sign: u8,
}
impl<
    const CHUNK_NEW: usize,
    const CHUNK_OLD: usize,
    const CHUNK_SIZE: usize,
    const CHUNK_NUM: usize,
> LookupReLU<CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, CHUNK_NUM>
{
    pub fn new(inp: Int256) -> Self {
        let abs: Int256 = inp.abs();
        //let absInChunks = abs_in_chunks::<CHUNK_SIZE, CHUNK_NUM>(inp);
        let l00k4p: [u32; CHUNK_NUM] = abs_in_chunks::<CHUNK_SIZE, CHUNK_NUM>(abs);
        let inv: Int256;
        let sign: u8;
        if inp >= Int256::ZERO {
            sign = 1;
            inv = Int256::ZERO;
        } else {
            sign = 0;
            inv = mod_inverse(inp - abs);
        }

        let out: Int256 = if sign == 0 {
            Int256::ZERO
        } else {
            inp >> { (CHUNK_OLD - CHUNK_NEW) * CHUNK_SIZE }
        };

        LookupReLU {
            inp,
            out,
            l00k4p: l00k4p.into(),
            inv,
            sign,
        }
    }
}

impl<
    const CHUNK_NEW: usize,
    const CHUNK_OLD: usize,
    const CHUNK_SIZE: usize,
    const CHUNK_NUM: usize,
> NewActivation for LookupReLU<CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, CHUNK_NUM>
{
    const ABSOLUTE_PRECISION: usize = CHUNK_NEW * CHUNK_SIZE;

    fn new(input: Int256) -> Self {
        Self::new(input)
    }

    fn out(&self) -> &Int256 {
        &self.out
    }
}

impl<
    const CHUNK_NEW: usize,
    const CHUNK_OLD: usize,
    const CHUNK_SIZE: usize,
    const CHUNK_NUM: usize,
> Lookupable for LookupReLU<CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, CHUNK_NUM>
{
    const CHUNKS_NUM: usize = CHUNK_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        let mut res = Vec::new();
        res.push(self.l00k4p.data.as_slice());
        res
    }

    fn gather_chunks(&self) -> Vec<u32> {
        self.l00k4p.data.to_vec()
    }

    fn update_frequencies(&self, frequencies: &mut [u32]) {
        self.l00k4p
            .iter()
            .for_each(|chunk| frequencies[*chunk as usize] += 1);
    }
}
