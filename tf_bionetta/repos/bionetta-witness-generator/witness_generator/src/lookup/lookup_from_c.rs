use macro_utils::CircuitIntrospect;
use traits::{
    domains::{Int256, Uint256},
    introspect::CircuitNode,
    processing::Computable,
    shaped_array::Array,
};

// Lookup computation is done on C++ side, this code is for debugging

pub struct LookupInputC {
    pub rand: Int256,
    pub inv1: Box<[u64]>,
    pub inv2: Box<[u64]>,
    pub prod: Box<[u64]>,
}

#[derive(CircuitIntrospect)]
pub struct LookupC<const CHUNKS_TOTAL: usize, const LOOKUP_SIZE: usize> {
    pub rand: Int256,
    pub inv1: Array<CHUNKS_TOTAL, Int256>,
    pub inv2: Array<LOOKUP_SIZE, Int256>,
    pub prod: Array<LOOKUP_SIZE, Int256>,
}

impl<const CHUNKS_TOTAL: usize, const LOOKUP_SIZE: usize> LookupC<CHUNKS_TOTAL, LOOKUP_SIZE> {
    pub fn new(input: LookupInputC, layer: &mut Self) {
        layer.rand = input.rand;

        layer.inv1 = from_digits_slice::<CHUNKS_TOTAL>(input.inv1).into();
        layer.inv2 = from_digits_slice::<LOOKUP_SIZE>(input.inv2).into();
        layer.prod = from_digits_slice::<LOOKUP_SIZE>(input.prod).into();
    }
}

fn from_digits_slice<const LENGTH: usize>(inp: Box<[u64]>) -> [Int256; LENGTH] {
    let res: [Int256; LENGTH] = core::array::from_fn(|i| {
        let ind: usize = i << 2;
        Uint256::from_digits([inp[ind], inp[ind + 1], inp[ind + 2], inp[ind + 3]]).cast_signed()
    });
    res
}

impl<const CHUNKS_TOTAL: usize, const LOOKUP_SIZE: usize> Computable
    for LookupC<CHUNKS_TOTAL, LOOKUP_SIZE>
{
    type Input = LookupInputC;

    fn process(input: Self::Input, layer: &mut Box<Self>) {
        Self::new(input, layer);
    }
}
