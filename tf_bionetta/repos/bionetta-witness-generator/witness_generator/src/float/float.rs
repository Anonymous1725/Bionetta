use crate::{
    activation::generic::NewActivation,
    bitify::{
        comparators::{IsEqual, LessEqThan},
        num2bits::{Bits2Num, Num2Bits},
        switcher::Switcher,
    },
    float::float_func::{abs_in_chunks, inverse, sqrt},
};
use macro_utils::CircuitIntrospect;
use traits::{
    auxfunc::mod_inverse,
    domains::Int256,
    introspect::CircuitNode,
    numeric::{FIELD_BITS, RELU_VALUE},
    shaped_array::{Array, ShapedArray},
};
use traits::processing::Lookupable;

#[derive(CircuitIntrospect)]
pub struct CutPrecision<const PREC_NEW: usize, const PREC_OLD: usize> {
    pub inp: Int256,
    pub out: Int256,
    pub absInBits: Array<{ FIELD_BITS - 1 }, u8>,
    pub abs: Bits2Num<{ FIELD_BITS - 1 }>,
    pub sign: IsEqual,
    pub bits2Num: Bits2Num<{ FIELD_BITS - 1 }>,
    pub switcher: Switcher,
}

impl<const PREC_NEW: usize, const PREC_OLD: usize> CutPrecision<PREC_NEW, PREC_OLD> {
    pub fn new(inp: Int256) -> Self {
        let val: Int256 = inp.abs();

        let mut abs_in_bits: [u8; FIELD_BITS - 1] = [0; (FIELD_BITS - 1)];
        let treshold: usize = FIELD_BITS - 1;
        for i in 0..treshold {
            let bit = (val >> (i as u8)) & Int256::ONE;
            abs_in_bits[i as usize] = if bit.eq(&Int256::ZERO) { 0_u8 } else { 1_u8 };
        }

        let abs: Bits2Num<{ FIELD_BITS - 1 }> = Bits2Num::new(abs_in_bits.into());
        let sign: IsEqual = IsEqual::new([abs.out(), inp].into());
        let mut tmp: [u8; FIELD_BITS - 1] = [0; (FIELD_BITS - 1)];
        for i in 0..(FIELD_BITS - 1) {
            if i > (FIELD_BITS - 2) - (PREC_OLD - PREC_NEW) {
                tmp[i] = 0;
            } else {
                tmp[i] = abs_in_bits[PREC_OLD - PREC_NEW + i];
            }
        }
        let bits2num: Bits2Num<{ FIELD_BITS - 1 }> = Bits2Num::new(tmp.into());
        let switcher: Switcher = Switcher::new(
            1 - sign.out(),
            bits2num.out()
                * (if sign.out() == 1 {
                    Int256::ONE
                } else {
                    Int256::ZERO
                }),
            (Int256::ZERO - bits2num.out())
                * (Int256::ONE
                    - (if sign.out() == 1 {
                        Int256::ONE
                    } else {
                        Int256::ZERO
                    })),
        );
        let out: Int256 = switcher.out()[0];

        CutPrecision {
            inp,
            out,
            absInBits: abs_in_bits.into(),
            abs,
            sign,
            bits2Num: bits2num,
            switcher,
        }
    }
}

impl<const PREC_NEW: usize, const PREC_OLD: usize> NewActivation
    for CutPrecision<PREC_NEW, PREC_OLD>
{
    const ABSOLUTE_PRECISION: usize = PREC_NEW;

    fn new(input: Int256) -> Self {
        Self::new(input)
    }

    fn out(&self) -> &Int256 {
        &self.out
    }
}

#[macro_export]
macro_rules! MacroLookupCutPrecision {
    ($CHUNK_NEW: expr, $CHUNK_OLD: expr, $CHUNK_SIZE: expr) => {
        $crate::float::float::LookupCutPrecision<
            $CHUNK_NEW,
            $CHUNK_OLD,
            $CHUNK_SIZE,
            { traits::numeric::chunk_num($CHUNK_SIZE)},
        >
    };
}

#[derive(CircuitIntrospect)]
pub struct LookupCutPrecision<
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
    pub switcher: Switcher,
}
impl<
    const CHUNK_NEW: usize,
    const CHUNK_OLD: usize,
    const CHUNK_SIZE: usize,
    const CHUNK_NUM: usize,
> LookupCutPrecision<CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, CHUNK_NUM>
{
    pub fn new(inp: Int256) -> Self {
        let absInChunks: [u32; CHUNK_NUM] = abs_in_chunks::<CHUNK_SIZE, CHUNK_NUM>(inp);

        let abs: Int256 = inp.abs();
        let inv: Int256;
        let sign: u8;
        if inp >= Int256::ZERO {
            sign = 1;
            inv = Int256::ZERO;
        } else {
            sign = 0;
            inv = mod_inverse(inp - abs);
        }
        let mut chunk2Num: Int256 = Int256::ZERO;
        let mut pow: u8 = 0;

        for i in 0..CHUNK_NUM {
            if i as isize <= CHUNK_NUM as isize - 1 - (CHUNK_OLD as isize - CHUNK_NEW as isize) {
                chunk2Num = chunk2Num
                    + (Int256::from(absInChunks[(CHUNK_OLD - CHUNK_NEW) as usize + i]) << pow);
            }
            pow += CHUNK_SIZE as u8;
        }

        let lhs: Int256;
        let rhs: Int256;

        if sign == 1 {
            lhs = chunk2Num;
            rhs = Int256::ZERO;
        } else {
            lhs = Int256::ZERO;
            rhs = Int256::ZERO - chunk2Num;
        }
        let switcher: Switcher = Switcher::new(1 - sign, lhs, rhs);
        let out: Int256 = switcher.out()[0];

        LookupCutPrecision {
            inp,
            out,
            l00k4p: absInChunks.into(),
            inv,
            sign,
            switcher,
        }
    }
}

impl<
    const CHUNK_NEW: usize,
    const CHUNK_OLD: usize,
    const CHUNK_SIZE: usize,
    const CHUNK_NUM: usize,
> NewActivation for LookupCutPrecision<CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, CHUNK_NUM>
{
    const ABSOLUTE_PRECISION: usize = CHUNK_NEW;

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
> Lookupable for LookupCutPrecision<CHUNK_NEW, CHUNK_OLD, CHUNK_SIZE, CHUNK_NUM>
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
        self.l00k4p.iter().for_each(|chunk| {
            frequencies[*chunk as usize] += 1;
        });
    }
}

#[derive(CircuitIntrospect)]
pub struct FloatVectorCutPrecision<const LEN: usize, const PREC_NEW: usize, const PREC_OLD: usize> {
    pub inp: Array<LEN, Int256>,
    pub remPrec: Array<LEN, CutPrecision<PREC_NEW, PREC_OLD>>,
    pub out: Array<LEN, Int256>,
}

impl<const LEN: usize, const PREC_NEW: usize, const PREC_OLD: usize>
    FloatVectorCutPrecision<LEN, PREC_NEW, PREC_OLD>
{
    pub fn process(inp: Array<LEN, Int256>, layer: &mut Self) {
        (0..LEN).for_each(|i| {
            let tmp = CutPrecision::<PREC_NEW, PREC_OLD>::new(inp[i]);
            layer.out[i] = tmp.out;
            layer.remPrec[i] = tmp;
        });

        layer.inp = inp;
    }
}

#[macro_export]
macro_rules! MacroFloatVectorLookupCutPrecision {
    ($LENGTH: expr, $PREC_NEW: expr, $PREC_OLD: expr, $CHUNK_SIZE: expr) => {
        $crate::float::float::FloatVectorLookupCutPrecision<
            $LENGTH,
            $PREC_NEW,
            $PREC_OLD,
            $CHUNK_SIZE,
            { traits::numeric::chunk_num($CHUNK_SIZE)},
            { $crate::activation::lookup_relu::chunks_total_local($LENGTH, $CHUNK_SIZE)},
    >
    };
}
#[derive(CircuitIntrospect)]
pub struct FloatVectorLookupCutPrecision<
    const LENGTH: usize,
    const PREC_NEW: usize,
    const PREC_OLD: usize,
    const CHUNK_SIZE: usize,
    const CHUNK_NUM: usize,
    const CHUNKS_TOTAL: usize,
> {
    pub inp: Array<LENGTH, Int256>,
    pub remPrec: Array<LENGTH, LookupCutPrecision<PREC_NEW, PREC_OLD, CHUNK_SIZE, CHUNK_NUM>>,
    pub out: Array<LENGTH, Int256>,
    pub chunks: Array<CHUNKS_TOTAL, u32>,
}

impl<
    const LENGTH: usize,
    const PREC_NEW: usize,
    const PREC_OLD: usize,
    const CHUNK_SIZE: usize,
    const CHUNK_NUM: usize,
    const CHUNKS_TOTAL: usize,
> FloatVectorLookupCutPrecision<LENGTH, PREC_NEW, PREC_OLD, CHUNK_SIZE, CHUNK_NUM, CHUNKS_TOTAL>
{
    pub fn process(inp: Array<LENGTH, Int256>, layer: &mut Self) {
        (0..LENGTH).for_each(|i| {
            let tmp = LookupCutPrecision::<PREC_NEW, PREC_OLD, CHUNK_SIZE, CHUNK_NUM>::new(inp[i]);
            layer.out[i] = tmp.out;
            layer.remPrec[i] = tmp;

            for j in 0..CHUNK_NUM {
                layer.chunks[i * CHUNK_NUM + j] = layer.remPrec[i].l00k4p[j];
            }
        });

        layer.inp = inp;
    }

    pub fn constraints() -> u64 {
        LENGTH as u64 * RELU_VALUE
    }
}

impl<
    const LENGTH: usize,
    const PREC_NEW: usize,
    const PREC_OLD: usize,
    const CHUNK_SIZE: usize,
    const CHUNK_NUM: usize,
    const CHUNKS_TOTAL: usize,
> Lookupable
    for FloatVectorLookupCutPrecision<
        LENGTH,
        PREC_NEW,
        PREC_OLD,
        CHUNK_SIZE,
        CHUNK_NUM,
        CHUNKS_TOTAL,
    >
{
    const CHUNKS_NUM: usize = CHUNKS_TOTAL;

    fn chunks(&self) -> Vec<&[u32]> {
        let mut res = Vec::new();
        self.remPrec.iter().for_each(|prec| {
            res.extend(prec.chunks());
        });
        res
    }

    fn gather_chunks(&self) -> Vec<u32> {
        let mut res = Vec::with_capacity(CHUNKS_TOTAL);
        self.remPrec.iter().for_each(|prec| {
            res.extend(prec.l00k4p.data);
        });
        res
    }

    fn update_frequencies(&self, frequencies: &mut [u32]) {
        self.remPrec.iter().for_each(|prec| {
            prec.update_frequencies(frequencies);
        });
    }
}

/// Increment your LEN parameter by 1 before constructing this struct.
/// We need LEN + 1 to be passed as Num2Bits parameters, but
/// rust does not support arithmetic expression on constant generic parameters.
#[derive(CircuitIntrospect)]
pub struct FloatInverse<const LEN: usize, const RANGE: usize, const PREC: u8> {
    pub inp: Int256,
    pub out: Int256,
    pub sq1: Int256,
    pub sq2: Int256,
    pub sq3: Int256,
    pub n2b: Num2Bits<RANGE>,
    pub less1: LessEqThan<LEN>,
    pub less2: LessEqThan<LEN>,
}

impl<const LEN: usize, const RANGE: usize, const PREC: u8> FloatInverse<LEN, RANGE, PREC> {
    pub fn new(input: Int256) -> Self {
        let inv: Int256 = inverse(input, PREC);
        let out: Int256 = inv;
        let n2b: Num2Bits<RANGE> = Num2Bits::new(out);
        let tmp: Int256 = Int256::ONE << (PREC << 1);
        let prod: Int256 = input * inv;
        let sq1: Int256 = prod - tmp;
        let sq2: Int256 = prod - input - tmp;
        let sq3: Int256 = prod + input - tmp;
        let less1: LessEqThan<LEN> = LessEqThan::new(sq1 * sq1, sq2 * sq2);
        let less2: LessEqThan<LEN> = LessEqThan::new(sq1 * sq1, sq3 * sq3);

        FloatInverse {
            inp: input,
            out,
            sq1,
            sq2,
            sq3,
            n2b,
            less1,
            less2,
        }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }
}

#[derive(CircuitIntrospect)]
pub struct FloatSqrt<const LEN: usize, const RANGE: usize> {
    pub inp: Int256,
    pub out: Int256,
    pub sq1: Int256,
    pub sq2: Int256,
    pub sq3: Int256,
    pub n2b: Num2Bits<RANGE>,
    pub less1: LessEqThan<LEN>,
    pub less2: LessEqThan<LEN>,
}

impl<const LEN: usize, const RANGE: usize> FloatSqrt<LEN, RANGE> {
    pub fn new(inp: Int256) -> Self {
        let out: Int256 = sqrt(inp);
        let n2b: Num2Bits<RANGE> = Num2Bits::new(out);
        let sq1: Int256 = out * out - inp;
        let sq2: Int256 = (out - Int256::ONE) * (out - Int256::ONE) - inp;
        let sq3: Int256 = (out + Int256::ONE) * (out + Int256::ONE) - inp;
        let less1: LessEqThan<LEN> = LessEqThan::new(sq1 * sq1, sq2 * sq2);
        let less2: LessEqThan<LEN> = LessEqThan::new(sq1 * sq1, sq3 * sq3);

        FloatSqrt {
            inp,
            out,
            sq1,
            sq2,
            sq3,
            n2b,
            less1,
            less2,
        }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }
}

#[cfg(feature = "prec_track")]
mod float_prec_tracker {

    use super::{FloatVectorCutPrecision, FloatVectorLookupCutPrecision};
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<const LEN: usize, const PREC_NEW: usize, const PREC_OLD: usize> TrackerSpecializator
        for FloatVectorCutPrecision<LEN, PREC_NEW, PREC_OLD>
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }

    impl<
        const LENGTH: usize,
        const PREC_NEW: usize,
        const PREC_OLD: usize,
        const CHUNK_SIZE: usize,
        const CHUNK_NUM: usize,
        const CHUNKS_TOTAL: usize,
    > TrackerSpecializator
        for FloatVectorLookupCutPrecision<
            LENGTH,
            PREC_NEW,
            PREC_OLD,
            CHUNK_SIZE,
            CHUNK_NUM,
            CHUNKS_TOTAL,
        >
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }
}