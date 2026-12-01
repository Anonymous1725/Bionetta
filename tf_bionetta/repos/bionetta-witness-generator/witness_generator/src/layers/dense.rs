use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256,
    introspect::CircuitNode,
    numeric::DeserializeWeight,
    shaped_array::{Array, Array3d},
};

pub const fn cwh(channels: usize, height: usize, width: usize) -> usize {
    channels * width * height
}

#[derive(CircuitIntrospect)]
pub struct Dense<const SIZE_IN: usize, const SIZE_OUT: usize> {
    pub inp: Array<SIZE_IN, Int256>,
    pub out: Array<SIZE_OUT, Int256>,
}

impl<const SIZE_IN: usize, const SIZE_OUT: usize> Dense<SIZE_IN, SIZE_OUT> {
    pub fn process(
        inp: Array<SIZE_IN, Int256>,
        w: &[[[u64; 4]; SIZE_IN]; SIZE_OUT],
        b: &[[u64; 4]; SIZE_OUT],
        layer: &mut Self,
    ) {
        (0..SIZE_OUT).for_each(|j| {
            let mut sum = Int256::ZERO;

            (0..SIZE_IN).for_each(|i| {
                sum += inp[i] * w[j][i].deserialize_weight();
            });

            layer.out[j] = sum + b[j].deserialize_weight();
        });

        layer.inp = inp;
    }

    pub fn constraints() -> u64 {
        0 // If there no activation
    }
}

#[derive(CircuitIntrospect)]
pub struct DenseWithBN<const SIZE_IN: usize, const SIZE_OUT: usize> {
    pub inp: Array<SIZE_IN, Int256>,
    pub out: Array<SIZE_OUT, Int256>,
}
impl<const SIZE_IN: usize, const SIZE_OUT: usize> DenseWithBN<SIZE_IN, SIZE_OUT> {
    pub fn process(
        inp: Array<SIZE_IN, Int256>,
        W: &[[[u64; 4]; SIZE_IN]; SIZE_OUT],
        b: &[[u64; 4]; SIZE_OUT],
        multiplier: &[[u64; 4]; SIZE_OUT],
        adder: &[[u64; 4]; SIZE_OUT],
        layer: &mut Self,
    ) {
        (0..SIZE_OUT).for_each(|j| {
            let mut sum = Int256::ZERO;
            (0..SIZE_IN).for_each(|i| {
                sum = sum
                    + inp[i] * multiplier[j].deserialize_weight() * W[j][i].deserialize_weight();
            });
            layer.out[j] = sum
                + b[j].deserialize_weight() * multiplier[j].deserialize_weight()
                + adder[j].deserialize_weight();
        });

        layer.inp = inp;
    }
}

#[macro_export]
macro_rules! MacroFlatten {
    ($WIDTH: expr, $HEIGHT: expr, $CHANNELS: expr, $SIZE_OUT: expr) => {
        $crate::layers::dense::Flatten<
            $WIDTH,
            $HEIGHT,
            $CHANNELS,
            $SIZE_OUT,
            {$crate::layers::dense::cwh($CHANNELS, $HEIGHT, $WIDTH)},
        >
    };
}

#[derive(CircuitIntrospect)]
pub struct Flatten<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const SIZE_OUT: usize,
    const CWH: usize,
> {
    pub inp: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
    pub mlp: Dense<CWH, SIZE_OUT>,
    pub out: Array<SIZE_OUT, Int256>,
}

impl<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const SIZE_OUT: usize,
    const CWH: usize,
> Flatten<WIDTH, HEIGHT, CHANNELS, SIZE_OUT, CWH>
{
    pub fn process(
        inp: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
        w: &[[[u64; 4]; CWH]; SIZE_OUT],
        b: &[[u64; 4]; SIZE_OUT],
        layer: &mut Self,
    ) {
        let mut mlp_in = [Int256::ZERO; CWH];
        for i in 0..CHANNELS {
            for j in 0..HEIGHT {
                for k in 0..WIDTH {
                    mlp_in[i + j * CHANNELS * WIDTH + k * CHANNELS] = inp[i][j][k];
                }
            }
        }

        Dense::<CWH, SIZE_OUT>::process(mlp_in.into(), w, b, &mut layer.mlp);
        layer.out = layer.mlp.out;
        layer.inp = inp;
    }
}

// Precision tracker impl
// --------------------------------------

#[cfg(feature = "prec_track")]
mod dense_prec_tracker {

    use super::{Dense, DenseWithBN, Flatten};
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<const SIZE_IN: usize, const SIZE_OUT: usize> TrackerSpecializator
        for Dense<SIZE_IN, SIZE_OUT>
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }

    impl<const SIZE_IN: usize, const SIZE_OUT: usize> TrackerSpecializator
        for DenseWithBN<SIZE_IN, SIZE_OUT>
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }

    impl<
        const WIDTH: usize,
        const HEIGHT: usize,
        const CHANNELS: usize,
        const SIZE_OUT: usize,
        const CWH: usize,
    > TrackerSpecializator for Flatten<WIDTH, HEIGHT, CHANNELS, SIZE_OUT, CWH>
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }
}
