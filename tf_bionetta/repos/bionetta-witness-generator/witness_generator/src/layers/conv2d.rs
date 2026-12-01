use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256,
    introspect::CircuitNode,
    numeric::DeserializeWeight,
    shaped_array::Array3d,
};

use super::add_padding::AddPadding;

const fn sub_or_zero(a: usize, b: usize) -> usize {
    if a > b {
        a - b
    }
    else {
        0
    }
}

//pub const fn stride(length_in: usize, length_out: usize) -> usize {
//    length_in / length_out
//}
//
//pub const fn padding_bef(length_in: usize, length_out: usize, filter: usize) -> usize {
//    (filter - stride(length_in, length_out)) >> 1
//}
//
//pub const fn padding_aft(length_in: usize, length_out: usize, filter: usize) -> usize {
//    padding_bef(length_in, length_out, filter) + ((filter - stride(length_in, length_out)) & 1)
//}


// Formulas derived assuming WIDTH == HEIGHT, hence paddings: left == top, right == bottom

pub const fn padding_along(len_in: usize, filter: usize, stride: usize) -> usize {
    if len_in % stride == 0 {
        sub_or_zero(filter, stride)
    }
    else {
        sub_or_zero(filter, len_in % stride)
    }
}

pub const fn padding_left(len_in: usize, filter: usize, stride: usize) -> usize {
    padding_along(len_in, filter, stride) / 2
}

pub const fn padding_right(len_in: usize, filter: usize, stride: usize) -> usize {
    padding_along(len_in, filter, stride) - padding_left(len_in, filter, stride)
}

pub const fn filter_elements(filter: usize, channels_in: usize) -> usize {
    filter * filter * channels_in
}
pub const fn width_height_count(len_in: usize, filter: usize, stride: usize) -> usize {
    len_in + padding_left(len_in, filter, stride) + padding_right(len_in, filter, stride)
}

#[macro_export]
macro_rules! MacroConv2D {
    ($LENGTH_IN: expr, $CHANNELS_IN: expr, $LENGTH_OUT: expr, $CHANNELS_OUT: expr, $FILTER: expr, $STRIDE: expr) => {
        $crate::layers::conv2d::Conv2D<
        $LENGTH_IN,
        $CHANNELS_IN,
        $LENGTH_OUT,
        $CHANNELS_OUT,
        $FILTER,
        $STRIDE,
        {$crate::layers::conv2d::padding_left($LENGTH_IN, $FILTER, $STRIDE)},
        {$crate::layers::conv2d::padding_right($LENGTH_IN, $FILTER, $STRIDE)},
        {$crate::layers::conv2d::filter_elements($FILTER, $CHANNELS_IN)},
        {$crate::layers::conv2d::width_height_count($LENGTH_IN, $FILTER, $STRIDE)}, // WIDTH_OUT
        {$crate::layers::conv2d::width_height_count($LENGTH_IN, $FILTER, $STRIDE)}  // HEIGHT_OUT
        >
    };
}

#[derive(CircuitIntrospect)]
pub struct Conv2D<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const LENGTH_OUT: usize,
    const CHANNELS_OUT: usize,
    const FILTER: usize,
    const STRIDE: usize,
    const PADDING_LEFT: usize,
    const PADDING_RIGHT: usize,
    const FILTER_ELEMENTS: usize,
    const WIDTH_OUT: usize,
    const HEIGHT_OUT: usize,
> {
    pub inp: Array3d<LENGTH_IN, LENGTH_IN, CHANNELS_IN, Int256>,
    pub out: Array3d<LENGTH_OUT, LENGTH_OUT, CHANNELS_OUT, Int256>,
    pub padded_inp: AddPadding<
        LENGTH_IN,
        LENGTH_IN,
        CHANNELS_IN,
        PADDING_LEFT,
        PADDING_LEFT,
        PADDING_RIGHT,
        PADDING_RIGHT,
        WIDTH_OUT,
        HEIGHT_OUT,
    >,
}

impl<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const LENGTH_OUT: usize,
    const CHANNELS_OUT: usize,
    const FILTER: usize,
    const STRIDE: usize,
    const PADDING_LEFT: usize,
    const PADDING_RIGHT: usize,
    const FILTER_ELEMENTS: usize,
    const WIDTH_OUT: usize,
    const HEIGHT_OUT: usize,
>
    Conv2D<
        LENGTH_IN,
        CHANNELS_IN,
        LENGTH_OUT,
        CHANNELS_OUT,
        FILTER,
        STRIDE,
        PADDING_LEFT,
        PADDING_RIGHT,
        FILTER_ELEMENTS,
        WIDTH_OUT,
        HEIGHT_OUT,
    >
{
    pub fn process(
        inp: Array3d<LENGTH_IN, LENGTH_IN, CHANNELS_IN, Int256>,
        // since its only used in weights probably not worth it to add 4d array wrapper
        weights: &[[[[[u64; 4]; CHANNELS_OUT]; CHANNELS_IN]; FILTER]; FILTER],
        bias: [[u64; 4]; CHANNELS_OUT],
        layer: &mut Self,
    ) {
        AddPadding::process(inp, &mut layer.padded_inp);

        for r1 in 0..CHANNELS_OUT {
            for r2 in 0..LENGTH_OUT {
                for r3 in 0..LENGTH_OUT {
                    let mut sum: Int256 = Int256::ZERO;
                    for i in 0..CHANNELS_IN {
                        for j in 0..FILTER {
                            for k in 0..FILTER {
                                sum += weights[j][k][i][r1].deserialize_weight()
                                    * layer.padded_inp.out[i][j + r2 * STRIDE][k + r3 * STRIDE];
                            }
                        }
                    }
                    layer.out[r1][r2][r3] = sum + bias[r1].deserialize_weight();
                }
            }
        }

        layer.inp = inp;
    }

    pub fn constraints() -> u64 {
        0 // If there no activation
    }
}

#[cfg(feature = "prec_track")]
mod conv_prec_tracker {

    use super::Conv2D;
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<
        const LENGTH_IN: usize,
        const CHANNELS_IN: usize,
        const LENGTH_OUT: usize,
        const CHANNELS_OUT: usize,
        const FILTER: usize,
        const STRIDE: usize,
        const PADDING_BEF: usize,
        const PADDING_AFT: usize,
        const FILTER_ELEMENTS: usize,
        const WIDTH_OUT: usize,
        const HEIGHT_OUT: usize,
    > TrackerSpecializator
        for Conv2D<
            LENGTH_IN,
            CHANNELS_IN,
            LENGTH_OUT,
            CHANNELS_OUT,
            FILTER,
            STRIDE,
            PADDING_BEF,
            PADDING_AFT,
            FILTER_ELEMENTS,
            WIDTH_OUT,
            HEIGHT_OUT,
        >
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| {
                res = max(res, x.abs().bits());
            });
            res
        }
    }
}
