use super::add_padding::AddPadding;
use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256, introspect::CircuitNode, numeric::DeserializeWeight, shaped_array::Array3d,
};

pub const fn filter_elements(filter: usize) -> usize {
    filter * filter
}

pub const fn channels_out(channels_in: usize, depth_multiplier: usize) -> usize {
    channels_in * depth_multiplier
}

#[macro_export]
macro_rules! MacroDepthwiseConv2D{
    ($LENGTH_IN: expr, $CHANNELS_IN: expr, $LENGTH_OUT: expr, $DEPTH_MULTIPLIER: expr, $FILTER: expr, $STRIDE: expr) => {
        $crate::layers::depthwise_conv::DepthwiseConv2D<
        $LENGTH_IN,
        $CHANNELS_IN,
        $LENGTH_OUT,
        $DEPTH_MULTIPLIER,
        $FILTER,
        $STRIDE,
        {$crate::layers::conv2d::padding_left($LENGTH_IN, $FILTER, $STRIDE)},
        {$crate::layers::conv2d::padding_right($LENGTH_IN, $FILTER, $STRIDE)},
        {$crate::layers::depthwise_conv::filter_elements($FILTER)},
        {$crate::layers::depthwise_conv::channels_out($CHANNELS_IN, $DEPTH_MULTIPLIER)},
        {$crate::layers::conv2d::width_height_count($LENGTH_IN, $FILTER, $STRIDE)}, // WIDTH_OUT
        {$crate::layers::conv2d::width_height_count($LENGTH_IN, $FILTER, $STRIDE)}, // HEIGHT_OUT
        >
    };
}

#[derive(CircuitIntrospect)]
pub struct DepthwiseConv2D<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const LENGTH_OUT: usize,
    const DEPTH_MULTIPLIER: usize,
    const FILTER: usize,
    const STRIDE: usize,
    const PADDING_LEFT: usize,
    const PADDING_RIGHT: usize,
    const FILTER_ELEMENTS: usize,
    const CHANNELS_OUT: usize,
    const WIDTH_OUT: usize,
    const HEIGHT_OUT: usize,
> {
    pub inp: Array3d<LENGTH_IN, LENGTH_IN, CHANNELS_IN, Int256>,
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
    pub out: Array3d<LENGTH_OUT, LENGTH_OUT, CHANNELS_OUT, Int256>,
}

impl<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const LENGTH_OUT: usize,
    const DEPTH_MULTIPLIER: usize,
    const FILTER: usize,
    const STRIDE: usize,
    const PADDING_LEFT: usize,
    const PADDING_RIGHT: usize,
    const FILTER_ELEMENTS: usize,
    const CHANNELS_OUT: usize,
    const WIDTH_OUT: usize,
    const HEIGHT_OUT: usize,
>
    DepthwiseConv2D<
        LENGTH_IN,
        CHANNELS_IN,
        LENGTH_OUT,
        DEPTH_MULTIPLIER,
        FILTER,
        STRIDE,
        PADDING_LEFT,
        PADDING_RIGHT,
        FILTER_ELEMENTS,
        CHANNELS_OUT,
        WIDTH_OUT,
        HEIGHT_OUT,
    >
{
    pub fn process(
        inp: Array3d<LENGTH_IN, LENGTH_IN, CHANNELS_IN, Int256>,
        weights: &[[[[[u64; 4]; DEPTH_MULTIPLIER]; CHANNELS_IN]; FILTER]; FILTER],
        bias: [[u64; 4]; CHANNELS_OUT],
        layer: &mut Self,
    ) {
        AddPadding::<
            LENGTH_IN,
            LENGTH_IN,
            CHANNELS_IN,
            PADDING_LEFT,
            PADDING_LEFT,
            PADDING_RIGHT,
            PADDING_RIGHT,
            WIDTH_OUT,
            HEIGHT_OUT,
        >::process(inp, &mut layer.padded_inp);

        for r1 in 0..CHANNELS_OUT {
            for r2 in 0..LENGTH_OUT {
                for r3 in 0..LENGTH_OUT {
                    let mut sum: Int256 = Int256::ZERO;

                    let input_channel = r1 / DEPTH_MULTIPLIER;
                    let depth_idx = r1 % DEPTH_MULTIPLIER;

                    for j in 0..FILTER {
                        for k in 0..FILTER {
                            sum = sum
                                + weights[j][k][input_channel][depth_idx].deserialize_weight()
                                    * layer.padded_inp.out[input_channel][j + r2 * STRIDE]
                                        [k + r3 * STRIDE];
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
mod dense_prec_tracker {

    use super::DepthwiseConv2D;
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<
        const LENGTH_IN: usize,
        const CHANNELS_IN: usize,
        const LENGTH_OUT: usize,
        const DEPTH_MULTIPLIER: usize,
        const FILTER: usize,
        const STRIDE: usize,
        const PADDING_BEF: usize,
        const PADDING_AFT: usize,
        const FILTER_ELEMENTS: usize,
        const CHANNELS_OUT: usize,
        const WIDTH_OUT: usize,
        const HEIGHT_OUT: usize,
    > TrackerSpecializator
        for DepthwiseConv2D<
            LENGTH_IN,
            CHANNELS_IN,
            LENGTH_OUT,
            DEPTH_MULTIPLIER,
            FILTER,
            STRIDE,
            PADDING_BEF,
            PADDING_AFT,
            FILTER_ELEMENTS,
            CHANNELS_OUT,
            WIDTH_OUT,
            HEIGHT_OUT,
        >
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }
}
