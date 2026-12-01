use macro_utils::CircuitIntrospect;
use traits::{domains::Int256, introspect::CircuitNode, shaped_array::Array3d};

// Same formula for width and height out
pub const fn width_out(width_in: usize, padding_left: usize, padding_right: usize) -> usize {
    width_in + padding_left + padding_right
}

#[macro_export]
macro_rules! MacroAddPadding {
    ($WIDTH_IN: expr, $HEIGHT_IN: expr, $CHANNELS: expr, $PADDING_LEFT: expr, $PADDING_TOP: expr, $PADDING_RIGHT: expr, $PADDING_BOT: expr) => {
        $crate::layers::add_padding::AddPadding<
        $WIDTH_IN,
        $HEIGHT_IN,
        $CHANNELS,
        $PADDING_LEFT,
        $PADDING_TOP,
        $PADDING_RIGHT,
        $PADDING_BOT,
        {$crate::layers::add_padding::width_out($WIDTH_IN, $PADDING_LEFT, $PADDING_RIGHT)}, // WIDTH_OUT,
        {$crate::layers::add_padding::width_out($HEIGHT_IN, $PADDING_TOP, $PADDING_BOT)}, // HEIGHT_OUT,
        >
    };
}
#[derive(CircuitIntrospect)]
pub struct AddPadding<
    const WIDTH_IN: usize,
    const HEIGHT_IN: usize,
    const CHANNELS: usize,
    const PADDING_LEFT: usize,
    const PADDING_TOP: usize,
    const PADDING_RIGHT: usize,
    const PADDING_BOT: usize,
    const WIDTH_OUT: usize,
    const HEIGHT_OUT: usize,
> {
    pub inp: Array3d<HEIGHT_IN, WIDTH_IN, CHANNELS, Int256>,
    pub out: Array3d<HEIGHT_OUT, WIDTH_OUT, CHANNELS, Int256>,
}

impl<
    const WIDTH_IN: usize,
    const HEIGHT_IN: usize,
    const CHANNELS: usize,
    const PADDING_LEFT: usize,
    const PADDING_TOP: usize,
    const PADDING_RIGHT: usize,
    const PADDING_BOT: usize,
    const WIDTH_OUT: usize,
    const HEIGHT_OUT: usize,
>
    AddPadding<
        WIDTH_IN,
        HEIGHT_IN,
        CHANNELS,
        PADDING_LEFT,
        PADDING_TOP,
        PADDING_RIGHT,
        PADDING_BOT,
        WIDTH_OUT,
        HEIGHT_OUT,
    >
{
    pub fn process(inp: Array3d<HEIGHT_IN, WIDTH_IN, CHANNELS, Int256>, layer: &mut Self) {
        for r in 0..CHANNELS {
            for i in 0..WIDTH_OUT {
                for j in 0..HEIGHT_OUT {
                    if i < PADDING_LEFT {
                        layer.out[r][i][j] = Int256::ZERO;
                    } else if WIDTH_IN + PADDING_LEFT <= i {
                        layer.out[r][i][j] = Int256::ZERO;
                    } else if j < PADDING_TOP {
                        layer.out[r][i][j] = Int256::ZERO;
                    } else if HEIGHT_IN + PADDING_TOP <= j {
                        layer.out[r][i][j] = Int256::ZERO;
                    } else {
                        layer.out[r][i][j] = inp[r][i - PADDING_LEFT][j - PADDING_TOP];
                    }
                }
            }
        }

        layer.inp = inp.into();
    }

    pub fn constraints() -> u64 {
        0
    }
}

#[cfg(feature = "prec_track")]
mod dense_prec_tracker {

    use super::AddPadding;
    use std::cmp::max;
    use traits::{prec_track::TrackerSpecializator, shaped_array::ShapedArray};

    impl<
        const WIDTH_IN: usize,
        const HEIGHT_IN: usize,
        const CHANNELS: usize,
        const PADDING_LEFT: usize,
        const PADDING_TOP: usize,
        const PADDING_RIGHT: usize,
        const PADDING_BOT: usize,
        const WIDTH_OUT: usize,
        const HEIGHT_OUT: usize,
    > TrackerSpecializator
        for AddPadding<
            WIDTH_IN,
            HEIGHT_IN,
            CHANNELS,
            PADDING_LEFT,
            PADDING_TOP,
            PADDING_RIGHT,
            PADDING_BOT,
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

    pub fn constraints() -> u64 {
        0
    }
}
