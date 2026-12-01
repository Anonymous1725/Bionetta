use macro_utils::CircuitIntrospect;
use traits::{domains::Int256, introspect::CircuitNode, shaped_array::Array3d};

#[derive(CircuitIntrospect)]
pub struct PrecisionIncr<const LENGTH: usize, const CHANNELS: usize, const PREC_INCR: u8> {
    pub inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,
    pub out: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,
}

impl<const LENGTH: usize, const CHANNELS: usize, const PREC_INCR: u8>
    PrecisionIncr<LENGTH, CHANNELS, PREC_INCR>
{
    pub fn process(inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>, layer: &mut Self) {
        for i in 0..CHANNELS {
            for j in 0..LENGTH {
                for k in 0..LENGTH {
                    layer.out[i][j][k] = inp[i][j][k] << PREC_INCR;
                }
            }
        }
        layer.inp = inp;
    }
}
