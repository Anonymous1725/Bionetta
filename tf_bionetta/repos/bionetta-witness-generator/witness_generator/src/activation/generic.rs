use macro_utils::CircuitIntrospect;
use traits::introspect::CircuitIntrospect;
use traits::processing::Lookupable;
use traits::{
    domains::Int256,
    introspect::CircuitNode,
    numeric::RELU_VALUE,
    shaped_array::{Array, Array2d, Array3d, ShapedArray},
};


pub trait ApplyOverShape {
    type Input;

    fn process(inp: Self::Input, buffer: &mut Self);

    fn constraints() -> u64;
}

pub trait NewActivation {
    const ABSOLUTE_PRECISION: usize;

    fn new(input: Int256) -> Self;

    fn out(&self) -> &Int256;
}

#[macro_export]
/// Takes first token from sequence
macro_rules! take_first {
    ($FIRST: expr, $($REST:tt),*) => {
        $FIRST
    };
}

#[macro_export]
/// Macro to initialize type for applying given activation over specified shape
/// ## Arguments
/// - `activation: str` - activation identifier (i.e. "ReLU", "HardSwish" etc.)
/// - `[*dimensions_size: usize]` - values of desired dimension (i.e `[20, 20]` if you want to apply over square with side of 20)
/// ### Activation parameters block
/// - `prec_new: usize` - precision after cut
/// - `prec_new: usize` - precision before cut
/// - `*rest: usize` - activation-dependent parameters (such as chunk_size)
/// ---
/// ## Usage example
/// ```rust
/// type MatrixLeakyReLU = ActivationBlock!("LeakyReLU", [20, 20], 20, 40, 5);
/// ```
macro_rules! ActivationBlock {

    ($ACTIVATION_TYPE: tt, [$WIDTH: expr], $($PARAMS: expr), *) => {
        $crate::activation::generic::VectorActivation::<$WIDTH, $crate::match_activation_type!($ACTIVATION_TYPE, [$($PARAMS), *])>
    };

    ($ACTIVATION_TYPE: tt, [$WIDTH: expr, $HEIGHT: expr], $($PARAMS: expr), *) => {
        $crate::activation::generic::MatrixActivation::<$WIDTH, $HEIGHT, $crate::match_activation_type!($ACTIVATION_TYPE, [$($PARAMS), *])>
    };

    ($ACTIVATION_TYPE: tt, [$WIDTH: expr, $HEIGHT: expr, $CHANNELS: expr], $($PARAMS: expr), *) => {
        $crate::activation::generic::TensorActivation::<$WIDTH, $HEIGHT, $CHANNELS, $crate::match_activation_type!($ACTIVATION_TYPE, [$($PARAMS), *])>
    };
}

#[macro_export]
/// Macro to initialize activation type by given specs
/// ## Arguments
/// - `activation_type: &str` - activation identifier (i.e. "ReLU", "HardSwish" etc.)
/// - `prec_new: usize` - precision to which value will be cutted
/// - `prec_old: usize` - current precision of value
/// - `*rest: usize` - activation-dependent parameters (such as chunk_size)
/// ## Usage example
/// ```rust
/// type MyLeakyReLU = match_activation_type!("LeakyReLU", 15, 30, 5);
/// ```
macro_rules! match_activation_type {
    ("ReLU", [$PREC_NEW: expr, $PREC_OLD: expr]) => {
        $crate::activation::relu::ReLUwithCutPrecision::<$PREC_NEW, $PREC_OLD>
    };
    ("HardSigmoid", [$PREC_NEW: expr, $PREC_OLD: expr]) => {
        $crate::activation::hard_sigmoid::HardSigmoidwithCutPrecision::<$PREC_NEW, $PREC_OLD>
    };
    ("HardSwish", [$PREC_NEW: expr, $PREC_OLD: expr]) => {
        $crate::activation::hard_swish::HardSwishwithCutPrecision::<
            $PREC_NEW,
            $PREC_OLD,
            { ($PREC_OLD + ($PREC_NEW << 1)) }, // Must be two type of brackets :D
        >
    };
    ("LeakyReLU", [$PREC_NEW: expr, $PREC_OLD: expr, $ALPHA: expr]) => {
        $crate::activation::leaky_relu::LeakyReLUwithCutPrecision::<$PREC_NEW, $PREC_OLD, $ALPHA>
    };
    ("ReLU6", [$PREC_NEW: expr, $PREC_OLD: expr]) => {
        $crate::activation::relu6::ReLU6withCutPrecision::<$PREC_NEW, $PREC_OLD>
    };
    ("LookupReLU", [$PREC_NEW: expr, $PREC_OLD: expr, $CHUNK_SIZE: expr]) => {
        $crate::activation::lookup_relu::LookupReLU::<
            $PREC_NEW,
            $PREC_OLD,
            $CHUNK_SIZE,
            { traits::numeric::chunk_num($CHUNK_SIZE) },
        >
    };
}

#[derive(CircuitIntrospect)]
pub struct VectorActivation<const LENGTH: usize, Activation>
where
    Activation: CircuitIntrospect + NewActivation,
{
    pub inp: Array<LENGTH, Int256>,
    pub out: Array<LENGTH, Int256>,
    pub activation: Array<LENGTH, Activation>,
}

impl<const LENGTH: usize, Activation> ApplyOverShape for VectorActivation<LENGTH, Activation>
where
    Activation: CircuitIntrospect + NewActivation,
{
    type Input = Array<LENGTH, Int256>;

    fn process(inp: Array<LENGTH, Int256>, buffer: &mut Self) {
        (0..LENGTH).for_each(|i| {
            buffer.activation[i] = Activation::new(inp[i]);
            buffer.out[i] = *buffer.activation[i].out();
        });

        buffer.inp = inp;
    }

    fn constraints() -> u64 {
        LENGTH as u64 * RELU_VALUE
    }
}

#[derive(CircuitIntrospect)]
pub struct MatrixActivation<const WIDTH: usize, const HEIGHT: usize, Activation>
where
    Activation: CircuitIntrospect + NewActivation,
{
    pub inp: Array2d<WIDTH, HEIGHT, Int256>,
    pub out: Array2d<WIDTH, HEIGHT, Int256>,
    pub activation: Array2d<WIDTH, HEIGHT, Activation>,
}

impl<const WIDTH: usize, const HEIGHT: usize, Activation> ApplyOverShape
    for MatrixActivation<WIDTH, HEIGHT, Activation>
where
    Activation: CircuitIntrospect + NewActivation,
{
    type Input = Array2d<WIDTH, HEIGHT, Int256>;

    fn process(inp: Array2d<WIDTH, HEIGHT, Int256>, buffer: &mut Self) {
        (0..HEIGHT).for_each(|i| {
            (0..WIDTH).for_each(|j| {
                buffer.activation[i][j] = Activation::new(inp[i][j]);
                buffer.out[i][j] = *buffer.activation[i][j].out();
            });
        });

        buffer.inp = inp;
    }

    fn constraints() -> u64 {
        (WIDTH * HEIGHT) as u64 * RELU_VALUE
    }
}

#[derive(CircuitIntrospect)]
pub struct TensorActivation<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    Activation,
> where
    Activation: CircuitIntrospect + NewActivation,
{
    pub out: Array3d<WIDTH, HEIGHT, CHANNELS, Int256>,
    pub inp: Array3d<WIDTH, HEIGHT, CHANNELS, Int256>,
    pub activation: Array3d<WIDTH, HEIGHT, CHANNELS, Activation>,
}

impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, Activation> ApplyOverShape
    for TensorActivation<WIDTH, HEIGHT, CHANNELS, Activation>
where
    Activation: CircuitIntrospect + NewActivation,
{
    type Input = Array3d<WIDTH, HEIGHT, CHANNELS, Int256>;

    fn process(inp: Array3d<WIDTH, HEIGHT, CHANNELS, Int256>, buffer: &mut Self) {
        (0..CHANNELS).for_each(|i| {
            (0..HEIGHT).for_each(|j| {
                (0..WIDTH).for_each(|k| {
                    buffer.activation[i][j][k] = Activation::new(inp[i][j][k]);
                    buffer.out[i][j][k] = *buffer.activation[i][j][k].out();
                });
            });
        });

        buffer.inp = inp;
    }

    fn constraints() -> u64 {
        (WIDTH * HEIGHT * CHANNELS) as u64 * RELU_VALUE
    }
}

impl<const WIDTH: usize, Activation> Lookupable for VectorActivation<WIDTH, Activation>
where
    Activation: CircuitIntrospect + NewActivation + Lookupable,
{
    const CHUNKS_NUM: usize = WIDTH * Activation::CHUNKS_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        let mut res = Vec::new();
        self.activation
            .iter()
            .for_each(|activation| res.extend(activation.chunks()));
        res
    }

    fn gather_chunks(&self) -> Vec<u32> {
        let mut res: Vec<u32> = Vec::with_capacity(Self::CHUNKS_NUM);
        self.activation.iter().for_each(|activation| {
            activation.chunks().iter().for_each(|chunks| {
                res.extend(*chunks);
            });
        });
        res
    }

    fn update_frequencies(&self, frequencies: &mut [u32]) {
        self.activation.iter().for_each(|activation| {
            activation.chunks().iter().for_each(|chunks| {
                chunks.iter().for_each(|chunk| {
                    frequencies[*chunk as usize] += 1;
                });
            });
        });
    }
}

impl<const WIDTH: usize, const HEIGHT: usize, Activation> Lookupable
    for MatrixActivation<WIDTH, HEIGHT, Activation>
where
    Activation: CircuitIntrospect + NewActivation + Lookupable,
{
    const CHUNKS_NUM: usize = WIDTH * HEIGHT * Activation::CHUNKS_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        let mut res = Vec::new();
        self.activation
            .data
            .as_flattened()
            .iter()
            .for_each(|activation| res.extend(activation.chunks()));
        res
    }

    fn gather_chunks(&self) -> Vec<u32> {
        let mut res: Vec<u32> = Vec::with_capacity(Self::CHUNKS_NUM);
        self.activation
            .data
            .as_flattened()
            .iter()
            .for_each(|activation| {
                activation.chunks().iter().for_each(|chunks| {
                    res.extend(*chunks);
                });
            });
        res
    }

    fn update_frequencies(&self, frequencies: &mut [u32]) {
        self.activation
            .data
            .as_flattened()
            .iter()
            .for_each(|activation| {
                activation.chunks().iter().for_each(|chunks| {
                    chunks.iter().for_each(|chunk| {
                        frequencies[*chunk as usize] += 1;
                    });
                });
            });
    }
}

impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, Activation> Lookupable
    for TensorActivation<WIDTH, HEIGHT, CHANNELS, Activation>
where
    Activation: CircuitIntrospect + NewActivation + Lookupable,
{
    const CHUNKS_NUM: usize = WIDTH * HEIGHT * CHANNELS * Activation::CHUNKS_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        let mut res = Vec::new();
        self.activation
            .data
            .as_flattened()
            .as_flattened()
            .iter()
            .for_each(|activation| res.extend(activation.chunks()));
        res
    }

    fn gather_chunks(&self) -> Vec<u32> {
        let mut res: Vec<u32> = Vec::with_capacity(Self::CHUNKS_NUM);
        self.activation
            .data
            .as_flattened()
            .as_flattened()
            .iter()
            .for_each(|activation| {
                activation.chunks().iter().for_each(|chunks| {
                    res.extend(*chunks);
                });
            });
        res
    }

    fn update_frequencies(&self, frequencies: &mut [u32]) {
        self.activation
            .data
            .as_flattened()
            .as_flattened()
            .iter()
            .for_each(|activation| {
                activation.update_frequencies(frequencies);
            });
    }
}

#[cfg(feature = "prec_track")]
mod activation_prec_tracker {

    use super::*;
    use std::cmp::max;
    use traits::prec_track::TrackerSpecializator;

    impl<const LENGTH: usize, Activation> TrackerSpecializator for VectorActivation<LENGTH, Activation>
    where
        Activation: CircuitIntrospect + NewActivation,
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| res = max(res, x.abs().bits()));
            res
        }
    }

    impl<const WIDTH: usize, const HEIGHT: usize, Activation> TrackerSpecializator
        for MatrixActivation<WIDTH, HEIGHT, Activation>
    where
        Activation: CircuitIntrospect + NewActivation,
    {
        fn out(&self) -> u32 {
            let mut res = 0;
            self.out.iter().for_each(|x| {
                res = max(res, x.abs().bits());
            });
            res
        }
    }

    impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, Activation>
        TrackerSpecializator for TensorActivation<WIDTH, HEIGHT, CHANNELS, Activation>
    where
        Activation: CircuitIntrospect + NewActivation,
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
