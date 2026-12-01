use crate::{
    activation::generic::{ApplyOverShape, NewActivation, VectorActivation},
    float::float_func::inverse,
    layers::dense::{Dense, DenseWithBN},
};
use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256,
    introspect::{CircuitIntrospect, CircuitNode},
    processing::Lookupable,
    shaped_array::Array3d,
};

pub const fn wh(width: usize, height: usize) -> usize {
    width * height
}

pub const fn prec_cut(prec_in: usize, lowest_prec: usize) -> usize {
    prec_in + 3 * lowest_prec
}

#[macro_export]
/// Auxiliar matcher for main SELight macro
macro_rules! match_actv_type_se_light {

    ($ACTIVATION_TYPE: tt, $LOWEST_PREC: expr, $PREC_IN: expr) => {
        $crate::match_activation_type!($ACTIVATION_TYPE, [$LOWEST_PREC, {$PREC_IN + 3 * $LOWEST_PREC}])
    };

    ($ACTIVATION_TYPE: tt, $LOWEST_PREC: expr, $PREC_IN: expr, $($ARG: tt), * /*activation specific parameter (chunk size for instance)*/) => {
        $crate::match_activation_type!($ACTIVATION_TYPE, [$LOWEST_PREC, {$PREC_IN + 3 * $LOWEST_PREC}, $($ARG), *])
    };
}

#[macro_export]
/// Macro to initialize type of SELight block.
/// ## Arguments
/// - `activation: str` - activation identifier (i.e. "ReLU", "HardSwish" etc.)
/// - `use_batch: str` - flag to use batch norm (choose "batch" or "no-batch")
/// - `width: usize` - 1-st dimension
/// - `height: usize` - 2-nd dimension
/// - `channels: usize` - 3-rd dimension
/// - `hidden_size: usize` - number of activations inside layer
/// ### Activation parameters block
/// - `prec_new: usize` - precision after cut
/// - `prec_new: usize` - precision before cut
/// - `*rest: usize` - activation-dependent parameters (such as chunk_size)
/// ---
/// ## Usage example
/// ```rust
/// type SELight = MacroSqueezeAndExcitation!("LeakyReLU", "no-batch", 30, 30, 1, 15, 20, 40, 5);
/// ```
macro_rules! MacroSqueezeAndExcitation{

    ($ACTIVATION_TYPE: tt, "batch", $WIDTH: expr, $HEIGHT: expr, $CHANNELS: expr, $HIDDEN_SIZE: expr, $($PARAMS:tt),*) => {
        $crate::layers::squeeze::SqueezeAndExcitation<
        $WIDTH,
        $HEIGHT,
        $CHANNELS,
        {$WIDTH * $HEIGHT}, // WH
        $HIDDEN_SIZE,
        {$crate::take_first!($($PARAMS),*)},
        $crate::match_actv_type_se_light!($ACTIVATION_TYPE, $($PARAMS),*)
        >
    };

    ($ACTIVATION_TYPE: tt, "no-batch", $WIDTH: expr, $HEIGHT: expr, $CHANNELS: expr, $HIDDEN_SIZE: expr, $($PARAMS:tt),*) => {
        $crate::layers::squeeze::SqueezeAndExcitationWOBatchNorm<
        $WIDTH,
        $HEIGHT,
        $CHANNELS,
        {$WIDTH * $HEIGHT}, // WH
        $HIDDEN_SIZE,
        {$crate::take_first!($($PARAMS),*)},
        $crate::match_actv_type_se_light!($ACTIVATION_TYPE, $($PARAMS),*)
        >
    };
}

#[derive(CircuitIntrospect)]
pub struct SqueezeAndExcitationWOBatchNorm<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const WH: usize,
    const HIDDEN_SIZE: usize,
    const LOWEST_PREC: usize,
    Activation: NewActivation + CircuitIntrospect,
> {
    pub inp: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
    pub out: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,

    pub mlp1: Dense<CHANNELS, HIDDEN_SIZE>,
    pub mlp2: Dense<HIDDEN_SIZE, CHANNELS>,
    pub activation: VectorActivation<HIDDEN_SIZE, Activation>,
}

impl<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const WH: usize,
    const HIDDEN_SIZE: usize,
    const LOWEST_PREC: usize,
    Activation: NewActivation + CircuitIntrospect,
>
    SqueezeAndExcitationWOBatchNorm<
        WIDTH,
        HEIGHT,
        CHANNELS,
        WH,
        HIDDEN_SIZE,
        LOWEST_PREC,
        Activation,
    >
{
    pub fn process(
        inp: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
        w1: &[[[u64; 4]; CHANNELS]; HIDDEN_SIZE],
        w2: &[[[u64; 4]; HIDDEN_SIZE]; CHANNELS],
        b1: &[[u64; 4]; HIDDEN_SIZE],
        b2: &[[u64; 4]; CHANNELS],

        layer: &mut Self,
    ) {
        let invWH: Int256 = inverse(
            Int256::from((WH << (Activation::ABSOLUTE_PRECISION as u8)) as u64),
            Activation::ABSOLUTE_PRECISION as u8,
        );

        let z: [Int256; CHANNELS] = core::array::from_fn(|r| {
            let mut sum = Int256::ZERO;

            for i in 0..WIDTH {
                for j in 0..HEIGHT {
                    sum += invWH * inp[r][i][j];
                }
            }
            sum
        });

        Dense::<CHANNELS, HIDDEN_SIZE>::process(z.into(), w1, b1, &mut layer.mlp1);
        VectorActivation::<HIDDEN_SIZE, Activation>::process(layer.mlp1.out, &mut layer.activation);
        Dense::<HIDDEN_SIZE, CHANNELS>::process(layer.activation.out, w2, b2, &mut layer.mlp2);

        (0..CHANNELS).for_each(|r| {
            (0..WIDTH).for_each(|i| {
                (0..HEIGHT).for_each(|j| {
                    layer.out[r][i][j] = inp[r][i][j] * layer.mlp2.out[r];
                });
            });
        });

        layer.inp = inp;
    }
}

#[derive(CircuitIntrospect)]
pub struct SqueezeAndExcitation<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const WH: usize,
    const HIDDEN_SIZE: usize,
    const LOWEST_PREC: usize,
    Activation: NewActivation + CircuitIntrospect,
> {
    pub inp: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
    pub invWH: Int256,
    pub out: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
    pub mlp1: DenseWithBN<CHANNELS, HIDDEN_SIZE>,
    pub mlp2: DenseWithBN<HIDDEN_SIZE, CHANNELS>,
    pub activation: VectorActivation<HIDDEN_SIZE, Activation>,
}

impl<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const WH: usize,
    const HIDDEN_SIZE: usize,
    const LOWEST_PREC: usize,
    Activation: NewActivation + CircuitIntrospect,
> SqueezeAndExcitation<WIDTH, HEIGHT, CHANNELS, WH, HIDDEN_SIZE, LOWEST_PREC, Activation>
{
    pub fn process(
        inp: Array3d<HEIGHT, WIDTH, CHANNELS, Int256>,
        w1: &[[[u64; 4]; CHANNELS]; HIDDEN_SIZE],
        w2: &[[[u64; 4]; HIDDEN_SIZE]; CHANNELS],
        b1: &[[u64; 4]; HIDDEN_SIZE],
        b2: &[[u64; 4]; CHANNELS],

        multiplier1: &[[u64; 4]; HIDDEN_SIZE],
        multiplier2: &[[u64; 4]; CHANNELS],
        adder1: &[[u64; 4]; HIDDEN_SIZE],
        adder2: &[[u64; 4]; CHANNELS],

        layer: &mut Self,
    ) {
        let invWH: Int256 = inverse(
            Int256::from((WH << (Activation::ABSOLUTE_PRECISION as u8)) as u64),
            Activation::ABSOLUTE_PRECISION as u8,
        );

        let z: [Int256; CHANNELS] = core::array::from_fn(|r| {
            let mut sum = Int256::ZERO;

            for i in 0..WIDTH {
                for j in 0..HEIGHT {
                    sum += invWH * inp[r][i][j];
                }
            }
            sum
        });

        DenseWithBN::<CHANNELS, HIDDEN_SIZE>::process(
            z.into(),
            w1,
            b1,
            multiplier1,
            adder1,
            &mut layer.mlp1,
        );
        VectorActivation::<HIDDEN_SIZE, Activation>::process(layer.mlp1.out, &mut layer.activation);
        DenseWithBN::<HIDDEN_SIZE, CHANNELS>::process(
            layer.activation.out,
            w2,
            b2,
            multiplier2,
            adder2,
            &mut layer.mlp2,
        );

        (0..CHANNELS).for_each(|r| {
            (0..WIDTH).for_each(|i| {
                (0..HEIGHT).for_each(|j| {
                    layer.out[r][i][j] = inp[r][i][j] * layer.mlp2.out[r];
                });
            });
        });

        layer.inp = inp;
    }
}

impl<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const WH: usize,
    const HIDDEN_SIZE: usize,
    const LOWEST_PREC: usize,
    Activation: NewActivation + CircuitIntrospect + Lookupable,
> Lookupable
    for SqueezeAndExcitation<WIDTH, HEIGHT, CHANNELS, WH, HIDDEN_SIZE, LOWEST_PREC, Activation>
{
    const CHUNKS_NUM: usize = HIDDEN_SIZE * Activation::CHUNKS_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        self.activation.chunks()
    }

    fn gather_chunks(&self) -> Vec<u32> {
        self.activation.gather_chunks()
    }

    fn update_frequencies(&self, frequencies: &mut [u32]) {
        self.activation.update_frequencies(frequencies);
    }
}

impl<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const WH: usize,
    const HIDDEN_SIZE: usize,
    const LOWEST_PREC: usize,
    Activation: NewActivation + CircuitIntrospect + Lookupable,
> Lookupable
    for SqueezeAndExcitationWOBatchNorm<
        WIDTH,
        HEIGHT,
        CHANNELS,
        WH,
        HIDDEN_SIZE,
        LOWEST_PREC,
        Activation,
    >
{
    const CHUNKS_NUM: usize = HIDDEN_SIZE * Activation::CHUNKS_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        self.activation.chunks()
    }

    fn gather_chunks(&self) -> Vec<u32> {
        self.activation.gather_chunks()
    }

    fn update_frequencies(&self, frequencies: &mut [u32]) {
        self.activation.update_frequencies(frequencies);
    }
}
