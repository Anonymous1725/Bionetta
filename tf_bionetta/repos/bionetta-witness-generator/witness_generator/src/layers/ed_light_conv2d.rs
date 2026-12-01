use crate::{
    activation::generic::{ApplyOverShape, NewActivation, VectorActivation},
    layers::dense::{Dense, DenseWithBN},
};
use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256,
    introspect::CircuitNode,
    processing::Lookupable,
    shaped_array::{Array2d, Array3d},
};
use traits::{introspect::CircuitIntrospect, numeric::chunk_num};

pub const fn filter_num(length_in: usize, filter_in: usize) -> usize {
    length_in / filter_in
}

pub const fn length_out(length_in: usize, filter_in: usize, filter_out: usize) -> usize {
    filter_out * filter_num(length_in, filter_in)
}

pub const fn ffc_in(filter_in: usize, channels_in: usize) -> usize {
    filter_in * filter_in * channels_in
}

pub const fn ffc_out(filter_out: usize, channels_out: usize) -> usize {
    filter_out * filter_out * channels_out
}

pub const fn chunk_cut(lowest_chunk: usize, chunk_in: usize) -> usize {
    (lowest_chunk << 1) + chunk_in
}

pub const fn chunks_total(filter_num: usize, hidden_size: usize, chunk_size: usize) -> usize {
    filter_num * filter_num * hidden_size * chunk_num(chunk_size)
}

pub const fn chunks_total_local(hidden_size: usize, chunk_size: usize) -> usize {
    hidden_size * chunk_num(chunk_size)
}

#[macro_export]
/// Auxiliar matcher for main EDLight macro
macro_rules! match_actv_type_ed_light {

    ($ACTIVATION_TYPE: tt, $LOWEST_PREC: expr, $PREC_IN: expr) => {
        $crate::match_activation_type!($ACTIVATION_TYPE, [$LOWEST_PREC, {$PREC_IN + 2 * $LOWEST_PREC}])
    };

    ($ACTIVATION_TYPE: tt, $LOWEST_PREC: expr, $PREC_IN: expr, $($ARG: tt), * /*activation specific parameter (chunk size for instance)*/) => {
        $crate::match_activation_type!($ACTIVATION_TYPE, [$LOWEST_PREC, {$PREC_IN + 2 * $LOWEST_PREC}, $($ARG), *])
    };
}

#[macro_export]
// Macro to initialize type of EDLightConv block.
/// ## Arguments
/// - `activation: str` - activation identifier (i.e. "ReLU", "HardSwish" etc.)
/// - `use_batch: str` - flag to use batch norm (choose "batch" or "no-batch")
/// - `length: usize` - 1-st and 2-nd dimensions
/// - `channels: usize` - 3-rd dimension
/// - `filter_in: usize`
/// - `filter_out: usize`
/// - `hidden_size: usize` - number of nonlinearities in activation block
/// - `channels_out: usize`
/// ### Activation parameters block
/// - `prec_new: usize` - precision after cut
/// - `prec_new: usize` - precision before cut
/// - `*rest: usize` - activation-dependent parameters (such as chunk_size)
/// ---
/// ## Usage example
/// ```rust
/// type EDConv = MacroSqueezeAndExcitation!("LeakyReLU", "batch", 28, 28, 3, 10, 15, 30, 5);;
/// ```
macro_rules! MacroEDLightConv2D{

    ($ACTIVATION_TYPE: tt, "batch", $LENGTH_IN:expr, $CHANNELS_IN:expr, $FILTER_IN:expr, $FILTER_OUT:expr, $HIDDEN_SIZE:expr, $CHANNELS_OUT:expr, $($PARAMS:tt),*) => {
        $crate::layers::ed_light_conv2d::EDLightConv2D<
            $LENGTH_IN,
            $CHANNELS_IN,
            $FILTER_IN,
            $FILTER_OUT,
            $HIDDEN_SIZE,
            $CHANNELS_OUT,
            { $crate::layers::ed_light_conv2d::ffc_in($FILTER_IN, $CHANNELS_IN) }, // FFC_IN
            { $crate::layers::ed_light_conv2d::filter_num($LENGTH_IN, $FILTER_IN) }, // FILTER_NUM
            { $crate::layers::ed_light_conv2d::ffc_out($FILTER_OUT, $CHANNELS_OUT) }, // FFC_OUT
            { $crate::layers::ed_light_conv2d::length_out($LENGTH_IN, $FILTER_IN, $FILTER_OUT) }, // LENGTH_OUT
            $crate::match_actv_type_ed_light!($ACTIVATION_TYPE, $($PARAMS),*)
        >
    };

    ($ACTIVATION_TYPE: tt, "no-batch", $LENGTH_IN:expr, $CHANNELS_IN:expr, $FILTER_IN:expr, $FILTER_OUT:expr, $HIDDEN_SIZE:expr, $CHANNELS_OUT:expr, $($PARAMS:tt),*) => {
        $crate::layers::ed_light_conv2d::EDLightConv2DWOBatchNorm<
            $LENGTH_IN,
            $CHANNELS_IN,
            $FILTER_IN,
            $FILTER_OUT,
            $HIDDEN_SIZE,
            $CHANNELS_OUT,
            { $crate::layers::ed_light_conv2d::ffc_in($FILTER_IN, $CHANNELS_IN) }, // FFC_IN
            { $crate::layers::ed_light_conv2d::filter_num($LENGTH_IN, $FILTER_IN) }, // FILTER_NUM
            { $crate::layers::ed_light_conv2d::ffc_out($FILTER_OUT, $CHANNELS_OUT) }, // FFC_OUT
            { $crate::layers::ed_light_conv2d::length_out($LENGTH_IN, $FILTER_IN, $FILTER_OUT) }, // LENGTH_OUT
            $crate::match_actv_type_ed_light!($ACTIVATION_TYPE, $($PARAMS),*)
        >
    };
}

#[derive(CircuitIntrospect)]
pub struct EDLightConv2D<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const FILTER_IN: usize,
    const FILTER_OUT: usize,
    const HIDDEN_SIZE: usize,
    const CHANNELS_OUT: usize,
    const FFC_IN: usize,
    const FILTER_NUM: usize,
    const FFC_OUT: usize,
    const LENGTH_OUT: usize,
    Activation,
> where
    Activation: CircuitIntrospect + NewActivation,
{
    pub inp: Array3d<LENGTH_IN, LENGTH_IN, CHANNELS_IN, Int256>,

    pub out: Array3d<LENGTH_OUT, LENGTH_OUT, CHANNELS_OUT, Int256>,
    pub mlp1: Array2d<FILTER_NUM, FILTER_NUM, DenseWithBN<FFC_IN, HIDDEN_SIZE>>,
    pub mlp2: Array2d<FILTER_NUM, FILTER_NUM, DenseWithBN<HIDDEN_SIZE, FFC_OUT>>,
    pub activation: Array2d<FILTER_NUM, FILTER_NUM, VectorActivation<HIDDEN_SIZE, Activation>>,
}

impl<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const FILTER_IN: usize,
    const FILTER_OUT: usize,
    const HIDDEN_SIZE: usize,
    const CHANNELS_OUT: usize,
    const FFC_IN: usize,
    const FILTER_NUM: usize,
    const FFC_OUT: usize,
    const LENGTH_OUT: usize,
    Activation,
>
    EDLightConv2D<
        LENGTH_IN,
        CHANNELS_IN,
        FILTER_IN,
        FILTER_OUT,
        HIDDEN_SIZE,
        CHANNELS_OUT,
        FFC_IN,
        FILTER_NUM,
        FFC_OUT,
        LENGTH_OUT,
        Activation,
    >
where
    Activation: CircuitIntrospect + NewActivation,
{
    pub fn process(
        inp: Array3d<LENGTH_IN, LENGTH_IN, CHANNELS_IN, Int256>,
        w1: &[[[[[u64; 4]; FFC_IN]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        w2: &[[[[[u64; 4]; HIDDEN_SIZE]; FFC_OUT]; FILTER_NUM]; FILTER_NUM],
        b1: &[[[[u64; 4]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        b2: &[[[[u64; 4]; FFC_OUT]; FILTER_NUM]; FILTER_NUM],
        multiplier1: &[[[[u64; 4]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        multiplier2: &[[[[u64; 4]; FFC_OUT]; FILTER_NUM]; FILTER_NUM],
        adder1: &[[[[u64; 4]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        adder2: &[[[[u64; 4]; FFC_OUT]; FILTER_NUM]; FILTER_NUM],
        layer: &mut Self,
    ) {
        (0..FILTER_NUM).for_each(|r1| {
            (0..FILTER_NUM).for_each(|r2| {
                let mut tmp_in: [Int256; FFC_IN] = [Int256::ZERO; FFC_IN];

                for i in 0..CHANNELS_IN {
                    for j in 0..FILTER_IN {
                        for k in 0..FILTER_IN {
                            tmp_in[k * CHANNELS_IN + j * FILTER_IN * CHANNELS_IN + i] =
                                inp[i][j + r1 * FILTER_IN][k + r2 * FILTER_IN];
                        }
                    }
                }

                DenseWithBN::<FFC_IN, HIDDEN_SIZE>::process(
                    tmp_in.into(),
                    &w1[r1][r2],
                    &b1[r1][r2],
                    &multiplier1[r1][r2],
                    &adder1[r1][r2],
                    &mut layer.mlp1[r1][r2],
                );

                VectorActivation::<HIDDEN_SIZE, Activation>::process(
                    layer.mlp1[r1][r2].out,
                    &mut layer.activation[r1][r2],
                );

                DenseWithBN::<HIDDEN_SIZE, FFC_OUT>::process(
                    layer.activation[r1][r2].out,
                    &w2[r1][r2],
                    &b2[r1][r2],
                    &multiplier2[r1][r2],
                    &adder2[r1][r2],
                    &mut layer.mlp2[r1][r2],
                );

                for i in 0..CHANNELS_OUT {
                    for j in 0..FILTER_OUT {
                        for k in 0..FILTER_OUT {
                            layer.out[i][r1 * FILTER_OUT + j][r2 * FILTER_OUT + k] = layer.mlp2[r1]
                                [r2]
                                .out[i + CHANNELS_OUT * j * FILTER_OUT + k * CHANNELS_OUT];
                        }
                    }
                }
            });
        });

        layer.inp = inp;
    }
}
#[derive(CircuitIntrospect)]
pub struct EDLightConv2DWOBatchNorm<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const FILTER_IN: usize,
    const FILTER_OUT: usize,
    const HIDDEN_SIZE: usize,
    const CHANNELS_OUT: usize,
    const FFC_IN: usize,
    const FILTER_NUM: usize,
    const FFC_OUT: usize,
    const LENGTH_OUT: usize,
    Activation,
> where
    Activation: CircuitIntrospect + NewActivation,
{
    pub inp: Array3d<LENGTH_IN, LENGTH_IN, CHANNELS_IN, Int256>,

    pub out: Array3d<LENGTH_OUT, LENGTH_OUT, CHANNELS_OUT, Int256>,
    pub mlp1: Array2d<FILTER_NUM, FILTER_NUM, Dense<FFC_IN, HIDDEN_SIZE>>,
    pub mlp2: Array2d<FILTER_NUM, FILTER_NUM, Dense<HIDDEN_SIZE, FFC_OUT>>,
    pub activation: Array2d<FILTER_NUM, FILTER_NUM, VectorActivation<HIDDEN_SIZE, Activation>>,
}

impl<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const FILTER_IN: usize,
    const FILTER_OUT: usize,
    const HIDDEN_SIZE: usize,
    const CHANNELS_OUT: usize,
    const FFC_IN: usize,
    const FILTER_NUM: usize,
    const FFC_OUT: usize,
    const LENGTH_OUT: usize,
    Activation,
>
    EDLightConv2DWOBatchNorm<
        LENGTH_IN,
        CHANNELS_IN,
        FILTER_IN,
        FILTER_OUT,
        HIDDEN_SIZE,
        CHANNELS_OUT,
        FFC_IN,
        FILTER_NUM,
        FFC_OUT,
        LENGTH_OUT,
        Activation,
    >
where
    Activation: CircuitIntrospect + NewActivation,
{
    pub fn process(
        inp: Array3d<LENGTH_IN, LENGTH_IN, CHANNELS_IN, Int256>,
        w1: &[[[[[u64; 4]; FFC_IN]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        w2: &[[[[[u64; 4]; HIDDEN_SIZE]; FFC_OUT]; FILTER_NUM]; FILTER_NUM],
        b1: &[[[[u64; 4]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        b2: &[[[[u64; 4]; FFC_OUT]; FILTER_NUM]; FILTER_NUM],

        layer: &mut Self,
    ) {
        (0..FILTER_NUM).for_each(|r1| {
            (0..FILTER_NUM).for_each(|r2| {
                let mut tmp_in: [Int256; FFC_IN] = [Int256::ZERO; FFC_IN];

                for i in 0..CHANNELS_IN {
                    for j in 0..FILTER_IN {
                        for k in 0..FILTER_IN {
                            tmp_in[k * CHANNELS_IN + j * FILTER_IN * CHANNELS_IN + i] =
                                inp[i][j + r1 * FILTER_IN][k + r2 * FILTER_IN];
                        }
                    }
                }

                Dense::<FFC_IN, HIDDEN_SIZE>::process(
                    tmp_in.into(),
                    &w1[r1][r2],
                    &b1[r1][r2],
                    &mut layer.mlp1[r1][r2],
                );

                VectorActivation::<HIDDEN_SIZE, Activation>::process(
                    layer.mlp1[r1][r2].out,
                    &mut layer.activation[r1][r2],
                );

                Dense::<HIDDEN_SIZE, FFC_OUT>::process(
                    layer.activation[r1][r2].out,
                    &w2[r1][r2],
                    &b2[r1][r2],
                    &mut layer.mlp2[r1][r2],
                );

                for i in 0..CHANNELS_OUT {
                    for j in 0..FILTER_OUT {
                        for k in 0..FILTER_OUT {
                            layer.out[i][r1 * FILTER_OUT + j][r2 * FILTER_OUT + k] = layer.mlp2[r1]
                                [r2]
                                .out[i + CHANNELS_OUT * j * FILTER_OUT + k * CHANNELS_OUT];
                        }
                    }
                }
            });
        });

        layer.inp = inp;
    }
}

impl<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const FILTER_IN: usize,
    const FILTER_OUT: usize,
    const HIDDEN_SIZE: usize,
    const CHANNELS_OUT: usize,
    const FFC_IN: usize,
    const FILTER_NUM: usize,
    const FFC_OUT: usize,
    const LENGTH_OUT: usize,
    Activation,
> Lookupable
    for EDLightConv2D<
        LENGTH_IN,
        CHANNELS_IN,
        FILTER_IN,
        FILTER_OUT,
        HIDDEN_SIZE,
        CHANNELS_OUT,
        FFC_IN,
        FILTER_NUM,
        FFC_OUT,
        LENGTH_OUT,
        Activation,
    >
where
    Activation: CircuitIntrospect + NewActivation + Lookupable,
{
    const CHUNKS_NUM: usize = FILTER_NUM * FILTER_NUM * HIDDEN_SIZE * Activation::CHUNKS_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        let mut res = Vec::new();
        self.activation
            .data
            .as_flattened()
            .iter()
            .for_each(|activation| {
                res.extend(activation.chunks());
            });
        res
    }

    fn gather_chunks(&self) -> Vec<u32> {
        let mut res = Vec::with_capacity(Self::CHUNKS_NUM);
        self.activation
            .data
            .as_flattened()
            .iter()
            .for_each(|activation| {
                activation.chunks().iter().for_each(|chunk| {
                    res.extend(*chunk);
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
                activation.update_frequencies(frequencies);
            });
    }
}

impl<
    const LENGTH_IN: usize,
    const CHANNELS_IN: usize,
    const FILTER_IN: usize,
    const FILTER_OUT: usize,
    const HIDDEN_SIZE: usize,
    const CHANNELS_OUT: usize,
    const FFC_IN: usize,
    const FILTER_NUM: usize,
    const FFC_OUT: usize,
    const LENGTH_OUT: usize,
    Activation,
> Lookupable
    for EDLightConv2DWOBatchNorm<
        LENGTH_IN,
        CHANNELS_IN,
        FILTER_IN,
        FILTER_OUT,
        HIDDEN_SIZE,
        CHANNELS_OUT,
        FFC_IN,
        FILTER_NUM,
        FFC_OUT,
        LENGTH_OUT,
        Activation,
    >
where
    Activation: CircuitIntrospect + NewActivation + Lookupable,
{
    const CHUNKS_NUM: usize = FILTER_NUM * FILTER_NUM * HIDDEN_SIZE * Activation::CHUNKS_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        let mut res = Vec::new();
        self.activation
            .data
            .as_flattened()
            .iter()
            .for_each(|activation| {
                res.extend(activation.chunks());
            });
        res
    }

    fn gather_chunks(&self) -> Vec<u32> {
        let mut res = Vec::with_capacity(Self::CHUNKS_NUM);
        self.activation
            .data
            .as_flattened()
            .iter()
            .for_each(|activation| {
                activation.chunks().iter().for_each(|chunk| {
                    res.extend(*chunk);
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
                activation.update_frequencies(frequencies);
            });
    }
}
