use crate::domains::Int256;
use bnum::errors::ParseIntError;
use core::fmt;
use serde::Deserialize;
use std::{fs::File, io::BufReader};

pub trait ModelInput {
    type Unparsed;

    fn from_json_bytes(bytes: &[u8]) -> Result<Self, InputError>
    where
        Self: Sized;

    fn from_json(path: &str) -> Result<Self, InputError>
    where
        Self: Sized;

    fn from_unparsed(data: Self::Unparsed) -> Result<Self, InputError>
    where
        Self: Sized;
}

#[derive(Debug)]
pub enum InputError {
    ParseIntError,
    DimesionMismatch,
    JsonParseError,
    FileReadError,
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InputError::ParseIntError => write!(f, "parsing to Int256 failed"),
            InputError::DimesionMismatch => write!(f, "improper dimensions in input"),
            InputError::JsonParseError => write!(f, "JSON deserializing failed"),
            InputError::FileReadError => write!(f, "failed to read file"),
        }
    }
}

impl From<ParseIntError> for InputError {
    fn from(_: ParseIntError) -> InputError {
        InputError::ParseIntError
    }
}
impl From<serde_json::Error> for InputError {
    fn from(_: serde_json::Error) -> InputError {
        InputError::JsonParseError
    }
}
impl From<std::io::Error> for InputError {
    fn from(_value: std::io::Error) -> InputError {
        InputError::FileReadError
    }
}

fn from_str(inp: &str) -> Result<Int256, ParseIntError> {
    if &inp[0..1] == "0x" {
        Int256::from_str_radix(inp, 16)
    } else {
        Int256::from_str_radix(inp, 10)
    }
}
/// Input for models which extract some features
pub struct InputWthFeatures<
    const WIDTH: usize,
    const HEIGHT: usize,
    const CHANNELS: usize,
    const FEAT_LEN: usize,
> {
    pub image: [[[Int256; WIDTH]; HEIGHT]; CHANNELS],
    pub features: [Int256; FEAT_LEN],
    pub threshold: Int256,
    pub nonce: Int256,
    pub address: Int256,
}

impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, const FEAT_LEN: usize>
    ModelInput for InputWthFeatures<WIDTH, HEIGHT, CHANNELS, FEAT_LEN>
{
    type Unparsed = InputWthFeaturesUnparsed;

    fn from_json_bytes(bytes: &[u8]) -> Result<Self, InputError> {
        let data: InputWthFeaturesUnparsed = serde_json::from_slice(bytes)?;

        InputWthFeatures::from_unparsed(data)
    }

    fn from_json(path: &str) -> Result<Self, InputError> {
        let file: File = File::open(path)?;
        let reader: BufReader<File> = BufReader::new(file);

        let data: InputWthFeaturesUnparsed = serde_json::from_reader(reader)?;

        InputWthFeatures::from_unparsed(data)
    }

    fn from_unparsed(data: InputWthFeaturesUnparsed) -> Result<Self, InputError> {
        let inp_channels: usize = data.image.len();
        let inp_height: usize = data.image[0].len();
        let inp_width: usize = data.image[0][0].len();
        let feat_len: usize = data.features.len();

        if inp_channels != CHANNELS
            || inp_height != HEIGHT
            || inp_width != WIDTH
            || feat_len != FEAT_LEN
        {
            return Err(InputError::DimesionMismatch);
        }

        let mut image: [[[Int256; WIDTH]; HEIGHT]; CHANNELS] =
            [[[Int256::ZERO; WIDTH]; HEIGHT]; CHANNELS];

        for i in 0..CHANNELS {
            for j in 0..HEIGHT {
                for k in 0..WIDTH {
                    image[i][j][k] = from_str(&data.image[i][j][k])?;
                }
            }
        }

        let mut features: [Int256; FEAT_LEN] = [Int256::ZERO; FEAT_LEN];

        for i in 0..FEAT_LEN {
            features[i] = from_str(&data.features[i])?;
        }

        let threshold: Int256 = from_str(&data.threshold)?;
        let nonce: Int256 = from_str(&data.nonce)?;
        let address: Int256 = from_str(&data.address)?;

        Ok(InputWthFeatures {
            image,
            features,
            threshold,
            nonce,
            address,
        })
    }
}

#[derive(Deserialize)]
pub struct InputWthFeaturesUnparsed {
    pub image: Vec<Vec<Vec<String>>>,
    pub features: Vec<String>,
    pub threshold: String,
    pub nonce: String,
    pub address: String,
}

/// Ordinary input
pub struct InputFeatureless<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize> {
    pub image: [[[Int256; WIDTH]; HEIGHT]; CHANNELS],
    pub threshold: Int256,
    pub nonce: Int256,
    pub address: Int256,
}

impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize> ModelInput
    for InputFeatureless<WIDTH, HEIGHT, CHANNELS>
{
    type Unparsed = InputUnparsed;

    fn from_json_bytes(bytes: &[u8]) -> Result<Self, InputError> {
        let data: InputUnparsed = serde_json::from_slice(bytes)?;

        InputFeatureless::from_unparsed(data)
    }

    fn from_json(path: &str) -> Result<Self, InputError> {
        let file: File = File::open(path)?;
        let reader: BufReader<File> = BufReader::new(file);

        let data: InputUnparsed = serde_json::from_reader(reader)?;

        InputFeatureless::from_unparsed(data)
    }

    fn from_unparsed(data: InputUnparsed) -> Result<Self, InputError> {
        let inp_channels: usize = data.image.len();
        let inp_height: usize = data.image[0].len();
        let inp_width: usize = data.image[0][0].len();

        if inp_channels != CHANNELS || inp_height != HEIGHT || inp_width != WIDTH {
            return Err(InputError::DimesionMismatch);
        }

        let mut image: [[[Int256; WIDTH]; HEIGHT]; CHANNELS] =
            [[[Int256::ZERO; WIDTH]; HEIGHT]; CHANNELS];

        for i in 0..CHANNELS {
            for j in 0..HEIGHT {
                for k in 0..WIDTH {
                    image[i][j][k] = from_str(&data.image[i][j][k])?;
                }
            }
        }

        let threshold: Int256 = from_str(&data.threshold)?;
        let nonce: Int256 = from_str(&data.nonce)?;
        let address: Int256 = from_str(&data.address)?;

        Ok(InputFeatureless {
            image,
            threshold,
            nonce,
            address,
        })
    }
}

#[derive(Deserialize)]
pub struct InputUnparsed {
    pub image: Vec<Vec<Vec<String>>>,
    pub threshold: String,
    pub nonce: String,
    pub address: String,
}
