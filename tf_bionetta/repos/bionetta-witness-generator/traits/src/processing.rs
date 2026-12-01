pub trait Computable {
    type Input;

    fn process(input: Self::Input, layer: &mut Box<Self>);
}

pub trait Lookupable {
    const CHUNKS_NUM: usize;

    fn gather_chunks(&self) -> Vec<u32>;

    fn chunks(&self) -> Vec<&[u32]>;

    fn update_frequencies(&self, frequencies: &mut [u32]);
}
