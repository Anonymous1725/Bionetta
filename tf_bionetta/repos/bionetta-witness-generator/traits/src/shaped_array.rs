use crate::{
    domains::Int256,
    introspect::{CircuitIntrospect, CircuitIntrospectDynamic, CircuitNode},
};
use std::ops::{Index, IndexMut};

#[derive(Clone, Copy)]
pub struct Array<const LEN: usize, T> {
    pub data: [T; LEN],
    pub shape: [usize; 3],
}
#[derive(Clone, Copy)]
pub struct Array2d<const WIDTH: usize, const HEIGHT: usize, T> {
    pub data: [[T; WIDTH]; HEIGHT],
    pub shape: [usize; 3],
}
#[derive(Clone, Copy)]
pub struct Array3d<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, T> {
    pub data: [[[T; WIDTH]; HEIGHT]; CHANNELS],
    pub shape: [usize; 3],
}

#[derive(Clone)]
pub struct ShapedVec<T> {
    pub data: Vec<T>,
    pub shape: [usize; 3],
}

pub struct ShapedVec2d<T> {
    pub data: Vec<Vec<T>>,
    pub shape: [usize; 3],
}

impl<const LEN: usize, T> Array<LEN, T> {
    pub fn from_fn<F: FnMut(usize) -> T>(mut f: F) -> Self {
        let data = std::array::from_fn(|i| f(i));
        Self {
            data,
            shape: [LEN, 0, 0],
        }
    }
}

impl<const LENGTH: usize, T> From<[T; LENGTH]> for Array<LENGTH, T> {
    fn from(value: [T; LENGTH]) -> Self {
        Self {
            data: value,
            shape: [LENGTH, 0, 0],
        }
    }
}

impl<const WIDTH: usize, const HEIGHT: usize, T> From<[[T; WIDTH]; HEIGHT]>
    for Array2d<WIDTH, HEIGHT, T>
{
    fn from(value: [[T; WIDTH]; HEIGHT]) -> Self {
        Self {
            data: value,
            shape: [WIDTH, HEIGHT, 0],
        }
    }
}

impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, T>
    From<[[[T; WIDTH]; HEIGHT]; CHANNELS]> for Array3d<WIDTH, HEIGHT, CHANNELS, T>
{
    fn from(value: [[[T; WIDTH]; HEIGHT]; CHANNELS]) -> Self {
        Self {
            data: value,
            shape: [WIDTH, HEIGHT, CHANNELS],
        }
    }
}

pub trait ShapedArray: Index<usize> + IndexMut<usize> {
    type Element;

    const SHAPE: [usize; 3];

    fn iter(&self) -> std::slice::Iter<'_, Self::Element>;
}

/* -------------------------- Shaped Array impls -------------------------- */

impl<const LEN: usize, T> ShapedArray for Array<LEN, T> {
    type Element = T;

    const SHAPE: [usize; 3] = [LEN, 0, 0];

    fn iter(&self) -> std::slice::Iter<'_, Self::Element> {
        self.data.iter()
    }
}
impl<const WIDTH: usize, const HEIGHT: usize, T> ShapedArray for Array2d<WIDTH, HEIGHT, T> {
    type Element = T;

    const SHAPE: [usize; 3] = [WIDTH, HEIGHT, 0];

    fn iter(&self) -> std::slice::Iter<'_, Self::Element> {
        self.data.as_flattened().iter()
    }
}
impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, T> ShapedArray
    for Array3d<WIDTH, HEIGHT, CHANNELS, T>
{
    type Element = T;

    const SHAPE: [usize; 3] = [WIDTH, HEIGHT, CHANNELS];

    fn iter(&self) -> std::slice::Iter<'_, Self::Element> {
        self.data.as_flattened().as_flattened().iter()
    }
}

/* -------------------------- Indexing impls -------------------------- */

impl<const LEN: usize, T> Index<usize> for Array<LEN, T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}
impl<const LEN: usize, T> IndexMut<usize> for Array<LEN, T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

impl<const WIDTH: usize, const HEIGHT: usize, T> Index<usize> for Array2d<WIDTH, HEIGHT, T> {
    type Output = [T; WIDTH];

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}
impl<const WIDTH: usize, const HEIGHT: usize, T> IndexMut<usize> for Array2d<WIDTH, HEIGHT, T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, T> Index<usize>
    for Array3d<WIDTH, HEIGHT, CHANNELS, T>
{
    type Output = [[T; WIDTH]; HEIGHT];

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}
impl<const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, T> IndexMut<usize>
    for Array3d<WIDTH, HEIGHT, CHANNELS, T>
{
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

pub trait DynamicShapedArray: Index<usize> + IndexMut<usize> {
    type Element;
    type Iter<'a>: Iterator<Item = &'a Self::Element>
    where
        Self: 'a;

    fn shape(&self) -> [usize; 3];

    fn iter(&self) -> Self::Iter<'_>;
}

impl<T> From<Vec<T>> for ShapedVec<T> {
    fn from(value: Vec<T>) -> Self {
        let len = value.len();
        Self {
            data: value,
            shape: [len, 0, 0],
        }
    }
}

impl<T> From<Vec<Vec<T>>> for ShapedVec2d<T> {
    fn from(value: Vec<Vec<T>>) -> Self {
        let height = value.len();
        let width = value[0].len();

        assert!(
            value.iter().all(|row| row.len() == width),
            "Fully dynamic vectors are not supported"
        );

        Self {
            data: value,
            shape: [width, height, 0],
        }
    }
}

/* -------------------------- Dynamic Shaped Array impls -------------------------- */

impl<T> DynamicShapedArray for ShapedVec<T> {
    type Element = T;
    type Iter<'a>
        = std::slice::Iter<'a, T>
    where
        T: 'a;

    fn shape(&self) -> [usize; 3] {
        self.shape
    }

    fn iter(&self) -> Self::Iter<'_> {
        self.data.iter()
    }
}

impl<T> DynamicShapedArray for ShapedVec2d<T> {
    type Element = T;
    type Iter<'a>
        = std::iter::Flatten<std::slice::Iter<'a, Vec<T>>>
    where
        T: 'a;

    fn shape(&self) -> [usize; 3] {
        self.shape
    }

    fn iter(&self) -> Self::Iter<'_> {
        self.data.iter().flatten()
    }
}

/* -------------------------- Indexing impls -------------------------- */

impl<T> Index<usize> for ShapedVec<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}
impl<T> IndexMut<usize> for ShapedVec<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

impl<T> Index<usize> for ShapedVec2d<T> {
    type Output = Vec<T>;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}
impl<T> IndexMut<usize> for ShapedVec2d<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

/* -------------------------- Introspect impls -------------------------- */

impl<T> CircuitIntrospect for T
where
    T: ShapedArray,
    T::Element: CircuitIntrospect,
{
    const LEAFS_COUNT: usize = 1;

    fn signals_count() -> usize {
        skip_zero_prod_usize(&Self::SHAPE) * T::Element::signals_count()
    }

    fn get_node() -> CircuitNode {
        let int = T::Element::get_node();
        match &int {
            CircuitNode::Component(_) => {
                let mut node = CircuitNode::array_component(Self::SHAPE);
                T::Element::introspect("name", &mut node);
                node
            }
            CircuitNode::Signal(_) => CircuitNode::array_signal(Self::SHAPE),
            _ => panic!("Unsupported type of array"),
        }
    }

    fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.iter().for_each(|x| x.flatten_circuit(values));
    }

    fn introspect(name: &str, root: &mut CircuitNode) {
        let node = Self::get_node();
        root.insert_leaf(name, node);
    }
}

macro_rules! impl_dyn_introspect_arr {
    ($TYPE: ty, $($GENERICS: tt)*) => {
        impl <$($GENERICS)*> CircuitIntrospectDynamic for $TYPE where T: CircuitIntrospectDynamic{
            const LEAFS_COUNT: usize = 1;

            fn signals_count(&self) -> usize {
                skip_zero_prod_usize(&self.shape) * self.iter().next().unwrap().signals_count()
            }

            fn get_node(&self) -> CircuitNode {
                let some = &self.iter().next().unwrap();

                match some.get_node() {
                    CircuitNode::Component(_) => {
                        let mut node = CircuitNode::array_component(self.shape);
                        some.introspect("name", &mut node);
                        node
                    }
                    CircuitNode::Signal(_) => CircuitNode::array_signal(self.shape),
                    _ => panic!("Unsupported type of array"),
                }
            }

            fn flatten_circuit(&self, values: &mut Vec<Int256>) {
                self.iter().for_each(|x| x.flatten_circuit(values));
            }

            fn introspect(&self, name: &str, root: &mut CircuitNode) {
                let node = self.get_node();
                root.insert_leaf(name, node);
            }
        }
    };
}

impl_dyn_introspect_arr!(Array<WIDTH, T>, const WIDTH: usize, T);
impl_dyn_introspect_arr!(Array2d<WIDTH, HEIGHT, T>, const WIDTH: usize, const HEIGHT: usize, T);
impl_dyn_introspect_arr!(Array3d<WIDTH, HEIGHT, CHANNELS, T>, const WIDTH: usize, const HEIGHT: usize, const CHANNELS: usize, T);

macro_rules! impl_dyn_introspect_vec {
    ($($TYPE: ty), *) => {
        $(
            impl<T> CircuitIntrospectDynamic for $TYPE where T: CircuitIntrospectDynamic{

                const LEAFS_COUNT: usize = 1;

                fn signals_count(&self) -> usize {

                    let some = self.iter().next().expect("Expected non-empty array");
                    skip_zero_prod_usize(&self.shape) * some.signals_count()
                }

                fn get_node(&self) -> CircuitNode {
                    let some = self.iter().next().expect("Expected non-empty array");

                    match some.get_node() {
                        CircuitNode::Component(_) => {
                            let mut node = CircuitNode::array_component(self.shape);
                            some.introspect("name", &mut node);
                            node
                        }
                        CircuitNode::Signal(_) => CircuitNode::array_signal(self.shape),
                        _ => panic!("Unsupported type of array"),
                    }
                }

                fn flatten_circuit(&self, values: &mut Vec<Int256>) {
                    self.iter().for_each(|x| x.flatten_circuit(values));
                }

                fn introspect(&self, name: &str, root: &mut CircuitNode) {
                    let node = self.get_node();
                    root.insert_leaf(name, node);
                }
            }
        )*
    };
}

impl_dyn_introspect_vec!(ShapedVec<T>, ShapedVec2d<T>);

pub const fn skip_zero_prod_usize(arr: &[usize]) -> usize {
    let mut i = 0;
    let len = arr.len();
    let mut res = 1;

    while i < len {
        res *= arr[i] + (arr[i] == 0) as usize;
        i += 1;
    }

    res
}