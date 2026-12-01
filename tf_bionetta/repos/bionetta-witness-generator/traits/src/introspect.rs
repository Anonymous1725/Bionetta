use crate::{
    domains::Int256,
    shaped_array::skip_zero_prod_usize,
};
use indexmap::IndexMap;

pub trait CircuitIntrospect {
    const LEAFS_COUNT: usize;

    fn signals_count() -> usize;

    fn get_node() -> CircuitNode;

    fn flatten_circuit(&self, values: &mut Vec<Int256>);

    fn introspect(name: &str, root: &mut CircuitNode);
}
pub trait CircuitIntrospectDynamic {
    const LEAFS_COUNT: usize;

    fn signals_count(&self) -> usize;

    fn get_node(&self) -> CircuitNode;

    fn flatten_circuit(&self, values: &mut Vec<Int256>);

    fn introspect(&self, name: &str, root: &mut CircuitNode);
}
#[derive(Clone, Debug)]
pub enum CircuitNode {
    Signal(Signal),
    Component(Component),
    ArrayComponent(ArrayComponent),
    ArraySignal(ArraySignal),
}

#[derive(Clone, Debug)]
pub struct Signal {
    pub start_index: usize,
}
#[derive(Clone, Debug)]
pub struct Component {
    pub leafs: IndexMap<String, Box<CircuitNode>>,
    pub start_index: usize,
    pub size: usize,
}

#[derive(Clone, Debug)]
pub struct ArrayComponent {
    pub components: Vec<CircuitNode>,
    pub dims: [usize; 3],
    pub start_index: usize,
}

#[derive(Clone, Debug)]
pub struct ArraySignal {
    pub dims: [usize; 3],
    pub start_index: usize,
}

#[derive(Debug)]
pub enum CircuitTraverseError {
    KeyNotFound { name: String, expr: String },
    OutOfBound { name: String, expr: String },
    SignalTraverse { name: String, expr: String },
    MissingIndexer { name: String, expr: String },
    InvalidExpr { expr: String },
}

impl std::fmt::Display for CircuitTraverseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::KeyNotFound { name, expr } => {
                write!(f, "Var `{}` not found in circuit, {}", name, expr)
            }
            Self::OutOfBound { name, expr } => {
                write!(f, "Index out of bound at var `{}`, {}", name, expr)
            }
            Self::SignalTraverse { name, expr } => {
                write!(f, "Trying to traverse over signal `{}`, {}", name, expr)
            }
            Self::MissingIndexer { name, expr } => {
                write!(f, "Missing indexer at array component `{}`, {}", name, expr)
            }
            Self::InvalidExpr { expr } => {
                write!(f, "Invalid expression {}", expr)
            }
        }
    }
}

impl CircuitNode {
    pub fn signal() -> Self {
        Self::Signal(Signal { start_index: 0 })
    }

    pub fn component(leafs: usize, signals_count: usize) -> Self {
        Self::Component(Component {
            leafs: IndexMap::with_capacity(leafs as usize),
            start_index: 0,
            size: signals_count,
        })
    }

    pub fn array_component(dims: [usize; 3]) -> Self {
        Self::ArrayComponent(ArrayComponent {
            components: Vec::with_capacity(skip_zero_prod_usize(&dims)),
            dims,
            start_index: 0,
        })
    }

    pub fn array_signal(dims: [usize; 3]) -> Self {
        Self::ArraySignal(ArraySignal {
            dims,
            start_index: 0,
        })
    }

    pub fn insert_leaf(&mut self, name: &str, node: CircuitNode) {
        match self {
            Self::Component(val) => {
                val.leafs.insert(name.to_string(), Box::new(node));
            }
            Self::ArrayComponent(arr) => {
                for _ in 0..skip_zero_prod_usize(&arr.dims) {
                    arr.components.push(node.clone());
                }
            }
            _ => panic!("Can't insert leaf into non-component node"),
        }
    }

    fn yield_str(&self, out: &mut String, indent: usize) {
        let pad = "  ".repeat(indent);

        match self {
            CircuitNode::Signal(signal) => {
                out.push_str(&format!("{}signal {}\n", pad, signal.start_index));
            }
            CircuitNode::ArraySignal(arr) => {
                out.push_str(&format!("{}array signal {}\n", pad, arr.start_index));
            }
            CircuitNode::Component(comp) => {
                out.push_str(&format!("{}component\n", pad));
                for (name, node) in &comp.leafs {
                    out.push_str(&format!("{}  {}\n", pad, name));
                    node.yield_str(out, indent + 2);
                }
            }
            CircuitNode::ArrayComponent(arr) => {
                out.push_str(&format!(
                    "{}array component length {} of type:\n",
                    pad,
                    skip_zero_prod_usize(&arr.dims)
                ));
                for node in &arr.components {
                    node.yield_str(out, indent + 1);
                }
            }
        }
    }

    pub fn display(&self) -> String {
        let mut res = String::new();
        self.yield_str(&mut res, 0);
        res
    }

    pub fn size_of_val(&self) -> usize {
        
        let mut size = 0;

        match self {
            CircuitNode::Signal(signal) => {
                size += std::mem::size_of_val(signal);
            }   
            CircuitNode::ArraySignal(arr) => {
                size += std::mem::size_of_val(arr);
            }
            CircuitNode::Component(comp) => {
                size += std::mem::size_of_val(comp);
                comp.leafs.keys().for_each(|key| size += std::mem::size_of_val(key));
                comp.leafs.values().for_each(|val| {
                    size += size_of_val(val);
                    size += val.size_of_val();
                });
            }
            CircuitNode::ArrayComponent(arr) => {
                size += std::mem::size_of_val(arr);
                arr.components.iter().for_each(|comp| size += comp.size_of_val());
            }
        }

        size
    }

    pub fn enumerate(&mut self, index: &mut usize) {
        match self {
            Self::Signal(val) => {
                val.start_index = *index;
                *index += 1;
            }
            Self::Component(comp) => {
                comp.start_index = *index;
                comp.leafs.iter_mut().for_each(|node| {
                    node.1.enumerate(index);
                });
            }
            Self::ArrayComponent(arr) => {
                arr.start_index = *index;
                arr.components
                    .iter_mut()
                    .for_each(|comp| comp.enumerate(index));
            }
            Self::ArraySignal(arr) => {
                arr.start_index = *index;
                let size = skip_zero_prod_usize(&arr.dims);
                *index += size;
            }
        }
    }

    /// Consumes all leafs of `other` if both are components, otherwise does nothing
    pub fn consume(&mut self, other: CircuitNode) {
        match (self, other) {
            (CircuitNode::Component(target), CircuitNode::Component(mut source)) => {
                target.leafs.extend(std::mem::take(&mut source.leafs));
            }
            _ => {}
        }
    }

    pub fn take_leaf(&mut self, name: &str) -> Option<Box<Self>> {
        if let CircuitNode::Component(comp) = self {
            comp.leafs.swap_remove(name)
        } else {
            None
        }
    }

    pub fn get_mut_component(&mut self, name: &str) -> Option<&mut Box<Self>> {
        if let CircuitNode::Component(comp) = self {
            comp.leafs.get_mut(name)
        } else {
            None
        }
    }

    pub fn get_leaf(
        &self,
        name: &str,
        full_path: &str,
        indexes: &Option<[usize; 3]>,
    ) -> Result<&CircuitNode, CircuitTraverseError> {
        let mut res: &CircuitNode;

        match self {
            Self::Component(comp) => {
                res = comp
                    .leafs
                    .get(name)
                    .ok_or(CircuitTraverseError::KeyNotFound {
                        name: name.to_string(),
                        expr: full_path.to_string(),
                    })?;

                if let CircuitNode::ArrayComponent(arr) = res {
                    let dims = indexes.ok_or(CircuitTraverseError::MissingIndexer {
                        name: name.to_string(),
                        expr: full_path.to_string(),
                    })?;

                    let idx = dims[0] + dims[1] * arr.dims[0] + dims[2] * arr.dims[0] * arr.dims[1];

                    if !bound_check(&dims, &arr.dims) || idx >= arr.components.len() {
                        println!(
                            "input {:?} stored {:?} idx {} len {}",
                            dims,
                            arr.dims,
                            idx,
                            arr.components.len()
                        );
                        return Err(CircuitTraverseError::OutOfBound {
                            name: name.to_string(),
                            expr: full_path.to_string(),
                        });
                    }

                    res = &arr.components[idx]
                }
                Ok(res)
            }

            _ => Err(CircuitTraverseError::SignalTraverse {
                name: name.to_string(),
                expr: full_path.to_string(),
            }),
        }
    }

    pub fn get_index(&self, expr: &str) -> Result<usize, CircuitTraverseError> {
        
        let mut name_buffer: Vec<&str> = Vec::with_capacity(10);
        let mut index_buffer: Vec<Option<[usize; 3]>> = Vec::with_capacity(10);

        extract_names(expr, &mut name_buffer, &mut index_buffer);

        let mut current_node = self;

        for i in 0..name_buffer.len() {
            current_node = current_node.get_leaf(&name_buffer[i], expr, &index_buffer[i])?;
        }

        let mut res_ind = 0;
        let last_name = name_buffer.last().ok_or(CircuitTraverseError::InvalidExpr {
            expr: expr.to_string(),
        })?;
        let last_indexes = index_buffer.last().unwrap();

        match current_node {
            Self::Signal(val) => res_ind = val.start_index,

            Self::ArraySignal(arr) => {
                let dims = last_indexes.ok_or(CircuitTraverseError::MissingIndexer {
                    name: last_name.to_string(),
                    expr: expr.to_string(),
                })?;

                if !bound_check(&dims, &arr.dims) {
                    return Err(CircuitTraverseError::OutOfBound {
                        name: last_name.to_string(),
                        expr: expr.to_string(),
                    });
                }

                let idx = dims[0] + dims[1] * arr.dims[0] + dims[2] * arr.dims[0] * arr.dims[1];

                res_ind = arr.start_index + idx;
            }

            _ => {}
        }

        Ok(res_ind)
    }
}


fn extract_names<'a>(expr: &'a str, name_buffer: &mut Vec<&'a str>, index_buffer: &mut Vec<Option<[usize; 3]>>) {
    let levels = expr.split('.');

    levels.for_each(|level| {
        let ni = level.split_once('[');

        if let Some(name_indx) = ni {
            name_buffer.push(name_indx.0);
            
            let mut dims = [0 as usize; 3];
            let mut i = 0;

            name_indx.1.split(|c| c == '[' || c == ']').filter(|p| !p.is_empty()).for_each(|x| {
                if i >= 3  {
                    panic!("Error at {}, only dimensions up to 3 are supported", expr);
                }
                dims[i] = usize::from_str_radix(x, 10).expect("Failed to parse indexer");
                i += 1;
            });

            dims[0..i].reverse();
            index_buffer.push(Some(dims));
        }
        else {
            name_buffer.push(level);
            index_buffer.push(None);
        }
    });
} 

fn bound_check(indxs: &[usize], _ref: &[usize]) -> bool {
    for i in 0.._ref.len() {
        if _ref[i] != 0 && indxs[i] >= _ref[i] {
            return false;
        }
    }
    true
}

macro_rules! impl_introspect_for_signal {
    ($($TYPE: ty), *) => {
        $(
            impl CircuitIntrospect for $TYPE {

                const LEAFS_COUNT: usize = 0;

                fn signals_count() -> usize {
                    1
                }

                fn get_node() -> CircuitNode {
                    CircuitNode::signal()
                }

                fn flatten_circuit(&self, values: &mut Vec<Int256>) {
                    values.push((*self).into());
                }

                fn introspect(name: &str, root: &mut CircuitNode) {
                    let node = CircuitNode::signal();
                    root.insert_leaf(name, node);
                }
            }
            impl CircuitIntrospectDynamic for $TYPE {
                const LEAFS_COUNT: usize = 0;

                fn signals_count(&self) -> usize {
                    1
                }

                fn get_node(&self) -> CircuitNode {
                    CircuitNode::signal()
                }

                fn flatten_circuit(&self, values: &mut Vec<Int256>) {
                    values.push((*self).into());
                }

                fn introspect(&self, name: &str, root: &mut CircuitNode) {
                    let node = CircuitNode::signal();
                    root.insert_leaf(name, node);
                }
            }
        )*
    };
}

impl_introspect_for_signal!(u8, u16, u32, u64, i8, i16, i32, i64, Int256);

impl<const LEN: usize, T> CircuitIntrospect for [T; LEN]
where
    T: CircuitIntrospect,
{
    const LEAFS_COUNT: usize = 1;

    fn signals_count() -> usize {
        LEN * T::signals_count()
    }

    fn get_node() -> CircuitNode {
        CircuitNode::signal()
    }

    fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.iter().for_each(|x| x.flatten_circuit(values));
    }

    fn introspect(_name: &str, _root: &mut CircuitNode) {
        panic!("Use wrapper arrays from traits::shaped_array")
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_name_extractor() {

        let expr = "main.layer2Comp[2][2][asd].activation[1].absInChunks[15]";

        let mut name_buff = Vec::new();
        let mut indx_buff = Vec::new();
        extract_names(expr, &mut name_buff, &mut indx_buff);

        println!("{:?}", name_buff);
        println!("{:?}", indx_buff);
    }
}