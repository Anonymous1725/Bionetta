// Example of sym precomputation
// ADD GENERATED FILE TO mod.rs !!!

mod architecture;
mod weights;

use architecture::simple_mnist_model::SimpleMnistModel;
use traits::precomputable::precompute_groth;

fn main() {
    precompute_groth::<SimpleMnistModel>("./mnist.sym", "./src/weights/mnist_indexes.rs");
}
