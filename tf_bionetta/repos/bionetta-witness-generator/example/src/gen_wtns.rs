// Witness generation example

mod architecture;
mod weights;

use architecture::simple_mnist_model::{MnistInput, SimpleMnistModel};
use std::thread;
use traits::input_loader::ModelInput;
use witness_generator::generation::wtns_groth::write_witness_groth;

// Import precomputed push indexes
// You can generate and load them on runtime using precompute_groth_debug() func
const SYM_INDEXES: [u32; 20466] = weights::mnist_indexes::SYM_INDEXES;

fn main() {
    let builder = thread::Builder::new().stack_size(32 * 1024 * 1024);
    let handle = builder
        .spawn(move || {
            // Load inputs from JSON (or bytes using from_json_bytes() func)
            let input = MnistInput::from_json(&"./input.json").unwrap();
    
            // Generate and write witness to file
            let _ =
                write_witness_groth::<SimpleMnistModel>(input, &SYM_INDEXES, &"./mnist_wtns.wtns");
        })
        .unwrap();
    handle.join().unwrap();
}
