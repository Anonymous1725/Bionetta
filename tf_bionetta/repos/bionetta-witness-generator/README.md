# bionetta-witness-gen

Rust Implementation of witness generator for **Bionetta Protocol**. This library generates witnesses for circuits built on [bionetta](https://github.com/anonymous/bionetta-tf) architecture.

## Project structure

The witness generator consists of two main parts: the layers' implementation and the witness extractor. Each layer from the Circom implementation is manually rewritten in Rust exclusively for signal evaluation (parts of the Circom code that do not belong to the witness are skipped, e.g., constraint checks). The witness extractor is a set of functionalities that allow us to sync Circom's signal ordering (provided in the `.sym` file) with ours.

The general flow is depicted below:
![General flow](assets/bionetta-flow.png)

## Example

You can find an example of witness generation in the `example` folder. Use `cargo run --release --bin precompute` to precompute push indexes and `cargo run --release --bin mnist` to generate witness. The `.sym` and `.r1cs` files are provided.

## How to create a custom witness

Let's assume you have a bionetta-circom circuit. To generate a witness correctly, you should follow the next steps:

- Translate circuit to Rust
- (Optional) Precompute `.sym`
- Run witness generator

### Circuit translation

This is the most laborious part of the process. Code generator located in bionetta-tf leverages this task for you, but let's do it fully manually. Consider a simple example :

``` circom
template Example(){
    var p = 20;
    
    signal input image[1][28][28];

    component layer1Comp = Flatten(28,28,1,64,get_dense_W(),get_dense_b());
    layer1Comp.inp <== image;

    component layer2Comp = VectorLeakyReLUwithCutPrecision(64,p,2*p,5);
    layer2Comp.inp <== layer1Comp.out;

    component layer3Comp = Dense(64,10,get_dense_1_W(),get_dense_1_b());
    layer3Comp.inp <== layer2Comp.out;

    component lastLayerComp = VectorLeakyReLUwithCutPrecision(10,p,2*p,0);
    lastLayerComp.inp <== layer3Comp.out;
    
    signal output out[10] <== lastLayerComp.out;
}
```

Layers implemented in Rust have synced naming and structures with Circom ones, so you generally can pass the same arguments to Rust layers. Firstly, let's define aliases to avoid bulky declarations:

``` rust
const p: usize = 20;
//Macros implemented for most layers that require operations on their generics.
type layer1CompAlias = MacroFlatten!(28,28,1,64); 
type layer2CompAlias = VectorLeakyReLUwithCutPrecision<10,p,{2*p},0>;
type layer3CompAlias = Dense<64, 10>;
type layer4CompAlias = VectorLeakyReLUwithCutPrecision<10,p,{2*p},0>;
```

Now we will simply declare Rust template and implement its execution:

```rust
// We wrap inputs for templates to use traits over them later
pub struct InputExample {
    pub image: [[[Int256; 28]; 28]; 1],
}

pub struct Example {
    image: [[[Int256; 28]; 28]; 1],
    layer1Comp: layer1CompAlias,
    layer2Comp: layer2CompAlias,
    layer3Comp: layer3CompAlias,
    layer4Comp: layer4CompAlias
    out: [Int256; 10]
}
```

Each layer implements the `new()` function, which executes the corresponding layer over the given inputs (and weights).

```rust
impl Example {
    pub fn new(input: InputExample) -> Self {
        // Now replicate Circom's flow
        let image = input.image;
        let layer1Comp = layer1CompAlias::new(image, &dense_W, &dense_b);
        let layer2Comp = layer2CompAlias::new(*layer1Comp.out());
        let layer3omp = layer3CompAlias::new(*layer2Comp.out(), &dense_1_W, &dense_1_b);
        let layer4Comp = layer4CompAlias::new(*layer3Comp.out());
        let out = *layer4Comp.out();
        
        Example {
            image, layer1Comp, layer2Comp, layer3Comp, layer4Comp, out
        }
    }
...
```

Right now `Example` stores all signals necessary for witness generation, although due to the constraint simplification process we can not predict it's order. Hence we ought to use `.sym` file, which ties internal circom name of signal with it position inside witness vector.

To tie Rust signal ordering with Circom one we use next approach: each layer or templates implement `Precomputable` and `Extractable` traits: first one creates hash map (in form of JsonValue; could be implemented without json later) between name of signal and position on which it appears in Rust program execution, second one pushes those values into array. You can derive those traits for your struct using macro:

``` rust
#[derive(Precomputable, Extractable)]
pub struct Example {
    image: [[[Int256; 28]; 28]; 1],
    layer1Comp: layer1CompAlias,
    layer2Comp: layer2CompAlias,
    ...
```

**CAUTION!!!** The fields of your struct should have the same name as their `Circom` matches; field ordering does not matter. Also, the size of any field should be known at compile time.

To execute precomputation, use this function: `precompute_groth::<Example>("your_sym_file.sym", "your_dest_path.rs")` or use `precompute_groth_debug::<Example>(sym_path: &str) -> Vec<u32>` to store indexes in memory (it's much slower).
Then generate witness using `write_witness_groth::<Example>(your_input, push_indxs, output_path)` (don't forget to import precomputed indexes or load them from memory).
