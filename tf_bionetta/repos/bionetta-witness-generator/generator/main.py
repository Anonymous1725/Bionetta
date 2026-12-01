import typer
from pathlib import Path
from typing import Dict, Any

# IMPORTANT NOTE!!!
# Do not change the name of this module under any circumstances, otherwise the module will conflict with bionetta-circom
# Maybe somehow fix later
from core import runtime_init
from core.templates import generate_architecture_on_rust
from core.logging import VerboseMode
from core.utils import(
    Consts,
    ProvingBackend,
    load_json,
    write_file,
)

# For external codegen
from core.utils import get_number_of_constraints
from core.templates import(
    generate_rust_lib,
    init_main_precompute,
)


app = typer.Typer(help=('CLI for generating Rust code for neural networks in Python'))

def generate(
    nn_architecture: Dict[str, Any],
    proving_backend: ProvingBackend,
    rust_project_path: Path,
    verbose: int | VerboseMode = VerboseMode.INFO,
):

    runtime_init(
        name=nn_architecture['name'],
        proving_backend=proving_backend,
        rust_project=rust_project_path,
        input_shape=nn_architecture['input_shape'],
        layers_specifications=nn_architecture['layers'],
        verbose=verbose,
    )
    architecture = generate_architecture_on_rust(nn_architecture['input_shape'], nn_architecture['layers'])
    write_file(architecture, Consts.OUTPUT_PATH)


@app.command()
def gen_rust(
    nn_architecture: Path,
    ultra_groth: bool = True,
    rust_project_path: Path = "./test",
):
    json_data = load_json(nn_architecture)
    generate(json_data, ProvingBackend.ULTRAGROTH if ultra_groth else ProvingBackend.GROTH16, rust_project_path)


if __name__ == "__main__":
    app()
