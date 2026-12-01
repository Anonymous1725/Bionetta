"""
CLI for inteacting with the generator module that 
generates the Circom code based on the neural network
architecture specification and weights provided
"""

# NOTE: Hasn't been tested in a long time, so it may not work
import json
from pathlib import Path
from typing import Annotated

import typer

from main import CircuitGenerator
from src.logging import create_logger, VerboseMode

# Initialize the CLI client
app = typer.Typer(help=('CLI for generating Circom code for neural networks in Python'))


@app.command()
def generate(
    architecture_path: Annotated[
        Path, 
        typer.Option(help='Path to the neural network architecture specification')
    ],
    weights_path: Annotated[
        Path, 
        typer.Option(help='Path to the neural network weights')
    ],
    lookups: Annotated[
        bool, 
        typer.Option(help=('Whether to use lookups'))
    ] = False,
    output_folder: Annotated[
        Path, 
        typer.Option('--out', help='Path to the generated output folder')
    ] = 'test/circuits/model',
    bionetta_circom_folder: Annotated[
        Path, 
        typer.Option('--bionetta-circom', help='Path to the bionetta-circom github root folder')
    ] = '../../..',
    skip_weights: Annotated[
        bool, 
        typer.Option(help=('Whether to generate the circuit only ' 
                           'without proper weights (typically for debugging purposes)'))
    ] = False,
    verbose: Annotated[
        int, 
        typer.Option(help=('Verbose level. 0 - WARNING, 1 - INFO, 2 - DEBUG'))
    ] = VerboseMode.INFO.value,
) -> None:
    # 1. Create logger
    verbose = VerboseMode(verbose)
    logger = create_logger(verbose)
    
    # 2. Load the architecture and weights into dictionaries
    with open(architecture_path, 'r') as file:
        architecture = json.load(file)

    with open(weights_path, 'r') as file:
        weights = json.load(file)

    # 3. Generate the Circom code
    generator = CircuitGenerator(
        architecture=architecture,
        weights=weights,
        circom_folder=bionetta_circom_folder,
        ultra_groth=lookups,
        logger=logger
    )
    logger.info(f'Generating circuit for the model: {generator.model_name}...')
    generator.build(
        target_folder=output_folder,
        skip_weights=skip_weights,
    )
    

if __name__ == '__main__':
    app()
    