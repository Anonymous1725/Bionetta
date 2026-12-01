"""
Entrypoint for the generator. This script is used to generate the circuit code
for a neural network.
"""

from pathlib import Path
from typing import Dict, List, Any

from src.layers import PostActivation, TensorAdd, LeakyReLU, L2UnitNormalization
from src.circom_layer import CircomLayer
from src.convert import convert_layer_to_circom
from src.template.main import(
    generate_preinitialization_code,
    generate_signals_code,
    generate_posseidon_hashing_code,
    generate_verify_distance_code,
    generate_threshold_verification_code,
    generate_finalization_code,
    CIRCOM_WEIGHTS_FILE_NAME,
)
from src.logging import (
    VerboseMode, 
    print_success_message
)
from src.utils import (
    Consts,
    ProvingBackend,
    UltraGroth,
    check_layers_with_activation
)


class CircuitGenerator:
    """
    Class for generating the circuit code for a neural network
    """
    
    def __init__(
        self,
        architecture: Dict[str, Any],
        weights: Dict[str, Any],
        circom_folder: Path,
        proving_backend: ProvingBackend,
        verbose: int | VerboseMode = VerboseMode.INFO.value,
    ) -> None:
        """
        Initializes the circuit generator with the given parameters
        
        Args:
            architecture: Dict[str, Any] - architecture specification of the neural network
            weights: Dict[str, Any] - weights of the neural network
            circom_folder: Path - path to the bionetta-circom folder
            logger: Logger - logger instance
        """
        
        self.architecture = architecture
        self.weights = weights
        self.circom_folder = Path(circom_folder)
        self.verbose = verbose
        
        # Extract some common parameters from the architecture
        self.model_name = architecture['name']
        self.layers = architecture['layers']
        self.layers_number = len(self.layers)
        self.input_shape = architecture['input_shape']
        
        self.last_layer_verify_dist = self.layers[-1]['type'] == 'VerifyDist'
        if self.last_layer_verify_dist:
            self.features_count = self.layers[-1]['length_in']
        else:
            self.features_count = 0

        if isinstance(proving_backend, UltraGroth):
            if check_layers_with_activation(
                self.layers,
                [LeakyReLU.TYPE_NAME, L2UnitNormalization.TYPE_NAME]
            ):
                self.base_precision = proving_backend.precision_multiplicity
            else:
                proving_backend = ProvingBackend.GROTH16(proving_backend.limb_size * proving_backend.precision_multiplicity)
                self.base_precision = proving_backend.precision
        else:
            self.base_precision = proving_backend.precision

        if isinstance(verbose, int):
            verbose = VerboseMode(verbose)
        assert isinstance(verbose, VerboseMode), 'Invalid verbose mode selected'
        
        Consts(
            proving_backend=proving_backend,
            verbose=verbose,
            layer_specs=self.layers.copy(),
        )


    def build(
        self,
        target_folder: Path,
    ) -> str:
        """
        Generates the circuits for the given neural network architecture and weights.
        
        Args:
            target_folder: Path - path to the folder where the circuit will be generated
        """
        
        # 1. Make sure the target folder exists
        target_folder = Path(target_folder)
        target_folder.mkdir(parents=True, exist_ok=True)
        code = ""
        
        # 2. Generate the circuit
        circom_file_name = target_folder / f'{self.model_name}.circom'
    
        # 2.1. Write the preinitialization code
        Consts.LOGGER.info('Adding imports...')
        code += generate_preinitialization_code(self.circom_folder)
        
        # 2.2. Generate input signals code
        Consts.LOGGER.info('Setting up input signals...')
        code += generate_signals_code(
            precision=self.base_precision,
            input_shape=self.input_shape
        )

        # 2.3. Verify the Posseidon Hashing if features are present
        if self.last_layer_verify_dist:
            Consts.LOGGER.info('Adding Posseidon hashing... (since features are present)')
            code += generate_posseidon_hashing_code(self.features_count)

        # the total precision is precision * precision_multiplicity
        # Python 3.7 or later versions preserve the order
        layers_names_to_id_and_prec_mul: Dict[str, List[int]] = { "dummy": [0, 1] }
        processed_layers: List[CircomLayer] = []

        # 3. Go layer by layer, generating the code for each layer
        for layer_id, layer in enumerate(self.layers, start=1):
            current_precision_multiplicity = list(layers_names_to_id_and_prec_mul.values())[-1][-1]
            circom_layer = convert_layer_to_circom(
                layer=layer,
                layer_id=layer_id,
                precision_in=current_precision_multiplicity,
                base_precision=self.base_precision,
            )
            
            layers_names_to_id_and_prec_mul[layer['name']] = [layer_id, -1]
            if isinstance(circom_layer, TensorAdd):
                circom_layer.set_other_layers_info(layers_names_to_id_and_prec_mul)

            # If the layer is specified as one to be skipped, it must return None
            elif circom_layer is None:
                Consts.LOGGER.warning(f'Skipping layer {layer_id} ({layer["name"]})...')
                continue

            # Write component to core
            if 'post_activation' not in circom_layer.layer_specification.keys():
                code += circom_layer.generate_code()
                layers_names_to_id_and_prec_mul[layer['name']][-1] = circom_layer.precision_multiplicity_out
            else:
                code += circom_layer \
                    .generate_code() \
                    .replace(f'layer{layer_id}Comp', f'layer{layer_id}Activationless')
                
                activation_layer = circom_layer.layer_specification['post_activation']
                activation_layer['type'] = PostActivation.TYPE_NAME
                activation_layer = convert_layer_to_circom(
                    layer=circom_layer.layer_specification['post_activation'],
                    layer_id=layer_id,
                    precision_in=circom_layer.precision_multiplicity_out,
                    base_precision=self.base_precision,
                )
                
                try:
                    shape_out = circom_layer.get_output_shape()
                except ValueError:
                    self._logger.error(f"Post activation after Layer {layer.name} is not supported")
                    if not self._ignore_errors:
                        raise ValueError(f"Post activation after Layer {layer.name} is not supported")

                    continue

                if 'shift' in circom_layer.layer_specification['post_activation'].keys():
                    shift = circom_layer.layer_specification['post_activation']['shift']
                    code += activation_layer.generate_code(shape=shape_out, last_param=shift)
                else:
                    code += activation_layer.generate_code(shape=shape_out)
                layers_names_to_id_and_prec_mul[layer['name']][-1] = activation_layer.precision_multiplicity_out
                
            processed_layers.append(circom_layer)

            if self.verbose == VerboseMode.DEBUG:
                circom_layer.print_precision()

            Consts.LOGGER.info(f'Layer {layer_id} ({layer["name"]}) processed successfully')

        # 4. Add final verification code  
        # 4.1. For feature extractor code, verify the distance
        if self.last_layer_verify_dist:
            code += generate_verify_distance_code(
                precision_multiplicity=current_precision_multiplicity,
                features_count=self.features_count,
                layers_num=self.layers_number
            )
        # 4.2. For liveness or similar, verify the threshold
        else:
            code += generate_threshold_verification_code(layers_num=self.layers_number)

        # 5. Add finalization code
        code += generate_finalization_code(self.base_precision)

        # 6. Generate weights
        Consts.LOGGER.info('Generating weights...')
        self.generate_weights(
            name=self.model_name,
            output_folder=target_folder,
            processed_layers=processed_layers,
            weights=self.weights
        )
        Consts.LOGGER.info('Weights generated successfully')

        # 7. Write to file
        with open(circom_file_name, 'w') as circom_file:
            circom_file.write(code)

        if Consts.CORRECT_GENERATION:
            print_success_message(msg=f'Circuit for the model {self.model_name} generated successfully!')
        else:
            raise ValueError("Something went wrong, check previous errors")


    def generate_weights(
        self,
        name: str,
        output_folder: Path,  
        processed_layers: List[CircomLayer],
        weights: Dict[str, Any],
    ) -> None:
        """
        Write all the weights to the circom and rust files
        """

        # Write weights for Circom file
        weights_circom_file: Path = output_folder / CIRCOM_WEIGHTS_FILE_NAME
        weights_rust_file: Path = output_folder / f'{name}.rs'

        with open(weights_circom_file, 'w') as model_file:
            model_file.write('pragma circom 2.1.6;\n\n')
        with open(weights_rust_file, 'w') as rust_file:
            rust_file.write('use traits::domains::Int256;\n\n')

        for layer in processed_layers:
            if layer.name in weights:
                layer.write_params(
                    weights_json=weights[layer.name], 
                    circom_path=weights_circom_file, 
                    rust_path=weights_rust_file
                )
