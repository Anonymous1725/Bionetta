"""
Module implementing the Dense layer for the generator.
"""
from typing import Dict

import numpy as np

from src.circom_layer import CircomLayer
from src.weights import Weights
from src.utils import(
    Consts,
    Groth16,
    UltraGroth
)


class Dense(CircomLayer, Weights):
    """
    Class for handling Keras API Dense layer
    """
    
    TYPE_NAME = 'Dense'


    def out_shape(self) -> int:
        """
        Outputs the number of neurons in the layer
        """
        
        return self.layer_specification['output_neurons']


    def param_names(self) -> Dict[str, str]:
        s = self.layer_specification['name']

        return {
            'W': f"{s}/kernel:0",
            'b': f"{s}/bias:0"
        }


    def write_params(self, weights_json, circom_path: str, rust_path: str) -> None:
        for circom_var, weights_var in self.param_names().items():
            weights = np.array(weights_json[weights_var]).transpose()
            
            weights_prec = Weights.get_weights_prec(self.base_precision)
            if circom_var == 'b':
                weights_scale = 1 << (weights_prec * (self.precision_multiplicity_in + 1))
            else:
                weights_scale = 1 << weights_prec
            
            weights = weights * weights_scale
            key = f"{self.layer_specification['name']}_{circom_var}"

            with open(circom_path, 'a') as circom_file:
                Weights.write_circom_value(key, weights, circom_file)
            with open(rust_path, 'a') as rust_file:
                Weights.write_rust_value(self.layer_specification['name'], key, weights, rust_file, weights_scale)


    def generate_code(self) -> str:
        input = self.get_input()
        input_shape = list(self.layer_specification['input_neurons'])

        # Choose circom template based on shape 
        if len(input_shape) == 3:
            templ = 'Flatten'
        elif len(input_shape) == 1:
            templ = 'Dense'
        else:
            Consts.log_error(f"Unknown shape: {len(input_shape)} in Dense layer class")
            return ""

        comp_params = input_shape + [self.layer_specification['output_neurons']]
        comp_params = [str(i) for i in comp_params]
        for i in ('W', 'b'):
            comp_params.append(f"get_{self.layer_specification['name']}_{i}()")

        self.precision_multiplicity_out = self.precision_multiplicity_in + 1

        s = f"\n\tcomponent layer{self.layer_num}Comp = {templ}({','.join(comp_params)});\n"
        s += f"\tlayer{self.layer_num}Comp.inp <== {input};\n"
        return s


    def get_output_shape(self) :
        return [self.layer_specification['output_neurons']]