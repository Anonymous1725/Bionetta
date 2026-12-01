"""
Class for handling Keras API BatchNormalization layer
"""

from src.circom_layer import CircomLayer
from src.weights import Weights

from pathlib import Path
from typing import Dict

import numpy as np


class BatchNorm(CircomLayer, Weights):
    """
    Class for handling Keras API BatchNormalization layer
    """
    
    TYPE_NAME = 'BatchNormalization'
    
    
    def param_names(self) -> Dict[str, str]:
        """
        Dictionary, mapping parameter names used in Circom code
        to the names of the parameters in the weights JSON file.
        """
        
        return {
            'multiplier': 'alpha',
            'adder': 'beta'
        }
    

    def write_params(
        self, 
        weights_json: Dict[str, np.ndarray], 
        circom_path: Path, 
        rust_path: Path
    ) -> None:
        for circom_var, weights_var in self.param_names().items():
            weights = np.array(weights_json[weights_var]).transpose()

            weights_prec = Weights.get_weights_prec(self.base_precision)
            if circom_var == 'adder':
                weights_scale = 1 << (weights_prec * (self.precision_multiplicity_in + 1))
            else:
                weights_scale = 1 << weights_prec
            
            weights = weights * weights_scale
            key = f"{self.layer_specification['name']}_{circom_var}"
            
            # Saving the weights to the files
            with open(circom_path, 'a') as circom_file:
                Weights.write_circom_value(key, weights, circom_file)
            with open(rust_path, 'a') as rust_file:
                Weights.write_rust_value(self.layer_specification['name'], key, weights, rust_file, weights_scale)


    def generate_code(self) -> str:
        input = self.get_input()
        input_shape = self.layer_specification['input_shape']

        #choose circom template based on shape        
        if len(input_shape) == 3:
            templ = 'BatchNormThroughChannels'
            width, height, channels = input_shape
            assert width == height, "Only square volumes are supported"
            length = width
            comp_params = [length, channels]
        elif len(input_shape) == 1:
            templ = 'BatchNormVec'
            comp_params = input_shape[:1]

        comp_params = [str(i) for i in comp_params]
        for i in ('multiplier', 'adder'):
            comp_params.append(f"get_{self.layer_specification['name']}_{i}()")

        # batch norm adds 1p to precision beacuse of multiplication
        self.precision_multiplicity_out = self.precision_multiplicity_in + 1
    
        return f'''
    component layer{self.layer_num}Comp = {templ}({','.join(comp_params)});
    layer{self.layer_num}Comp.inp <== {input};
'''