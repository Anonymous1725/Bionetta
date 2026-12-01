"""
Package implementing the Conv2D layer for the generator.
"""
from typing import List, Dict

import numpy as np

from src.circom_layer import CircomLayer
from src.weights import Weights
from src.utils import(
    get_comp_params,
    Consts,
    UltraGroth,
    Groth16
)


class Conv2D(CircomLayer, Weights):
    TYPE_NAME: str = 'Conv2D'
    TEMPLATES_PARAMETERS: List[str] = [
        'LENGTH_IN', 
        'CHANNELS_IN', 
        'LENGTH_OUT', 
        'CHANNELS_OUT', 
        'FILTER', 
        'STRIDE'
    ]
    
    
    def param_names(self) -> Dict[str, str]:
        res =  {
            'weights': f"{self.layer_specification['name']}/kernel:0"
        }

        if self.layer_specification['use_bias']:
            res['bias'] = f"{self.layer_specification['name']}/bias:0"

        return res


    def write_params(self, weights_json, circom_path: str, rust_path: str) -> None:
        for circom_var, weights_var in self.param_names().items():
            arr = np.array(weights_json[weights_var])
            
            weights_prec = Weights.get_weights_prec(self.base_precision)
            if circom_var == 'bias':
                weights_scale = 1 << (weights_prec * (self.precision_multiplicity_in + 1))
            else:
                weights_scale = 1 << weights_prec

            arr = arr * weights_scale
            key = f"{self.layer_specification['name']}_{circom_var}"

            with open(circom_path, 'a') as circom_file:
                Weights.write_circom_value(key, arr, circom_file)
            with open(rust_path, 'a') as rust_file:
                Weights.write_rust_value(self.layer_specification['name'], key, arr, rust_file, weights_scale)


    def generate_code(self) -> str:
        input = self.get_input().split('/')[0]
        for num, layer_spec in enumerate(Consts.LAYER_SPECS, start=1):
            if layer_spec['name'] == input:
                input = f"layer{num}Comp.out"
                break

        comp_params = get_comp_params(self.layer_specification, Conv2D.TEMPLATES_PARAMETERS)

        for circom_var in self.param_names().keys():
            comp_params += f",get_{self.layer_specification['name']}_{circom_var}()"

        if self.layer_specification['use_bias']:
            layer_name = "Conv2DSBias"
        else:
            layer_name = "Conv2D"

        # Plus p because of multiplication
        self.precision_multiplicity_out = self.precision_multiplicity_in + 1

        code = f"\n\tcomponent layer{self.layer_num}Comp = {layer_name}({comp_params});\n"
        code += f"\tlayer{self.layer_num}Comp.inp <== {input};\n"
        return code
    

    def get_output_shape(self) :
        return [self.layer_specification['length_out'], 
                self.layer_specification['length_out'], 
                self.layer_specification['channels_out']]