"""
Module for the custom EDLightConv2D layer.
"""
from typing import List, Dict

import numpy as np

from src.circom_layer import CircomLayer
from src.weights import Weights
from src.utils import(
    Consts,
    Groth16,
    UltraGroth,
    get_comp_params
)


class EDLightConv2D(CircomLayer, Weights):
    """
    Module for the custom EDLightConv2D layer.
    """
    
    TYPE_NAME = 'EDLightConv2D'

    TEMPLATES_PARAMETERS: List[str] = [
        'LENGTH_IN',
        'CHANNELS_IN',
        'FILTER_IN',
        'FILTER_OUT',
        'HIDDEN_SIZE',
        'CHANNELS_OUT'
    ]
    

    def param_names(self) -> Dict[str, str]:
        l = self.layer_specification['length_in']
        f = self.layer_specification['filter_in']
        r = l // f
        s = f"{self.layer_specification['name']}/encoder_decoder_kernel_"
        
        # NOTE: Order is important and uses it further for the cycle
        return {
            'W1': [f"{s}{i // r}_{i % r}/hidden_layer/kernel:0" for i in range(0,r**2)],
            'W2': [f"{s}{i // r}_{i % r}/decoder_layer/kernel:0" for i in range(0,r**2)],
            'b1': [f"{s}{i // r}_{i % r}/hidden_layer/bias:0" for i in range(0,r**2)],
            'b2': [f"{s}{i // r}_{i % r}/decoder_layer/bias:0" for i in range(0,r**2)],
            'multiplier1': [f"batch_normalization_{i // r}_{i % r}_encoder_alpha" for i in range(0,r**2)],
            'adder1': [f"batch_normalization_{i // r}_{i % r}_encoder_beta" for i in range(0,r**2)],
            'multiplier2': [f"batch_normalization_{i // r}_{i % r}_decoder_alpha" for i in range(0,r**2)],
            'adder2': [f"batch_normalization_{i // r}_{i % r}_decoder_beta" for i in range(0,r**2)]
        }


    def write_params(self, weights_json, circom_path: str, rust_path: str) -> None:
        l = self.layer_specification['length_in']
        f = self.layer_specification['filter_in']
        r = l // f
        
        weights_prec = Weights.get_weights_prec(self.base_precision)
        for circom_var, weights_var in self.param_names().items():
            weights = self.form_arr(weights_var, weights_json, r)
            match circom_var:
                case 'b1':
                    weights_scale = 1 << ((1 + self.precision_multiplicity_in) * weights_prec)
                case 'b2':
                    weights_scale = 1 << (2 * weights_prec)
                case 'adder1':
                    weights_scale = 1 << ((2 + self.precision_multiplicity_in) * weights_prec)
                case 'adder2':
                    weights_scale = 1 << (3 * weights_prec)
                case _:
                    weights_scale = 1 << weights_prec
                    
            weights = weights * weights_scale
            key = f"{self.layer_specification['name']}_{circom_var}"

            with open(circom_path, 'a') as circom_file:
                Weights.write_circom_value(key, weights, circom_file)
            with open(rust_path, 'a') as rust_file:
                Weights.write_rust_value(self.layer_specification['name'], key, weights, rust_file, weights_scale)


    def form_arr(self, param_names: list, weights_json, r: int) -> np.array: 
        arrays = []
        for param in param_names:
            arrays.append(np.array(weights_json[param]).transpose())
        return np.reshape(arrays,(r,r) + arrays[0].shape)
    
    
    def generate_code(self) -> str:
        input = self.get_input()

        comp_params = get_comp_params(self.layer_specification, EDLightConv2D.TEMPLATES_PARAMETERS)
        comp_params += ',p,' + str(self.precision_multiplicity_in) + '*p'

        # Constant because of ReLU inside
        self.precision_multiplicity_out = 3

        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            comp_params += ', CHUNK_SIZE'
            for i in self.param_names().keys():
                comp_params += f",get_{self.layer_specification['name']}_{i}()"

            return f"""
    component layer{self.layer_num}Comp = LookupEDLightConv2D({comp_params});
    layer{self.layer_num}Comp.inp <== {input};
"""
    
        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            if 'activation' in self.layer_specification and self.layer_specification['activation']['name'] == 'LeakyReLU':
                comp_params += ',' + str(abs(self.layer_specification['activation']['shift']))
            elif 'activation' in self.layer_specification and self.layer_specification['activation']['name'] == 'ReLU':
                comp_params += f',{Consts.FIELD_BITS}'
            elif 'activation' not in self.layer_specification:  
                comp_params += f',{Consts.FIELD_BITS}'

            for i in self.param_names().keys():
                comp_params += f",get_{self.layer_specification['name']}_{i}()"

            if 'activation' in self.layer_specification:
                match self.layer_specification['activation']['name']:
                    case 'LeakyReLU':
                        code = f"\n\tcomponent layer{self.layer_num}Comp = EDLightConv2D({comp_params});\n"
                    case 'ReLU':
                        code = f"\n\tcomponent layer{self.layer_num}Comp = EDLightConv2D({comp_params});\n"
                    case 'ReLU6':
                        code = f"\n\tcomponent layer{self.layer_num}Comp = EDLightConv2D_ReLU6({comp_params});\n"
                    case 'HardSigmoid':
                        code = f"\n\tcomponent layer{self.layer_num}Comp = EDLightConv2D_HardSigmoid({comp_params});\n"
                    case 'HardSwish':
                        code = f"\n\tcomponent layer{self.layer_num}Comp = EDLightConv2D_HardSwish({comp_params});\n"
            else:
                code = f"\n\tcomponent layer{self.layer_num}Comp = EDLightConv2D({comp_params});\n"

            
            code += f"\tlayer{self.layer_num}Comp.inp <== {input};\n"
            return code

        else:
            Consts.log_error("Unknown proving backend in EDLightConv2D layer")
            return ""
