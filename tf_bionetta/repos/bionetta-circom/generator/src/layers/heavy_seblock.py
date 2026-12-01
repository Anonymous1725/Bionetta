"""
Module for the custom SEHeavyBlock class.
"""
from typing import List, Dict

import numpy as np

from src.circom_layer import CircomLayer
from src.weights import Weights
from src.utils import(
    Consts,
    Groth16,
    UltraGroth,
    get_comp_params,
)


class SEHeavyBlock(CircomLayer, Weights):
    """
    Module for the custom SEHeavyBlock saving and interpretation
    """
    
    TYPE_NAME = 'SEHeavyBlock'

    TEMPLATES_PARAMETERS: List[str] = [
        'LENGTH',
        'CHANNELS',
        'HIDDEN_SIZE',
        'FILTER'
    ]
    
    
    def param_names(self) -> Dict[str, str]:
        l = self.layer_specification['length']
        f = self.layer_specification['filter']
        r = l // f
        s = f"{self.layer_specification['name']}/se_light_block"
        num_suffix = lambda i: '' if i == 0 else f'_{i}'
        
        # WARN!!! Order is important!
        return {
            'W1': [f"{s}{num_suffix(i)}/encoder_decoder_layer{num_suffix(i)}/hidden_layer/kernel:0" for i in range(0,r**2)],
            'W2': [f"{s}{num_suffix(i)}/encoder_decoder_layer{num_suffix(i)}/decoder_layer/kernel:0" for i in range(0,r**2)],
            'b1': [f"{s}{num_suffix(i)}/encoder_decoder_layer{num_suffix(i)}/hidden_layer/bias:0" for i in range(0,r**2)],
            'b2': [f"{s}{num_suffix(i)}/encoder_decoder_layer{num_suffix(i)}/decoder_layer/bias:0" for i in range(0,r**2)],
            'multiplier1': [f"batch_normalization_{i//r}_{i%r}_encoder_alpha" for i in range(0,r**2)],
            'adder1': [f"batch_normalization_{i//r}_{i%r}_encoder_beta" for i in range(0,r**2)],
            'multiplier2': [f"batch_normalization_{i//r}_{i%r}_decoder_alpha" for i in range(0,r**2)],
            'adder2': [f"batch_normalization_{i//r}_{i%r}_decoder_beta" for i in range(0,r**2)]
        }


    def write_params(
        self, 
        weights_json, 
        circom_path: str, 
        rust_path: str
    ) -> None:
        l = self.layer_specification['length']
        f = self.layer_specification['filter']
        r = l // f
        
        weights_prec = Weights.get_weights_prec(self.base_precision)
        for circom_var, weights_var in self.param_names().items():
            weights = self.form_arr(weights_var, weights_json, r)
            match circom_var:
                case 'b1':
                    weights_scale = 1 << ((2+self.precision_multiplicity_in) * weights_prec)
                case 'b2':
                    weights_scale = 1 << (2*weights_prec)
                case 'adder1':
                    weights_scale = 1 << ((3+self.precision_multiplicity_in) * weights_prec)
                case 'adder2':
                    weights_scale = 1 << (3*weights_prec)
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

        ar = np.stack(arrays)
        shape = ar.shape
        return ar.reshape((r,r) + shape[1:])


    def generate_code(self) -> str:
        input = self.get_input()

        comp_params = get_comp_params(self.layer_specification, SEHeavyBlock.TEMPLATES_PARAMETERS)
        comp_params += ',p,' + str(self.precision_multiplicity_in) + '*p'

        # Multiplying input with matrix of precision 3
        self.precision_multiplicity_out = self.precision_multiplicity_in + 3

        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            comp_params += ', CHUNK_SIZE'
            for i in self.param_names().keys():
                comp_params += f",get_{self.layer_specification['name']}_{i}()"

            return f"""
    component layer{self.layer_num}Comp = LookupSEHeavyBlock({comp_params});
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
                        code = f"\n\tcomponent layer{self.layer_num}Comp = SEHeavyBlock({comp_params});\n"
                    case 'ReLU':
                        code = f"\n\tcomponent layer{self.layer_num}Comp = SEHeavyBlock({comp_params});\n"
                    case 'ReLU6':
                        code = f"\n\tcomponent layer{self.layer_num}Comp = SEHeavyBlock_ReLU6({comp_params});\n"
                    case 'HardSigmoid':
                        code = f"\n\tcomponent layer{self.layer_num}Comp = SEHeavyBlock_HardSigmoid({comp_params});\n"
                    case 'HardSwish':
                        code = f"\n\tcomponent layer{self.layer_num}Comp = SEHeavyBlock_HardSwish({comp_params});\n"
            else:
                code = f"\n\tcomponent layer{self.layer_num}Comp = SEHeavyBlock_ReLU6({comp_params});\n"

            code += f"\tlayer{self.layer_num}Comp.inp <== {input};\n"
            return code
        
        else:
            Consts.log_error("Unknown proving backend in SEHeavyBlock layer")
            return ""