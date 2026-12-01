from abc import ABC, abstractmethod
from typing import Dict
from pathlib import Path

import numpy as np

from src.utils import(
    Consts,
    Groth16,
    UltraGroth
)


class Weights(ABC):

    @staticmethod
    def get_weights_prec(prec) -> int:
        if isinstance(Consts.PROVING_BACKEND, Groth16):
            return prec
        elif isinstance(Consts.PROVING_BACKEND, UltraGroth):
            return prec * Consts.PROVING_BACKEND.limb_size
        else:
            Consts.LOGGER.log_error(f"Unknown proving backend: {Consts.PROVING_BACKEND}")
            return prec

        
    @abstractmethod
    def write_params(self, weights_json, circom_path: Path, rust_path: Path) -> None:
        pass


    @abstractmethod
    def param_names(self) -> Dict[str, str]:
        """
        Function that returns the dictionary, being the mapping
        
        `circom_parameter_name -> weights_json_parameter_name`
        """
        pass


    @staticmethod
    def write_circom_value(key, val: np.array, file) -> None:
        if len(val.shape) < 1 or len(val.shape) > 4:
            Consts.LOGGER.error("Invalid dimensions inside write_circom_value function.")
            return

        code = f"function get_{key}()" '{'+ f"\n\tvar {key}"
        for i in val.shape:
            code += f'[{i}]'
        code += ';\n'

        # Closure
        def circomify(val) -> str:
            if type(val) != list:
                return hex(int(val))
            return f"[{','.join([circomify(i) for i in val])}]"

        file.write(code)
        file.write(f"\t{key} = ")
        file.write(circomify(val.tolist()))
        file.write(f';\n\treturn {key};\n'+ '}\n\n')


    @staticmethod
    def write_rust_value(layer_name, key, val, file, weights_scale) -> None:
        if len(val.shape) < 1 or len(val.shape) > 4:
            Consts.LOGGER.error("Invalid dimensions inside write_circom_value function.")
            return

        if weights_scale >= (1 << 250):
            Consts.LOGGER.error(f"SOMETHING IS VERY VERY WRONG WITH LAYER {layer_name} WEIGHTS_SCALE AND PRECISION, PLEASE CHECK IT")
            return
        
        rust_type = '[u64; 4]'
        
        # Convert the value to a two-complement system representation of the four limbs
        def write_limbs(x: float) -> str:

            val = int(x)
            val = val % (1 << 256)
            limbs = [(val >> (64 * i)) & 0xFFFFFFFFFFFFFFFF for i in range(4)]

            return f'[{limbs[0]},{limbs[1]},{limbs[2]},{limbs[3]}]'

        code = f'pub static {key}:' + '['*len(val.shape) + rust_type
        j = True
        for i in reversed(val.shape):
            if j:
                code += f'; {i}]'
                j = False
            else:  
                code += f'; {i}]'
        code += ' =\n\t'

        # Closure
        def rustify(val, f) -> str:
            if type(val) != list:
                return f(val)
            return f"[{','.join([rustify(i, f) for i in val])}]"

        file.write(code)
        file.write(rustify(val.tolist(), write_limbs))
        file.write(f';\n\n')
