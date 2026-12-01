import sys

from core.rust_layers import RustLayer


class BatchNormalization(RustLayer):
    TYPE_NAME = 'BatchNormalization'
    
    RUST_CRATE = 'layers::batch_norms'
    RUST_STRUCT_NAMES = ['BatchNormVec', 'BatchNormThroughChannels']


    def create_alias(self):
        input_shape = self.layer_specification['input_shape']
        code = f"type {self.layer_alias} = "

        if len(input_shape) == 1:
            code += f"{BatchNormalization.RUST_STRUCT_NAMES[0]}<{input_shape[0]}>"
        elif len(input_shape) == 3:
            length, _, channels = input_shape
            code += f"{BatchNormalization.RUST_STRUCT_NAMES[1]}<{length}, {channels}>"
        else:
            print('Incorrect input shape for declaration in BatchNormalization, expect 1 or 3, actual', self.layer_specification['input_shape'])
            sys.exit(1)
        
        code += ";\n"
        return code


    def initialization(self):
        return f'''        {self.layer_alias}::process(
            {self.input},
            &{self.layer_specification['name']}_multiplier,
            &{self.layer_specification['name']}_adder,
            &mut {self.layer_last_arg}
        );\n'''


    def new_precision_multiplicity(self, prec_mul) -> int:
        return prec_mul + 1
