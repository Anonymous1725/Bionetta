import sys

from core.rust_layers import RustLayer


class Dense(RustLayer):
    TYPE_NAME = 'Dense'
    
    RUST_CRATE = 'layers::dense'
    RUST_STRUCT_NAMES = ['Dense', 'Flatten']
    RUST_MACRO = ['MacroFlatten']


    def create_alias(self):
        neurons = self.layer_specification['input_neurons']

        code = f"type {self.layer_alias} = "
        if len(neurons) == 1:
            code += f"Dense<{neurons[0]},{self.layer_specification['output_neurons']}>"
        
        elif len(neurons) == 3:
            width, height, channels = neurons
            code += f"""MacroFlatten!(
        {width},
        {height},
        {channels},
        {self.layer_specification['output_neurons']}
        )""".replace('\n', '').replace(' ', '')
        
        else:
            print('Incorrect input neurons for declaration in Dense, expect 1 or 3, actual', neurons)
            sys.exit(1)
        
        code += ";\n"
        return code


    def initialization(self):
        name = self.layer_specification['name']
        if len(self.layer_specification['input_neurons']) == 1:
            return f"""        {self.layer_alias}::process(
            {self.input},
            &{name}_W,
            &{name}_b,
            &mut {self.layer_last_arg}
        );\n"""

        else:
            return f"""        {self.layer_alias}::process(
            {self.input},
            &{name}_W,
            &{name}_b,
            &mut {self.layer_last_arg}
        );\n"""


    def new_precision_multiplicity(self, prec_mul) -> int:
        return prec_mul + 1
    

    def get_output_shape(self):
        return [self.layer_specification['output_neurons']]
