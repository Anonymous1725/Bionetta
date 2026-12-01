from core.rust_layers import RustLayer
from core.utils import Consts


class Conv2D(RustLayer):
    TYPE_NAME = 'Conv2D'
    
    RUST_CRATE = 'layers::conv2d'
    RUST_STRUCT_NAMES = ['Conv2D']
    RUST_MACRO = ['MacroConv2D']


    def create_alias(self):
        code = f"type {self.layer_alias} = "
        code += f"""MacroConv2D!(
        {self.layer_specification['length_in']},
        {self.layer_specification['channels_in']},
        {self.layer_specification['length_out']},
        {self.layer_specification['channels_out']},
        {self.layer_specification['filter']},
        {self.layer_specification['stride']}
        );""".replace('\n', '').replace(' ', '') + "\n"
        return code


    def initialization(self):
        params = self.input
        weights = f"{self.layer_specification['name']}_weights"
        params += f", &{weights}"

        if self.layer_specification['use_bias']:
            bias = f"{self.layer_specification['name']}_bias"
            params += f", {bias}"
        else:
            params += f", [[0_u64; 4]; {self.layer_specification['channels_out']}]"
        
        code = f"        {self.layer_alias}::process({params}, &mut {self.layer_last_arg});\n"
        
        if not Consts.CALCULATE_CONSTRAINTS:
            return code
        
        code += f'''        let temp = {self.layer_alias}::constraints();
        println!("{self.layer_alias} constraints: {{temp}}");
        constraints += temp;
'''
        return code


    def new_precision_multiplicity(self, prec_mul) -> int:
        return prec_mul + 1


    def get_output_shape(self):
        return [self.layer_specification['length_out'], 
                self.layer_specification['length_out'], 
                self.layer_specification['channels_out']]