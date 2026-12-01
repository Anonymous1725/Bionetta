from core.rust_layers import RustLayer
from core.utils import Consts
from core.utils.backend_enums import(
    Groth16,
    UltraGroth
)


class LeakyReLU(RustLayer):
    TYPE_NAME = 'LeakyReLU'


    def create_alias(self) -> str:
        inputs = str(list(self.layer_specification['input_shape'])).replace(" ", "")
        shift = self.layer_specification['shift']

        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            code = f'type {self.layer_alias} = ActivationBlock!("LookupReLU",{inputs},P,{Consts.LAYERS_MULTIPLICITY[self.layer_num-1][-1]},CHUNK_SIZE);\n'
        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            code = f'type {self.layer_alias} = ActivationBlock!("LeakyReLU",{inputs},P,{Consts.LAYERS_MULTIPLICITY[self.layer_num-1][-1]},{shift});\n'
        else:
            code = ""
        return code
    

    def declaration(self):
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            return "    #[chunk_extractor]\n" + super().declaration()

        return super().declaration()


    def initialization(self):
        rust_code = f"        {self.layer_alias}::process({self.input}, &mut {self.layer_last_arg});\n"

        if Consts.CALCULATE_CONSTRAINTS:
            rust_code += f'''        let temp = {self.layer_alias}::constraints();
        println!("{self.layer_alias} constraints: {{temp}}");
        constraints += temp;
'''
        return rust_code


    def new_precision_multiplicity(self, _) -> int:
        return 1