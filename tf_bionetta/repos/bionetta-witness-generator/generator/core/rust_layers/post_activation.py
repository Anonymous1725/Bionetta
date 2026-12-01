from core.rust_layers import RustLayer, ReLU, LeakyReLU
from core.utils import Consts
from core.utils.backend_enums import UltraGroth


class PostActivation(RustLayer):
    TYPE_NAME = 'PostActivation'


    def create_alias(self, shape):
        comp_params = shape.copy()
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):

            # TODO: Implement later
            if self.layer_specification['name'] != 'ReLU':
                raise ValueError(f"Activation {self.layer_specification['name']} is not supported for Ultragroth")

            comp_params = shape
            comp_params = [str(i) for i in comp_params]
            code = f"type {self.layer_alias} = "
            code += f"""ActivationBlock!(
            "Lookup{self.layer_specification['name']}",
            [{','.join(comp_params)}],
            P,
            {Consts.LAYERS_MULTIPLICITY[self.layer_num][0]},
            CHUNK_SIZE);""".replace('\n', '').replace(' ', '') + "\n"
            return code
        
        # Make an analogy to the Circom code. The ReLU function is equivalent to the LeakyReLU function with a maximum shift of 254 bits.
        if self.layer_specification['name'] == ReLU.TYPE_NAME:
            self.layer_specification['name'] = LeakyReLU.TYPE_NAME
            self.layer_specification['shift'] = "FIELD_BITS"

        code = f"type {self.layer_alias} = "
        comp_params = [str(i) for i in comp_params]
        code += f"""ActivationBlock!(
        "{self.layer_specification['name']}",
        [{','.join(comp_params)}],
        P,
        {Consts.LAYERS_MULTIPLICITY[self.layer_num][0]}""".replace('\n', '').replace(' ', '')

        if 'shift' in self.layer_specification.keys() :
            code += f",{self.layer_specification['shift']}"
        return code + ");\n"


    def declaration(self):
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            return "    #[chunk_extractor]\n" + super().declaration()

        return super().declaration()


    def initialization(self):
        # &mut {self.layer_last_arg}
        return f"        {self.layer_alias}::process({self.input});\n"


    def new_precision_multiplicity(self, _) -> int:
        return 1