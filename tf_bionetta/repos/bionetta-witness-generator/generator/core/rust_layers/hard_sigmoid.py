from core.rust_layers import RustLayer
from core.utils import Consts


# TODO: Maybe need to delete
class HardSigmoid(RustLayer):
    TYPE_NAME = 'HardSigmoid'


    def create_alias(self):
        code = f"type {self.layer_alias} = "
        code += f'''ActivationBlock!("{HardSigmoid.TYPE_NAME}",
        [{self.layer_specification['input_shape'][0]}],
        P,
        {Consts.LAYERS_MULTIPLICITY[self.layer_num-1][-1]}
        );'''.replace('\n', '').replace(' ', '') + "\n"
        return code


    def initialization(self):
        return f"        {self.layer_alias}::process({self.input}, &mut {self.layer_last_arg});\n"


    def new_precision_multiplicity(self, _) -> int:
        return 1
