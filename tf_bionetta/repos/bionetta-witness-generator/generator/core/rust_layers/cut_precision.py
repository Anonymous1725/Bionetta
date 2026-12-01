from core.rust_layers import RustLayer
from core.utils import Consts


# TODO recode later
class CutPrecision(RustLayer):
    TYPE_NAME = 'CutPrecision'
    
    RUST_CRATE = 'float::float'
    RUST_STRUCT_NAMES = ['FloatVectorCutPrecision']
    RUST_MACRO = ['MacroFloatVectorLookupCutPrecision']


    def create_alias(self):
        return f"type {self.layer_alias} = {CutPrecision.RUST_STRUCT_NAMES[0]}<P,{Consts.LAYERS_MULTIPLICITY[self.layer_num-1][-1]}>;\n"


    def initialization(self):
        # [1:] here is delete of dereferencing *
        return f"        {self.layer_alias}::process({self.input[1:]}[0], &mut {self.layer_last_arg});\n"


    def new_precision_multiplicity(self, _) -> int:
        return 1
