import sys
from abc import ABC, abstractmethod
from typing import List, Dict, Any

from core.utils import Consts


class RustLayer(ABC):
    # Name in json file
    TYPE_NAME: str = None

    RUST_CRATE: str = None
    RUST_STRUCT_NAMES: List[str] = None
    RUST_MACRO: List[str] = None


    def __init__(
        self,
        layer_num: int,
        layer_specification: Dict[str, Any],
    ):
        self.layer_specification = layer_specification
        self.layer_num = layer_num

        if 'post_activation' in self.layer_specification:
            self.layer_name = f"layer{self.layer_num}Activationless"
            self.layer_alias = f"Layer{self.layer_num}AliasActivationless"
        else:
            self.layer_name = f"layer{self.layer_num}Comp"
            self.layer_alias = f"Layer{self.layer_num}Alias"
        self.layer_last_arg = f"layer.{self.layer_name}"

        if self.layer_specification['input'] == 'this':
            self.input = f"layer.layer{self.layer_num}Activationless.out, &mut layer.layer{self.layer_num}Comp"
        elif self.layer_num == 1:
            self.input = 'inp.image.into()'
        elif self.layer_specification['input'] == 'prev':
            self.input = f"layer.layer{self.layer_num-1}Comp.out"
        elif len(list(self.layer_specification['input'])) == 2:  # Here only TensorAdd layer (for now)
            if hasattr(Consts, "LAYERS_MULTIPLICITY"):
                self.precision = []
                for ind in layer_specification['input']:
                    self.precision.append(int("".join(c for c in Consts.LAYERS_MULTIPLICITY[ind][-1] if c.isdigit())))

            self.input = [f"layer.layer{ind}Comp.out" for ind in layer_specification['input']]

        elif self.layer_specification['type'] == "Conv2D":
            input = self.layer_specification['input'].split('/')[0]
            for num, layer_spec in enumerate(Consts.LAYERS_SPECIFICATIONS, start=1):
                if layer_spec['name'] == input:
                    self.input = f"layer.layer{num}Comp.out"
                    break
        else:
            print(f"Unknown input param in {layer_specification['type']}", layer_specification['input'])
            sys.exit(1)


    @abstractmethod
    def create_alias(self) -> str:
        pass


    def declaration(self) -> str:
        return f"    pub {self.layer_name}: {self.layer_alias},\n"


    @abstractmethod
    def initialization(self) -> str:
        pass


    @abstractmethod
    def new_precision_multiplicity(self, prec_mul) -> int:
        pass


    @staticmethod
    def create_layer(
        layer_num: int,
        layer_specification: Dict[str, Any],
    ) -> "RustLayer":
        
        layer_class = Consts.get_layer_class_by_type(layer_specification['type'])
        
        return layer_class(
            layer_num=layer_num,
            layer_specification=layer_specification,
        )
