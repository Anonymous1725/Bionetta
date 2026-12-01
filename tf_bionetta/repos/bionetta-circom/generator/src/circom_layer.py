"""
This is an abstract class that is responsible for the common logic for all layers 
in constructor
"""
from __future__ import annotations

from typing import Dict, Any

from src.layers import *
from src.utils import(
    Consts,
    Groth16,
    UltraGroth,
)


class CircomLayer:
    """
    Abstract class which every layer must implement
    """

    def __init__(
        self, 
        layer_specification: Dict[str, Any], 
        layer_num: int,
        precision_multiplicity_in: int, 
        base_precision: int,
    ) -> None:
        """
        Initializes the layer with the given parameters

        Args:
            layer_dictionary: Dict[str, Any] - dictionary with layer parameters
            layer_id: int - identifier of the layer
            precision_multiplicity_in: int - precision multiplicity of the input data
            base_precision: int - base precision for the layer
        """

        self.layer_specification = layer_specification

        # Convert input shape to list to avoid concatenation errors
        if 'input_shape' in self.layer_specification and not isinstance(self.layer_specification['input_shape'], int):
            self.layer_specification['input_shape'] = list(self.layer_specification['input_shape'])

        self.layer_num = layer_num
        self.precision_multiplicity_in = self.precision_multiplicity_out = precision_multiplicity_in
        self.base_precision = base_precision
        self.name = layer_specification['name']


    def print_precision(self) -> None:
        """
        Prints the precision of the given layer
        """

        if isinstance(Consts.PROVING_BACKEND, Groth16):
            precision_input = self.precision_multiplicity_in * self.base_precision
            precision_output = self.precision_multiplicity_out * self.base_precision
        elif isinstance(Consts.PROVING_BACKEND, UltraGroth):
            precision_input = self.precision_multiplicity_in * Consts.PROVING_BACKEND.limb_size
            precision_output = self.precision_multiplicity_out * Consts.PROVING_BACKEND.limb_size
        else:
            Consts.log_error("Unknown proving backend")
            return

        Consts.LOGGER.info(f'Layer {self.layer_num} ({self.name}) input precision: [bold]{precision_input}[/bold] bits')
        Consts.LOGGER.info(f'Layer {self.layer_num} ({self.name}) output precision: [bold]{precision_output}[/bold] bits')


    def generate_code(self) -> str:
        """
        Based on the parameters specified, generates the code for the layer
        """

        pass


    def out_shape(self):
        return 0


    def get_input(self) -> str:
        """
        Returns the name of the input to the layer
        """
        
        if self.layer_num == 1:
            return 'image'
        
        # By default, just take what previous layer outputs
        if 'input' not in self.layer_specification or self.layer_specification['input'] == 'prev':
            return f'layer{self.layer_num-1}Comp.out'
        
        return self.layer_specification['input']
