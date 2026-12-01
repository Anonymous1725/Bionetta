"""
Enum for Backends used for compilation and proving
"""

class Groth16:
    """
    Represents the GROTH16 backend. Acts like a singleton.
    """

    NAME = "GROTH16"


    def __init__(
        self,
        precision: int,
    ) -> None:
        """
        Initializes the Groth16 backend with a specified precision.
        """

        if not isinstance(precision, int) or precision <= 0:
            raise ValueError("Precision must be a positive integer.")

        self.precision = precision


    @property
    def name(self) -> str:
        return Groth16.NAME


    def __repr__(self) -> str:
        return "<ProvingBackend.GROTH16>"


class UltraGroth:
    """
    Represents the ULTRAGROTH backend with a configurable limb_size.
    """

    NAME = "ULTRAGROTH"


    def __init__(
        self,
        limb_size: int,
        precision_multiplicity: int,
    ) -> None:
        """
        Initializes the UltraGroth backend with a specified limb size.
        
        Args:
            limb_size (int): The size of the limbs used in the ULTRAGROTH backend.
            precision_multiplicity (int): The degree of precision to be used by default for arithmetization of the tensors.
        """
        
        if not isinstance(limb_size, int) or limb_size <= 0:
            raise ValueError("limb_size must be a positive integer.")
        
        if not isinstance(precision_multiplicity, int) or precision_multiplicity <= 0:
            raise ValueError("precision_multiplicity must be a positive integer.")
        
        self.limb_size = limb_size
        self.precision_multiplicity = precision_multiplicity


    @property
    def name(self) -> str:
        return UltraGroth.NAME


    def __repr__(self) -> str:
        return f"<ProvingBackend.ULTRAGROTH(limb_size={self.limb_size})>"


class ProvingBackend:
    """
    Factory class that provides access to proving backend configurations.
    """

    NAME = ""
    
    GROTH16 = Groth16
    ULTRAGROTH = UltraGroth


    def __init__(self):
        raise TypeError("ProvingBackend cannot be instantiated. Use its members directly.")


    # NOTE: We need this method because we can't identify the class type from another Python module.
    @staticmethod
    def create(proving_backend):
        match proving_backend.NAME:
            case Groth16.NAME:
                return ProvingBackend.GROTH16(proving_backend.precision)
            case UltraGroth.NAME:
                return ProvingBackend.ULTRAGROTH(proving_backend.limb_size, proving_backend.precision_multiplicity)
            case _:
                raise ValueError("Unknown ProvingBackend, when creating a new")
