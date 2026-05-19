from .hubertECG import HubertECG
from ...utils.lora import replace_linear_with_lora

class HubertECGLora(HubertECG):
    """
    HuBERT ECG Classification Model with LoRA adaptation for multi-class classification tasks.
    """

    def __init__(
        self,
        # HubertECG parameters
        size: str,
        num_features: int,
        num_classes: int,
        lr: float,
        # LoRA parameters
        r: int = 4,
        alpha: float = 1.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        """
        Initializes the HuBERT ECG Classification Model with LoRA adaptation.

        Args:
            size (str): Model size, one of ["small", "base", "large"].
            num_features (int): Number of input features.
            num_classes (int): Number of classes.
            lr (float): Learning rate.
            r (int): Rank of the low-rank approximation for LoRA.
            alpha (float): Scaling factor for the LoRA output.
            dropout (float): Dropout rate applied to the input.
        """
        super().__init__(size=size, num_features=num_features, num_classes=num_classes, lr=lr, **kwargs)
        self.core_model = replace_linear_with_lora(
            self.core_model, r=r, alpha=alpha, dropout=dropout
        )
        