"""
A package for logging-related utilities.
"""
import logging

from rich.logging import RichHandler
from rich.console import Console

from core.logging.verbose import VerboseMode


def create_logger(mode: VerboseMode = VerboseMode.INFO) -> logging.Logger:
    """
    Configures the logging, and returns the logger instance

    ### Args:
    - level (str, optional): Logging level. Defaults to 'INFO'.

    ### Returns:
        logging.Logger: Instance of the logger
    """
    
    logging.basicConfig(
        level=mode.log_level(), format="%(message)s", datefmt="[%X]", handlers=[RichHandler()]
    )
    
    return logging.getLogger("rich")


def print_success_message(msg: str) -> None:
    """
    Prints the success message in green color
    """
    
    console = Console()
    console.print(f"[bold green]{msg}[/bold green] :tada:")


class MaybeLogger:
    """
    Wraps any nullable object and calls its methods if inner object is not null.
    """
    
    def __init__(self, logger: logging.Logger | None) -> None:
        self._logger = logger
        

    def __getattr__(self, name):
        if self._logger is None:
            return lambda *args, **kwargs: None
        
        return getattr(self._logger, name)
    

    def __repr__(self):
        return f"Maybe({self._logger})"