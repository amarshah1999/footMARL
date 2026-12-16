"""The web API, SkillCorner loader and demo around the footmarl framework."""

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Log footmarl and DataBallPy's annealer to stderr."""
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")
    annealer_log = logging.getLogger("databallpy.optimization.simulated_annealing")
    annealer_log.setLevel(level)
    annealer_log.propagate = True
