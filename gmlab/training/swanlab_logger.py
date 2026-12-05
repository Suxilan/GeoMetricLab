"""SwanLab SDK binding to the pytorch_lightning Logger namespace in use."""

from argparse import Namespace
from pathlib import Path

from pytorch_lightning.loggers.logger import Logger, rank_zero_experiment
from pytorch_lightning.utilities.rank_zero import rank_zero_only


class SwanLabSDKLogger(Logger):
    """Keep SwanLab logging when its integration uses another Lightning namespace.

    This is an SDK adapter, never a CSV fallback or framework-module alias.
    Experiment creation stays lazy and rank-zero-only; runtime.fit owns successful
    run closure across fit/validate/test. All options are forwarded to swanlab.init.
    """

    def __init__(self, *, save_dir=".", **options):
        super().__init__()
        self._save_dir = str(Path(save_dir)) if save_dir is not None else None
        self.options = dict(options)
        self._experiment = None

    @property
    def name(self):
        return "swanlab-integration-pytorch-lightning"

    @property
    def version(self):
        return None if self._experiment is None else self._experiment.id

    @property
    def save_dir(self):
        return self._save_dir

    @property
    def log_dir(self):
        return self._save_dir

    @property
    @rank_zero_experiment
    def experiment(self):
        if self._experiment is None:
            import swanlab

            self._experiment = swanlab.init(**self.options)
            self._experiment.config.update({"FRAMEWORK": "pytorch_lightning"})
        return self._experiment

    @rank_zero_only
    def log_hyperparams(self, params):
        values = vars(params) if isinstance(params, Namespace) else dict(params)
        self.experiment.config.update(values)

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        self.experiment.log(dict(metrics), step=step)

    @rank_zero_only
    def log_image(self, key, images, step=None, **kwargs):
        import swanlab

        values = []
        for index, image in enumerate(images):
            options = {
                name: value[index] if isinstance(value, (list, tuple)) else value
                for name, value in kwargs.items()
            }
            values.append(swanlab.Image(image, **options))
        self.log_metrics({key: values}, step=step)

    def save(self):
        pass

    @rank_zero_only
    def finalize(self, status):
        # The public runtime borrows this logger and closes its owned run once.
        # Direct Trainer use retains native failure-finalization behavior.
        if status is not None and status != "success" and self._experiment is not None:
            import swanlab

            if swanlab.get_run() is self._experiment:
                swanlab.finish(state="crashed", error=str(status))
