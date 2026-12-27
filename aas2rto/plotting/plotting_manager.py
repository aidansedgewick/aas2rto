import warnings
from dataclasses import dataclass
from enum import Enum
from functools import partial
from logging import getLogger
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import tqdm

from astropy.time import Time

from astroplan import Observer

from aas2rto.observatory.observatory_manager import ObservatoryManager
from aas2rto.path_manager import PathManager
from aas2rto.plotting.default_plotter import plot_default_lightcurve
from aas2rto.plotting.rank_hist_plotter import plot_rank_histories
from aas2rto.plotting.visibility_plotter import plot_visibility
from aas2rto.target import Target
from aas2rto.target_lookup import TargetLookup
from aas2rto.utils.files import calc_file_age
from aas2rto.utils.config import merge_config
from aas2rto.utils.common import get_observatory_name
from aas2rto.utils.process_pools import create_process_pool

logger = getLogger(__name__.split(".")[-1])


class PlottingStatus(str, Enum):
    PLOTTED = "plotted"
    RETURNED_NONE = "returned_none"
    FAILED = "failed"


@dataclass
class PlottingJob:
    target: Target
    fig_path: Path


@dataclass
class PlottingResult:
    target_id: str
    fig_path: Path
    status: PlottingStatus
    reason: str = ""


def plot_and_save_target_figure(
    plotting_function: Callable, plotting_job: PlottingJob, t_ref: Time = None
) -> PlottingResult:
    """
    Make and save one figure. Module-level so Pool workers can import it.
    Never raises: failures come back as PlottingStatus.FAILED with a reason.
    """
    target_id = plotting_job.target.target_id
    fig_path = plotting_job.fig_path
    try:
        fig = plotting_function(plotting_job.target, t_ref=t_ref)
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        return PlottingResult(target_id, fig_path, PlottingStatus.FAILED, reason)

    if fig is None:
        return PlottingResult(target_id, fig_path, PlottingStatus.RETURNED_NONE)

    try:
        fig.savefig(fig_path)
    except Exception as e:
        reason = f"savefig: {type(e).__name__}: {e}"
        return PlottingResult(target_id, fig_path, PlottingStatus.FAILED, reason)
    finally:
        plt.close(fig)
    return PlottingResult(target_id, fig_path, PlottingStatus.PLOTTED)


class VisibilityPlottingFunction:
    """
    plot_visibility for one site, as a `func(target, t_ref=)` callable like the
    other plotting functions. A class (not a closure) so that it pickles.
    """

    def __init__(self, observatory: Observer, obs_name: str):
        self.observatory = observatory
        self.obs_name = obs_name
        self.__name__ = f"visibility_{obs_name}"

    def __call__(self, target: Target, t_ref: Time = None):
        ephem_info = target.ephem_info.get(self.obs_name, None)
        return plot_visibility(
            self.observatory, target, t_ref=t_ref, ephem_info=ephem_info
        )


class PlottingManager:

    default_config = {
        "plotting_interval": 0.25,
        "lazy_plotting": True,
        "minimum_rank": 20,
        "rank_lookback": 7.0,
        "max_file_upload": 100,
        "nworkers": 1,
    }

    def __init__(
        self,
        plotting_config: dict,
        target_lookup: TargetLookup,
        path_manager: PathManager,
        observatory_manager: ObservatoryManager,
    ):
        self.config = merge_config(
            self.default_config, plotting_config, name="plotting_manager"
        )

        self.target_lookup = target_lookup
        self.path_manager = path_manager
        self.observatory_manager = observatory_manager

        nworkers = self.config["nworkers"]
        if not isinstance(nworkers, int) or nworkers < 1:
            msg = f"plotting_manager 'nworkers' must be integer >= 1, not {nworkers!r}"
            raise ValueError(msg)

    def plot_and_save_target_figures(
        self,
        plotting_function: Callable,
        plotting_jobs: list[PlottingJob],
        t_ref: Time = None,
    ) -> list[PlottingResult]:
        """
        Make and save one figure per job: serially if nworkers == 1, else in a
        process pool. Returns one PlottingResult per job (in any order).

        The callers decide which targets to plot (lazy plotting) and record the
        results on the targets afterwards; this method only does the plotting.
        With a pool, workers get *copies* of the targets, so any change the
        plotting function makes to a target is not seen here.
        """
        # Nothing to plot (eg. lazy plotting skipped every target):
        # don't start a pool for nothing.
        if len(plotting_jobs) == 0:
            return []

        # plot_and_save_target_figure(func, job, t_ref) handles one target.
        # func and t_ref are the same for every job, so fix them with partial:
        # frozen_plot_and_save(job) == plot_and_save_target_figure(func, job, t_ref=t_ref).
        # pool.imap_unordered passes exactly one argument (the job), so this is needed.
        frozen_plot_and_save = partial(
            plot_and_save_target_figure, plotting_function, t_ref=t_ref
        )

        nworkers = self.config["nworkers"]
        if nworkers == 1:
            # Serial, in this process: same as the old per-target loop.
            return [
                frozen_plot_and_save(job)
                for job in tqdm.tqdm(plotting_jobs, total=len(plotting_jobs))
            ]

        logger.info(f"plot {len(plotting_jobs)} with {nworkers} Pool workers")

        # How many jobs a worker takes at a time: ~4 batches per worker.
        # Smaller = more round trips; larger = one worker may be left with a big
        # batch at the end while the others sit idle. eg. 400 jobs, 4 workers -> 25.
        chunksize = max(1, len(plotting_jobs) // (4 * nworkers))

        # `with` shuts the worker processes down at the end, even on an exception.
        with create_process_pool(nworkers) as pool:
            # Each job (Target, path, and the plotting function) is pickled, sent to
            # a worker, and run there. Results come back as they finish, not in list
            # order: fine, as each PlottingResult carries its own target_id.
            iterator = pool.imap_unordered(
                frozen_plot_and_save, plotting_jobs, chunksize=chunksize
            )
            # Collect inside the `with`: the pool closes when the block ends.
            # tqdm ticks as each result arrives.
            return list(tqdm.tqdm(iterator, total=len(plotting_jobs)))

    def log_failed_plots(self, results: list[PlottingResult], plot_name: str):
        failed = [r for r in results if r.status == PlottingStatus.FAILED]
        for result in failed[:3]:
            msg = f"{plot_name} {result.target_id}: {result.reason}"
            logger.error(msg)
            warnings.warn(UserWarning(msg))
        if len(failed) > 0:
            logger.error(f"{plot_name}: {len(failed)} failed to plot!")

    def plot_all_target_lightcurves(
        self,
        plotting_function: Callable = None,
        lazy_plotting: bool = None,
        plotting_interval: float = None,
        t_ref: Time = None,
    ):

        t_ref = t_ref or Time.now()

        if plotting_function is None:
            plotting_function = plot_default_lightcurve

        logger.info(f"plot lightcurves")
        logger.info(f"use '{plotting_function.__name__}'")

        interval = plotting_interval or self.config["plotting_interval"]
        lazy_plotting = lazy_plotting or self.config["lazy_plotting"]

        if lazy_plotting:
            logger.info(f"reuse lc plots <{interval*24:.1f}hr")

        plotting_jobs: list[PlottingJob] = []
        skipped = []
        for target_id, target in self.target_lookup.items():
            fig_path = self.path_manager.get_lightcurve_plot_path(target_id)
            target.lc_fig_path = fig_path  # useful to attach fig path to target
            fig_age = calc_file_age(fig_path, t_ref, allow_missing=True)
            if lazy_plotting and (fig_age < interval) and (not target.updated):
                skipped.append(target_id)
                msg = f"skip {target_id} lc: age {fig_age:.2f} < {interval:.2f}"
                logger.debug(msg)
                continue
            plotting_jobs.append(PlottingJob(target, fig_path))

        results = self.plot_and_save_target_figures(
            plotting_function, plotting_jobs, t_ref=t_ref
        )
        plotted = [r.target_id for r in results if r.status == PlottingStatus.PLOTTED]
        for result in results:
            if result.status == PlottingStatus.RETURNED_NONE:
                result.status = PlottingStatus.FAILED  # lc plots must return a fig
                result.reason = "plotting function returned None"
        self.log_failed_plots(results, plotting_function.__name__)

        if len(plotted) > 0 or len(skipped) > 0:
            msg = f"plotted {len(plotted)}, re-use {len(skipped)}"
            logger.info(msg)
        return plotted, skipped

    def plot_all_target_visibilities(
        self,
        lazy_plotting: bool = None,
        plotting_interval: float = None,
        t_ref: Time = None,
    ):
        for obs_name, observatory in self.observatory_manager.sites.items():
            self.plot_all_target_visibilities_for_observatory(
                observatory,
                lazy_plotting=lazy_plotting,
                plotting_interval=plotting_interval,
                t_ref=t_ref,
            )

    def plot_all_target_visibilities_for_observatory(
        self,
        observatory: Observer,
        lazy_plotting: bool = None,
        plotting_interval: float = None,
        t_ref: Time = None,
    ):
        t_ref = t_ref or Time.now()

        obs_name = get_observatory_name(observatory)
        if observatory is None:
            return
        logger.info(f"visibility plots for {obs_name}")

        interval = plotting_interval or self.config["plotting_interval"]
        lazy_plotting = lazy_plotting or self.config["lazy_plotting"]

        if lazy_plotting:
            logger.info(f"reuse {obs_name} vis plots <{interval*24:.1f}hr")

        interval = plotting_interval or self.config["plotting_interval"]
        skipped = []
        plotting_jobs: list[PlottingJob] = []
        for target_id, target in self.target_lookup.items():
            fig_path = self.path_manager.get_visibility_plot_path(target_id, obs_name)
            target.vis_fig_paths[obs_name] = fig_path
            fig_age = calc_file_age(fig_path, t_ref, allow_missing=True)
            if lazy_plotting and (fig_age < interval):
                msg = f"skip {target_id} {obs_name} vis: age {fig_age:.2f} < {interval:.2f}"
                logger.debug(msg)
                skipped.append(target_id)
                continue
            plotting_jobs.append(PlottingJob(target, fig_path))

        visibility_function = VisibilityPlottingFunction(observatory, obs_name)
        results = self.plot_and_save_target_figures(
            visibility_function, plotting_jobs, t_ref=t_ref
        )
        plotted = [r.target_id for r in results if r.status == PlottingStatus.PLOTTED]
        self.log_failed_plots(results, visibility_function.__name__)

        if len(plotted) > 0 or len(skipped) > 0:
            msg = f"plotted {len(plotted)}, reused {len(skipped)}"
            logger.info(msg)
        return plotted, skipped

    def plot_rank_histories(self, t_ref: Time = None):
        t_ref = t_ref or Time.now()
        plotter = plot_rank_histories(
            self.target_lookup, t_ref=t_ref, return_plotter=True
        )
        fig = plotter.fig
        fig_path = self.path_manager.outputs_path / "rank_histories.png"
        fig.savefig(fig_path)
        plt.close(fig)

        return plotter.targets_plotted, plotter.targets_skipped

    def plot_additional_target_figures(self, func: Callable, t_ref: Time = None):
        t_ref = t_ref or Time.now()

        try:
            plot_name = func.__name__
        except AttributeError as e:
            plot_name = type(func).__name__

        lazy_plotting = getattr(func, "lazy_plotting", None)
        if lazy_plotting is None:
            lazy_plotting = self.config["lazy_plotting"]
            # TODO or not: warning here?

        interval = getattr(func, "plotting_interval", None)
        if interval is None:
            interval = self.config["plotting_interval"]
            # TODO or not: raise warining here?

        output_dir = self.path_manager.scratch_path / "extra_plots" / plot_name
        output_dir.mkdir(exist_ok=True, parents=True)

        plotting_jobs: list[PlottingJob] = []
        skipped = []
        for target_id, target in self.target_lookup.items():
            fig_path = output_dir / f"{target_id}.png"
            fig_age = calc_file_age(fig_path, t_ref, allow_missing=True)
            if lazy_plotting and (fig_age < interval) and not target.updated:
                skipped.append(target_id)
                msg = (
                    f"skip {target_id} {plot_name}: age {fig_age:.2f} < {interval:.2f}"
                )
                logger.debug(msg)
                continue
            plotting_jobs.append(PlottingJob(target, fig_path))

        results = self.plot_and_save_target_figures(func, plotting_jobs, t_ref=t_ref)
        plotted = []
        returned_none = []
        for result in results:
            if result.status == PlottingStatus.PLOTTED:
                plotted.append(result.target_id)
                target = self.target_lookup[result.target_id]
                target.additional_fig_paths[plot_name] = result.fig_path
            elif result.status == PlottingStatus.RETURNED_NONE:
                returned_none.append(result.target_id)
        self.log_failed_plots(results, plot_name)

        logger.info(
            f"{len(plotted)} plotted, {len(skipped)} skipped, {len(returned_none)} returned 'None'"
        )
        return plotted, skipped
