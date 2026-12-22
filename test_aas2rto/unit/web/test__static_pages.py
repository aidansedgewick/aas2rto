import pytest
import subprocess

from astropy.time import Time

from aas2rto.exc import MissingKeysError, UnexpectedKeysError, UnknownPublisherError
from aas2rto.outputs.outputs_manager import OutputsManager
from aas2rto.path_manager import PathManager

from aas2rto.web.publishers import BasePublisher, PublisherRegistry, PublisherResult
from aas2rto.web.static_pages_manager import StaticPagesManager

# dummy_subprocess defined in unit/conftest.py
# to prevent any subprocesses (git) from running.


@pytest.fixture
def empty_web_config():
    return {}


@pytest.fixture
def static_pages_config():
    return {
        "publishers": {
            "git": {"key": "test"},  # Need some keys to pass "if git_config" check
            "vercel": {"token": "test"},  #
        },
        "publish_interval": 3600.0,
    }


@pytest.fixture
def prepared_outputs_mgr(outputs_mgr_with_plots: OutputsManager, t_fixed: Time):
    outputs_mgr = outputs_mgr_with_plots  # short name is nicer...
    outputs_mgr.observatory_manager.apply_ephem_info(t_fixed)  # Needed for vis-lists.
    outputs_mgr.build_ranked_target_lists(plots=False, write_list=False)
    outputs_mgr.build_visible_target_lists(plots=False, write_list=False)
    T00 = outputs_mgr.target_lookup["T00"]
    T00.update_science_score_history(1.0, t_fixed)
    T00.updated = True
    T00.additional_fig_paths["extra_fig"] = T00.lc_fig_path
    return outputs_mgr


class MockPublisher(BasePublisher):
    # No 'name' here, so abstract: only subclasses below can be registered.

    def __init__(self, config, web_base_path):
        self.published = False
        self.config = {}

    def publish(self):
        return True

    def perform_all_publisher_tasks(self):
        self.published = True  # wow!
        return PublisherResult(name=self.name, success=True, published=True)


class MockGitPublisher(MockPublisher):
    name = "git"


class MockVercelPublisher(MockPublisher):
    name = "vercel"


class FailingPublisher(MockPublisher):
    name = "git"

    def perform_all_publisher_tasks(self):
        return PublisherResult(name=self.name, success=False, detail="it broke")


@pytest.fixture
def mock_publisher_registry():
    registry = PublisherRegistry()
    registry._register_publisher(MockGitPublisher)
    registry._register_publisher(MockVercelPublisher)
    return registry


@pytest.fixture(autouse=True)
def patch_publisher_registry(
    monkeypatch: pytest.MonkeyPatch, mock_publisher_registry: PublisherRegistry
):
    # Patch at POINT OF USE.
    monkeypatch.setattr(
        "aas2rto.web.static_pages_manager.publisher_registry", mock_publisher_registry
    )


@pytest.fixture
def page_mgr(
    static_pages_config: dict,
    prepared_outputs_mgr: OutputsManager,
    path_mgr: PathManager,
) -> StaticPagesManager:

    return StaticPagesManager(static_pages_config, prepared_outputs_mgr, path_mgr)


##===== Test fixtures


class Test__Fixtures:
    def test__publishers_patched(self, page_mgr: StaticPagesManager):
        # Assert
        assert isinstance(page_mgr.publishers["git"], MockGitPublisher)
        assert isinstance(page_mgr.publishers["vercel"], MockVercelPublisher)


##===== Real tests start here!


class Test__InitStaticPages:

    def test__empty_config(
        self, prepared_outputs_mgr: OutputsManager, path_mgr: PathManager
    ):
        # Act
        sp_mgr = StaticPagesManager({}, prepared_outputs_mgr, path_mgr)

        # Assert
        assert set(sp_mgr.publishers) == set()
        exp_web_path = path_mgr.project_path / "web/static"

        assert sp_mgr.web_base_path == exp_web_path
        assert (sp_mgr.web_base_path / "im").exists()
        assert (sp_mgr.web_base_path / "lists").exists()
        assert (sp_mgr.web_base_path / "target").exists()

    def test__none_config_gives_defaults(
        self, prepared_outputs_mgr: OutputsManager, path_mgr: PathManager
    ):
        # Arrange
        config = None

        # Act
        sp_mgr = StaticPagesManager(config, prepared_outputs_mgr, path_mgr)

        # Assert
        assert sp_mgr.config == StaticPagesManager.default_config

    def test__user_config_not_modified(
        self, prepared_outputs_mgr: OutputsManager, path_mgr: PathManager
    ):
        # Arrange
        config = {"publishers": {"git": {"key": "test", "use": False}}}

        # Act
        StaticPagesManager(config, prepared_outputs_mgr, path_mgr)

        # Assert
        assert config == {"publishers": {"git": {"key": "test", "use": False}}}

    def test__with_config(
        self,
        static_pages_config: dict,
        prepared_outputs_mgr: OutputsManager,
        path_mgr: PathManager,
    ):
        # Act
        sp_mgr = StaticPagesManager(static_pages_config, prepared_outputs_mgr, path_mgr)

        # Assert
        assert set(sp_mgr.publishers) == set(["git", "vercel"])

        assert set(sp_mgr.config.keys()) == set(
            ["publishers", "publish_interval", "minimum_score", "redirects"]
        )

    def test__bad_config_key_raises(
        self,
        static_pages_config: dict,
        prepared_outputs_mgr: OutputsManager,
        path_mgr: PathManager,
    ):
        # Arrange
        static_pages_config["blah"] = 100.0

        # Act
        with pytest.raises(UnexpectedKeysError):
            mgr = StaticPagesManager(
                static_pages_config, prepared_outputs_mgr, path_mgr
            )

    def test__respects_use_equals_false(
        self,
        static_pages_config: dict,
        prepared_outputs_mgr: OutputsManager,
        path_mgr: PathManager,
    ):
        # Arrange
        static_pages_config["publishers"]["git"]["use"] = False
        static_pages_config["publishers"]["vercel"]["use"] = False

        # Act
        sp_mgr = StaticPagesManager(static_pages_config, prepared_outputs_mgr, path_mgr)

        # Assert
        assert set(sp_mgr.publishers) == set()

    def test__unregistered_publisher_config_raises(
        self,
        static_pages_config: dict,
        prepared_outputs_mgr: OutputsManager,
        path_mgr: PathManager,
    ):
        # Arrange
        static_pages_config["publishers"]["ftp"] = {"host": "x"}  # Not registered!

        # Act
        with pytest.raises(UnknownPublisherError):
            mgr = StaticPagesManager(
                static_pages_config, prepared_outputs_mgr, path_mgr
            )

    def test__publisher_config_in_old_place_raises(
        self, prepared_outputs_mgr: OutputsManager, path_mgr: PathManager
    ):
        # Arrange
        old_layout_config = {"git": {"key": "test"}}  # Not under 'publishers'!

        # Act
        with pytest.raises(UnexpectedKeysError, match="static_pages.publishers"):
            mgr = StaticPagesManager(old_layout_config, prepared_outputs_mgr, path_mgr)

    def test__empty_publishers_section(
        self, prepared_outputs_mgr: OutputsManager, path_mgr: PathManager
    ):
        # Act
        sp_mgr = StaticPagesManager(
            {"publishers": None}, prepared_outputs_mgr, path_mgr
        )

        # Assert
        assert set(sp_mgr.publishers) == set()


class Test__BuildWebpageTarget:
    def test__build_target_webpage(self, page_mgr: StaticPagesManager):
        # Arrange
        T00 = page_mgr.outputs_manager.target_lookup["T00"]
        T00.alt_ids["ztf"] = "ZTF00abc"
        T00.alt_ids["broker_lsst"] = "1001"
        T00.alt_ids["tns"] = "2000A"

        # Act
        page_mgr.build_webpage_for_target(T00)

        # Assert
        targets_path = page_mgr.path_manager.project_path / "web/static/target"
        main_exp_path = targets_path / "T00.html"
        assert main_exp_path.exists()

        with open(main_exp_path) as f:
            lines = [l.strip() for l in f.readlines()]
        page_str = " ".join(lines)

        fink_url = f"lsst.fink-portal.org/1001"
        fink_str = f"FINK-LSST: <a href='https://{fink_url}'>{fink_url}</a>"
        assert fink_str in page_str

        lasair_url = "lasair.lsst.ac.uk/objects/1001"
        lasair_str = f"Lasair-LSST: <a href='https://{lasair_url}'>{lasair_url}</a>"
        assert lasair_str in page_str

        alerce_url = "lsst.alerce.online/object/1001?survey=lsst"
        alerce_str = f"ALeRCE-LSST: <a href='https://{alerce_url}'>{alerce_url}</a>"
        assert alerce_str in page_str

        fink_url = f"ztf.fink-portal.org/ZTF00abc"
        fink_str = f"FINK-ZTF: <a href='https://{fink_url}'>{fink_url}</a>"
        assert fink_str in page_str

        lasair_url = "lasair-ztf.lsst.ac.uk/objects/ZTF00abc"
        lasair_str = f"Lasair-ZTF: <a href='https://{lasair_url}'>{lasair_url}</a>"
        assert lasair_str in page_str

        alerce_url = "alerce.online/object/ZTF00abc"
        alerce_str = f"ALeRCE-ZTF: <a href='https://{alerce_url}'>{alerce_url}</a>"
        assert alerce_str in page_str

        tns_url = "wis-tns.org/object/2000A"
        tns_str = f"TNS name: <a href='https://{tns_url}'>{tns_url}</a>"
        assert tns_str in page_str

        direct_search_url = (
            r"https://wis-tns.org/search?ra=12:00:00.00&decl=00:00:00.00&"
            r"radius=10&coords_unit=arcsec&include_frb=1"
        )
        tns_str = f"Direct TNS query: <a href='{direct_search_url}'>direct search</a>"
        assert tns_str in page_str

        # Redirect pages NOT written here - but in main "write_webpages loop"

    def test__build_redirect_pages(self, page_mgr: StaticPagesManager):
        # Arrange
        T00 = page_mgr.outputs_manager.target_lookup["T00"]

        # Act
        page_mgr.build_redirect_pages_for_target(T00)

        # Assert
        targets_path = page_mgr.path_manager.project_path / "web/static/target"
        exp_path = targets_path / "target_A.html"
        assert exp_path.exists()

    def test__build_index_page(self, page_mgr: StaticPagesManager):
        # Act
        page_mgr.build_index_page()

        # Assert
        assert page_mgr.index_path.exists()

    def test__build_science_ranked_page(self, page_mgr: StaticPagesManager):
        # Act
        page_mgr.build_science_ranked_page()

        # Assert
        lists_path = page_mgr.path_manager.project_path / "web/static/lists"
        exp_path = lists_path / "sci_ranked.html"
        assert exp_path.exists()

    def test__build_obs_ranked_list(self, page_mgr: StaticPagesManager):
        # Act
        page_mgr.build_obs_ranked_pages()

        # Assert
        lists_path = page_mgr.path_manager.project_path / "web/static/lists"
        lasilla_list = lists_path / "lasilla_ranked.html"
        lasilla_list.exists()
        astrolab_list = lists_path / "astrolab_ranked.html"
        astrolab_list.exists()

    def test__build_obs_visible_list(self, page_mgr: StaticPagesManager):
        # Act
        page_mgr.build_obs_visible_pages()

        # Assert
        lists_path = page_mgr.path_manager.project_path / "web/static/lists"
        lasilla_list = lists_path / "lasilla_visible.html"
        lasilla_list.exists()
        astrolab_list = lists_path / "astrolab_visible.html"
        astrolab_list.exists()

    def test__build_all_webpages(self, page_mgr: StaticPagesManager):
        # Act
        page_mgr.build_webpages()

        # Assert
        lists_path = page_mgr.path_manager.project_path / "web/static/lists"
        target_path = page_mgr.path_manager.project_path / "web/static/target"

        lists_written = [f.stem for f in lists_path.glob("*.html")]
        exp_lists = [
            "astrolab_ranked",
            "astrolab_visible",
            "lasilla_ranked",
            "lasilla_visible",
            "sci_ranked",
        ]
        assert set(lists_written) == set(exp_lists)
        targets_written = [f.stem for f in target_path.glob("*.html")]
        assert set(targets_written) == set(["T00", "T01", "target_A", "target_B"])
        # check page written for missing T01, even if not updated...
        # also check redirect pages are written


class Test__Publish:
    def test__publish(
        self, page_mgr: StaticPagesManager, monkeypatch: pytest.MonkeyPatch
    ):
        # Act
        page_mgr.perform_all_tasks()

        # Assert
        assert page_mgr.publishers["git"].published is True
        assert page_mgr.publishers["vercel"].published is True

    def test__publisher_results_stored(self, page_mgr: StaticPagesManager):
        # Act
        page_mgr.perform_all_tasks()

        # Assert
        assert set(page_mgr.last_publisher_results) == set(["git", "vercel"])
        assert all(r.success for r in page_mgr.last_publisher_results.values())

    def test__failed_publisher_does_not_raise(
        self,
        static_pages_config: dict,
        prepared_outputs_mgr: OutputsManager,
        path_mgr: PathManager,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        failing_registry = PublisherRegistry()
        failing_registry._register_publisher(FailingPublisher)
        failing_registry._register_publisher(MockVercelPublisher)
        monkeypatch.setattr(
            "aas2rto.web.static_pages_manager.publisher_registry", failing_registry
        )
        page_mgr = StaticPagesManager(
            static_pages_config, prepared_outputs_mgr, path_mgr
        )

        # Act
        page_mgr.perform_all_tasks()

        # Assert
        assert not page_mgr.last_publisher_results["git"].success
        assert page_mgr.last_publisher_results["vercel"].success


class Test__PerformAllTasks:
    def test__perform_all_tasks(self, page_mgr: StaticPagesManager):

        # Act
        page_mgr.perform_all_tasks()
