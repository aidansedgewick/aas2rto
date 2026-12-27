import pytest
from pathlib import Path

from aas2rto.utils.files import atomic_write


class Test__AtomicWrite:
    def test__writes_content(self, tmp_path: Path):
        # Arrange
        filepath = tmp_path / "data.json"

        # Act
        with atomic_write(filepath) as f:
            f.write('{"a": 1}')

        # Assert
        assert filepath.read_text() == '{"a": 1}'
        assert list(tmp_path.glob("*.tmp")) == []

    def test__replaces_existing(self, tmp_path: Path):
        # Arrange
        filepath = tmp_path / "data.json"
        filepath.write_text("old")

        # Act
        with atomic_write(filepath) as f:
            f.write("new")

        # Assert
        assert filepath.read_text() == "new"

    def test__exception_leaves_target_unchanged(self, tmp_path: Path):
        # Arrange
        filepath = tmp_path / "data.json"
        filepath.write_text("old")

        # Act
        with pytest.raises(RuntimeError):
            with atomic_write(filepath) as f:
                f.write("half-writt")
                raise RuntimeError("crash mid-write")

        # Assert
        assert filepath.read_text() == "old"
        assert list(tmp_path.glob("*.tmp")) == []

    def test__exception_with_no_existing_file(self, tmp_path: Path):
        # Arrange
        filepath = tmp_path / "data.json"

        # Act
        with pytest.raises(RuntimeError):
            with atomic_write(filepath) as f:
                raise RuntimeError("crash mid-write")

        # Assert
        assert not filepath.exists()
        assert list(tmp_path.glob("*.tmp")) == []
