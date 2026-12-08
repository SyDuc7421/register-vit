import pytest

from regvit.data.synthetic import make_fake_imagefolder, make_fake_voc


@pytest.fixture(scope="session")
def fake_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    make_fake_voc(root / "voc", n=8)
    make_fake_imagefolder(root / "imgs")
    return root
