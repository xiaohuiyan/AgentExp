import agentexp


def test_package_exposes_version():
    assert agentexp.__version__ == "0.1.0.dev0"
