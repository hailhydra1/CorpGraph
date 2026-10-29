from corpgraph.config import Settings


def test_defaults_without_env(monkeypatch):
    monkeypatch.delenv("CORPGRAPH_CH_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.ch_api_key.get_secret_value() == ""
    assert settings.ch_api_base_url.startswith("https://api.company-information")


def test_reads_api_key_from_env(monkeypatch):
    monkeypatch.setenv("CORPGRAPH_CH_API_KEY", "abc123")
    settings = Settings(_env_file=None)
    assert settings.ch_api_key.get_secret_value() == "abc123"


def test_reads_api_key_from_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.delenv("CORPGRAPH_CH_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("CORPGRAPH_CH_API_KEY=from-file\n")
    settings = Settings(_env_file=env_file)
    assert settings.ch_api_key.get_secret_value() == "from-file"


def test_api_key_is_not_leaked_in_repr(monkeypatch):
    monkeypatch.setenv("CORPGRAPH_CH_API_KEY", "super-secret")
    assert "super-secret" not in repr(Settings(_env_file=None))
