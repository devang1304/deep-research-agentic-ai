from deep_research.config import Settings, get_settings


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.vllm_base_url == "http://127.0.0.1:8000/v1"
    assert settings.max_research_iterations == 3
    assert settings.max_subquestions == 5


def test_get_settings_is_cached():
    assert get_settings() is get_settings()


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("MAX_RESEARCH_ITERATIONS", "7")
    settings = Settings(_env_file=None)
    assert settings.max_research_iterations == 7
