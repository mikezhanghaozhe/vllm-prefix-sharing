def pytest_configure(config):
    config.addinivalue_line("markers",
                            "engine: needs the real vLLM engine (simulator)")
