def test_aura_cli_module_imports() -> None:
    import runtime.aura

    assert callable(
        runtime.aura.run
    )