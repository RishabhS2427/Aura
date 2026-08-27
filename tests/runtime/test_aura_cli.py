def test_aura_cli_module_imports() -> None:
    import runtime.aura

    assert callable(
        runtime.aura.run
    )


def test_aura_cli_resolves_artifacts_from_project_root(
        monkeypatch,
) -> None:
    import runtime.aura

    captured = {}

    class FakeCore:
        def create_conversation(self, **_):
            return None

    def create_core(**kwargs):
        captured.update(kwargs)
        return FakeCore()

    monkeypatch.setattr(
        runtime.aura,
        "create_aura_core",
        create_core,
    )
    monkeypatch.setattr("builtins.input", lambda _: "exit")

    runtime.aura.run()

    project_root = (
        runtime.aura.Path(runtime.aura.__file__)
        .resolve()
        .parent
        .parent
    )

    assert captured["tokenizer_path"] == str(
        project_root / "models/aura_tokenizer.json"
    )
    assert captured["memory_path"] == str(
        project_root / "data/memory/memory.json"
    )
    assert captured["filesystem_root"] == str(
        project_root / "data/workspace"
    )
