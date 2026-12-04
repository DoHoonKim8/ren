import importlib

import pytest

from ren.ir import Node


@pytest.fixture
def schedule_cache():
    scheduler = importlib.import_module("ren.engine.schedule")
    caches = scheduler._schedule_function, scheduler._schedule_body
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


@pytest.fixture
def prepared_roots(monkeypatch: pytest.MonkeyPatch, schedule_cache) -> list[Node]:
    scheduler = importlib.import_module("ren.engine.schedule")
    roots: list[Node] = []
    prepare = scheduler._prepare_body

    def record(root: Node):
        roots.append(root)
        return prepare(root)

    monkeypatch.setattr(scheduler, "_prepare_body", record)
    return roots


@pytest.fixture
def scheduled_roots(monkeypatch: pytest.MonkeyPatch, schedule_cache) -> list[Node]:
    scheduler = importlib.import_module("ren.engine.schedule")
    roots: list[Node] = []
    fuse_dots = scheduler.rules.fuse_dots

    def record(root: Node, tile_size: int):
        result = fuse_dots(root, tile_size)
        roots.append(result)
        return result

    monkeypatch.setattr(scheduler.rules, "fuse_dots", record)
    return roots
