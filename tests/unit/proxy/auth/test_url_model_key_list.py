from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

import litellm
from litellm.constants import URL_MODEL_ALIAS_TARGET_SCOPE_KEY
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import get_model_from_request
from litellm.proxy.auth.user_api_key_auth import _core_outcome
from litellm.proxy.common_utils.http_parsing_utils import (
    apply_model_name_aliases,
    dispatched_url_model,
)
from litellm.proxy.google_endpoints.endpoints import (
    google_count_tokens,
    google_generate_content,
    google_stream_generate_content,
)
from litellm.proxy.image_endpoints.endpoints import image_edit_api, image_generation
from litellm.proxy.proxy_server import async_queue_request, chat_completion, completion, embeddings
from litellm.rust_bridge._rust import RustPlan


def _fake_request(
    *,
    endpoint: object,
    path_params: dict[str, object] | None = None,
    query_params: dict[str, object] | None = None,
    param_convertors: dict[str, object] | None = None,
    scope_extra: dict[str, object] | None = None,
) -> SimpleNamespace:
    route: Final = SimpleNamespace(param_convertors=param_convertors or {})
    scope: Final[dict[str, object]] = {"endpoint": endpoint, "route": route, **(scope_extra or {})}
    return SimpleNamespace(
        scope=scope,
        path_params=path_params or {},
        query_params=query_params or {},
        headers={},
    )


@pytest.mark.parametrize(
    ("endpoint", "param", "in_path", "route"),
    [
        (chat_completion, "model", True, "/openai/deployments/forbidden-model/chat/completions"),
        (chat_completion, "model", False, "/chat/completions"),
        (completion, "model", True, "/openai/deployments/forbidden-model/completions"),
        (embeddings, "model", True, "/openai/deployments/forbidden-model/embeddings"),
        (async_queue_request, "model", True, "/openai/deployments/forbidden-model/chat/completions"),
        (image_generation, "model", True, "/openai/deployments/forbidden-model/images/generations"),
        (image_edit_api, "model", True, "/openai/deployments/forbidden-model/images/edits"),
        (google_generate_content, "model_name", True, "/models/forbidden-model:generateContent"),
        (google_stream_generate_content, "model_name", True, "/models/forbidden-model:streamGenerateContent"),
        (google_count_tokens, "model_name", True, "/models/forbidden-model:countTokens"),
    ],
)
def test_get_model_from_request_includes_dispatched_url_model(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: object,
    param: str,
    in_path: bool,
    route: str,
) -> None:
    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    request: Final = _fake_request(
        endpoint=endpoint,
        path_params={param: "forbidden-model"} if in_path else {},
        query_params={} if in_path else {param: "forbidden-model"},
        param_convertors={param: object()} if in_path else {},
    )
    models: Final = get_model_from_request(
        request_data={"model": "allowed-model"},
        route=route,
        request=request,  # type: ignore[arg-type]
    )
    if isinstance(models, list):
        assert "forbidden-model" in models
    else:
        assert models == "forbidden-model"


def test_check_url_model_against_key_models_false_restores_prior_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "check_url_model_against_key_models", False)
    request: Final = _fake_request(
        endpoint=chat_completion,
        path_params={"model": "forbidden-model"},
        param_convertors={"model": object()},
    )
    assert dispatched_url_model(request, "allowed-model") is None
    models: Final = get_model_from_request(
        request_data={"model": "allowed-model"},
        route="/openai/deployments/forbidden-model/chat/completions",
        request=request,  # type: ignore[arg-type]
    )
    assert models == "allowed-model"


def test_dispatched_url_model_uses_resolved_group_alias_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    request: Final = _fake_request(
        endpoint=chat_completion,
        path_params={"model": "alias-model"},
        param_convertors={"model": object()},
        scope_extra={URL_MODEL_ALIAS_TARGET_SCOPE_KEY: ("alias-model", "real-target-model")},
    )
    dispatched: Final = dispatched_url_model(request, "allowed-model")
    assert dispatched is not None
    assert dispatched.name == "alias-model"
    assert dispatched.target == "real-target-model"
    assert dispatched.group_alias == "applied"


def test_dispatched_url_model_returns_none_when_completion_model_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    monkeypatch.setattr(proxy_server, "general_settings_view", lambda: {"completion_model": "forced-model"})
    request: Final = _fake_request(
        endpoint=chat_completion,
        path_params={"model": "url-model"},
        param_convertors={"model": object()},
    )
    assert dispatched_url_model(request, "body-model") is None


def test_apply_model_name_aliases_applies_global_then_key_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", {"public-alias": "intermediate-model"})
    key: Final = UserAPIKeyAuth(aliases={"intermediate-model": "final-model"})
    assert apply_model_name_aliases("public-alias", key) == "final-model"
    assert apply_model_name_aliases("unmapped-model", key) == "unmapped-model"


@pytest.mark.asyncio
async def test_jwt_auth_checks_url_model_when_it_differs_from_body_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth import core
    from litellm.proxy.auth import user_api_key_auth as auth_mod

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    checked_models: Final[list[str | None]] = []

    def fake_authenticate_jwt(req: core.AuthRequest, _settings: object) -> object:
        checked_models.append(req.model)
        return req.model

    async def fake_drive(step: object, _host: object) -> SimpleNamespace:
        return SimpleNamespace(
            denial="denied" if step == "forbidden-url-model" else None,
            selected_model=step,
        )

    monkeypatch.setattr(auth_mod.RustAuth, "authenticate_jwt", staticmethod(fake_authenticate_jwt))
    monkeypatch.setattr(core, "drive", fake_drive)
    monkeypatch.setattr(
        auth_mod,
        "_resolve_latest_alias_before_jwt_auth",
        AsyncMock(side_effect=lambda req, _data, _http_req: req),
    )

    http_request: Final = _fake_request(
        endpoint=chat_completion,
        path_params={"model": "forbidden-url-model"},
        param_convertors={"model": object()},
    )
    auth_req: Final = core.request(
        "fake-jwt",
        "/openai/deployments/forbidden-url-model/chat/completions",
        "POST",
        headers={},
        model="allowed-body-model",
    )
    outcome: Final = await _core_outcome(
        RustPlan.Jwt,
        auth_req,
        "fake-jwt",
        MagicMock(),
        MagicMock(),
        http_request,  # type: ignore[arg-type]
        {"model": "allowed-body-model"},
        None,
    )
    assert checked_models == ["allowed-body-model", "forbidden-url-model"]
    assert outcome.denial == "denied"

    allowed_http_request: Final = _fake_request(
        endpoint=chat_completion,
        path_params={"model": "allowed-url-model"},
        param_convertors={"model": object()},
    )
    allowed_req: Final = core.request(
        "fake-jwt",
        "/openai/deployments/allowed-url-model/chat/completions",
        "POST",
        headers={},
        model=None,
    )
    allowed_outcome: Final = await _core_outcome(
        RustPlan.Jwt,
        allowed_req,
        "fake-jwt",
        MagicMock(),
        MagicMock(),
        allowed_http_request,  # type: ignore[arg-type]
        {"model": "allowed-body-model"},
        None,
    )
    assert allowed_outcome.denial is None
    assert allowed_outcome.selected_model == "allowed-url-model"
