"""Google credentials for the WN3 Zarr archive and Earth Engine."""

from __future__ import annotations

import json
import os
from pathlib import Path

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
EARTH_ENGINE_SCOPE = "https://www.googleapis.com/auth/earthengine"


def default_credentials_path() -> Path | None:
    """``EE_CREDENTIALS_PATH`` or the Earth Engine default, if it exists."""
    value = os.getenv("EE_CREDENTIALS_PATH")
    if value:
        return Path(os.path.expandvars(value)).expanduser()
    candidate = Path.home() / ".config" / "earthengine" / "credentials"
    return candidate if candidate.is_file() else None


def google_credentials(credentials_path: Path | None, quota_project: str):
    """Load user OAuth, service-account or Application Default Credentials.

    * A service-account JSON key is used directly.
    * An Earth Engine credentials file (``earthengine authenticate``) with a
      refresh token is converted to user credentials.
    * Without a file, Application Default Credentials are used
      (``gcloud auth application-default login``).

    ``quota_project`` is billed for Requester Pays access.
    """
    if credentials_path is None:
        import google.auth

        credentials, _ = google.auth.default(
            scopes=[CLOUD_PLATFORM_SCOPE, EARTH_ENGINE_SCOPE], quota_project_id=quota_project
        )
        return credentials
    if not credentials_path.is_file():
        raise FileNotFoundError(f"Credentials file not found: {credentials_path}")
    stored = json.loads(credentials_path.read_text(encoding="utf-8"))
    scopes = stored.get("scopes") or [CLOUD_PLATFORM_SCOPE, EARTH_ENGINE_SCOPE]
    if stored.get("type") == "service_account":
        from google.oauth2.service_account import Credentials

        return Credentials.from_service_account_info(
            stored, scopes=scopes, quota_project_id=quota_project
        )
    refresh_token = stored.get("refresh_token")
    if not refresh_token:
        raise ValueError(f"{credentials_path} has no refresh_token and is not a service account")
    from google.oauth2.credentials import Credentials

    client_id = stored.get("client_id")
    client_secret = stored.get("client_secret")
    if not client_id or not client_secret:
        try:
            import ee

            client_id = client_id or ee.oauth.CLIENT_ID
            client_secret = client_secret or ee.oauth.CLIENT_SECRET
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "The Earth Engine OAuth file lacks client_id/client_secret; install "
                "earthengine-api or use a service account / ADC"
            ) from exc
    return Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri=stored.get("token_uri", "https://oauth2.googleapis.com/token"),
        client_id=client_id,
        client_secret=client_secret,
        scopes=stored.get("scopes"),
        quota_project_id=quota_project,
    )


def initialize_earth_engine(project: str, credentials_path: Path | None):
    try:
        import ee
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("Install earthengine-api") from exc
    credentials = google_credentials(credentials_path, project)
    ee.Initialize(credentials=credentials, project=project)
    return ee
