"""Production Bearer Auth, Token-Bucket Rate Limiter, and Prometheus /metrics exposition."""

from __future__ import annotations

import hmac
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

_KNOWN_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
_MAX_TRACKED_CLIENTS = 1024
_PROM_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")


def _escape_prom_label(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


class PrometheusMetricsRegistry:
    """Thread-safe Prometheus OpenMetrics registry for HTTP requests, latency, and blocks."""

    def __init__(self, service_name: str) -> None:
        self.service_name = service_name
        self._safe_service_name = _escape_prom_label(service_name)
        self._safe_help_service = (
            service_name.replace("\\", "\\\\").replace("\r", " ").replace("\n", " ")
        )
        self._lock = threading.Lock()
        self._requests_by_status: dict[tuple[str, str, int], int] = defaultdict(int)
        self._duration_sum = 0.0
        self._duration_count = 0
        self._buckets = [0.01, 0.05, 0.2, 1.0, 5.0]
        self._bucket_counts = [0] * (len(self._buckets) + 1)
        self.auth_rejections = 0
        self.rate_limited = 0

    def inc_auth_rejection(self) -> None:
        """Thread-safely increment authentication rejection counter."""
        with self._lock:
            self.auth_rejections += 1

    def inc_rate_limited(self) -> None:
        """Thread-safely increment rate-limited request counter."""
        with self._lock:
            self.rate_limited += 1

    def observe_request(self, method: str, path: str, status: int, duration_sec: float) -> None:
        """Record one completed HTTP request."""
        upper_method = method.upper()
        safe_method = upper_method if upper_method in _KNOWN_METHODS else "OTHER"
        safe_path = _escape_prom_label(path)
        with self._lock:
            self._requests_by_status[(safe_method, safe_path, status)] += 1
            self._duration_sum += duration_sec
            self._duration_count += 1
            placed = False
            for idx, bound in enumerate(self._buckets):
                if duration_sec <= bound:
                    self._bucket_counts[idx] += 1
                    placed = True
                    break
            if not placed:
                self._bucket_counts[-1] += 1

    def render_prometheus(self, extra_gauges: dict[str, float | int] | None = None) -> str:
        """Format counters and histogram buckets in Prometheus text exposition 0.0.4."""
        safe_service = self._safe_service_name
        lines = [
            f"# HELP http_requests_total Total HTTP requests handled by {self._safe_help_service}",
            "# TYPE http_requests_total counter",
        ]
        with self._lock:
            for (method, path, status), cnt in sorted(self._requests_by_status.items()):
                lines.append(
                    f'http_requests_total{{service="{safe_service}",method="{method}",'
                    f'path="{path}",status="{status}"}} {cnt}'
                )
            lines.extend(
                [
                    "# HELP http_request_duration_seconds HTTP latency histogram",
                    "# TYPE http_request_duration_seconds histogram",
                ]
            )
            cum = 0
            for bound, bcnt in zip(self._buckets, self._bucket_counts[:-1], strict=True):
                cum += bcnt
                lines.append(
                    f'http_request_duration_seconds_bucket{{service="{safe_service}",'
                    f'le="{bound}"}} {cum}'
                )
            cum += self._bucket_counts[-1]
            lines.append(
                f'http_request_duration_seconds_bucket{{service="{safe_service}",'
                f'le="+Inf"}} {cum}'
            )
            lines.append(
                f'http_request_duration_seconds_sum{{service="{safe_service}"}} '
                f"{self._duration_sum:.6f}"
            )
            lines.append(
                f'http_request_duration_seconds_count{{service="{safe_service}"}} '
                f"{self._duration_count}"
            )
            lines.append(
                f'security_auth_rejections_total{{service="{safe_service}"}} '
                f"{self.auth_rejections}"
            )
            lines.append(
                f'security_rate_limited_total{{service="{safe_service}"}} {self.rate_limited}'
            )
        if extra_gauges:
            for key, val in sorted(extra_gauges.items()):
                if not _PROM_METRIC_NAME_RE.match(key):
                    raise ValueError(f"Invalid Prometheus metric name: {key!r}")
                lines.append(f"# TYPE {key} gauge")
                lines.append(f'{key}{{service="{safe_service}"}} {val}')
        return "\n".join(lines) + "\n"


class SecurityAndMetricsMiddleware(BaseHTTPMiddleware):
    """Enforces optional Bearer API-key Auth, sliding-window rate limits, and Prometheus stats."""

    def __init__(
        self,
        app: object,
        registry: PrometheusMetricsRegistry,
        api_key: str | None = None,
        rate_limit_rpm: int = 240,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.registry = registry
        self.api_key = api_key
        self.rate_limit_rpm = rate_limit_rpm
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._rl_lock = threading.Lock()

    def _prune_stale_clients(self, now: float) -> None:
        stale_keys: list[str] = []
        for client_key, q in self._hits.items():
            while q and now - q[0] >= 60.0:
                q.popleft()
            if not q:
                stale_keys.append(client_key)
        for client_key in stale_keys:
            del self._hits[client_key]

    def _authorized(self, request: Request) -> bool:
        if not self.api_key:
            return True
        auth_header = request.headers.get("authorization", "")
        supplied = (
            auth_header[7:].strip()
            if auth_header.lower().startswith("bearer ")
            else request.headers.get("x-api-key", "").strip()
        )
        return hmac.compare_digest(supplied, self.api_key)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        raw_path = request.url.path
        if raw_path == "/metrics":
            if not self._authorized(request):
                self.registry.inc_auth_rejection()
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized: invalid or missing Bearer token"},
                )
            return PlainTextResponse(
                self.registry.render_prometheus(),
                media_type="text/plain; version=0.0.4",
            )

        if request.method != "OPTIONS" and raw_path.startswith("/api/"):
            if not self._authorized(request):
                self.registry.inc_auth_rejection()
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized: invalid or missing Bearer token"},
                )

            if self.rate_limit_rpm <= 0:
                self.registry.inc_rate_limited()
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": "60", "X-RateLimit-Remaining": "0"},
                    content={"detail": "Rate limit exceeded"},
                )

            client_key = request.client.host if request.client else "local"
            now = time.monotonic()
            with self._rl_lock:
                if len(self._hits) >= _MAX_TRACKED_CLIENTS:
                    self._prune_stale_clients(now)
                q = self._hits.get(client_key)
                if q is None:
                    if len(self._hits) >= _MAX_TRACKED_CLIENTS:
                        self.registry.inc_rate_limited()
                        return JSONResponse(
                            status_code=429,
                            headers={"Retry-After": "60", "X-RateLimit-Remaining": "0"},
                            content={"detail": "Rate limit exceeded"},
                        )
                    q = deque()
                    self._hits[client_key] = q
                while q and now - q[0] >= 60.0:
                    q.popleft()
                if len(q) >= self.rate_limit_rpm:
                    self.registry.inc_rate_limited()
                    return JSONResponse(
                        status_code=429,
                        headers={"Retry-After": "60", "X-RateLimit-Remaining": "0"},
                        content={"detail": "Rate limit exceeded"},
                    )
                q.append(now)
                remaining = max(0, self.rate_limit_rpm - len(q))
        else:
            remaining = self.rate_limit_rpm

        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - t0
        matched_route = request.scope.get("route")
        metric_path = str(getattr(matched_route, "path", "/unmatched"))
        self.registry.observe_request(request.method, metric_path, response.status_code, elapsed)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
