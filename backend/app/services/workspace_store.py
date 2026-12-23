import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


WORKSPACE_KEY_PATTERN = re.compile(r"^[A-Fa-f0-9]{64}$")


@dataclass
class Workspace:
    key: str
    created_at: float = field(default_factory=time.monotonic)
    last_used_at: float = field(default_factory=time.monotonic)
    lock: Any = field(default_factory=threading.RLock)
    data: dict[str, OrderedDict] = field(default_factory=lambda: {
        "datasets": OrderedDict(),
        "models": OrderedDict(),
        "predictions": OrderedDict(),
        "runs": OrderedDict(),
        "reports": OrderedDict(),
    })
    item_sizes: dict[tuple[str, str], int] = field(default_factory=dict)


class WorkspaceLimitError(Exception):
    pass


class WorkspaceStore:
    """Bounded, process-local state isolated by a random browser workspace key."""

    def __init__(
        self,
        ttl_seconds: int = 1800,
        max_lifetime_seconds: int = 43200,
        max_workspaces: int = 250,
        max_workspace_bytes: int = 32 * 1024 * 1024,
        max_total_bytes: int = 256 * 1024 * 1024,
    ):
        self.ttl_seconds = ttl_seconds
        self.max_lifetime_seconds = max_lifetime_seconds
        self.max_workspaces = max_workspaces
        self.max_workspace_bytes = max_workspace_bytes
        self.max_total_bytes = max_total_bytes
        self._workspaces: OrderedDict[str, Workspace] = OrderedDict()
        self._lock = threading.RLock()
        self._sweeper_started = False

    @staticmethod
    def validate_key(key: str | None) -> bool:
        return isinstance(key, str) and bool(WORKSPACE_KEY_PATTERN.fullmatch(key))

    def start_sweeper(self) -> None:
        with self._lock:
            if self._sweeper_started:
                return
            self._sweeper_started = True

        thread = threading.Thread(
            target=self._sweep_loop,
            name="fraudshield-workspace-cleanup",
            daemon=True,
        )
        thread.start()

    def _sweep_loop(self) -> None:
        while True:
            time.sleep(min(60, self.ttl_seconds))
            self.cleanup_expired()

    def cleanup_expired(self) -> int:
        now = time.monotonic()
        with self._lock:
            expired = [
                key
                for key, workspace in self._workspaces.items()
                if now - workspace.last_used_at >= self.ttl_seconds
                or now - workspace.created_at >= self.max_lifetime_seconds
            ]
            for key in expired:
                self._workspaces.pop(key, None)
            return len(expired)

    def get_or_create(self, key: str) -> Workspace:
        if not self.validate_key(key):
            raise ValueError("A valid workspace key is required.")

        self.cleanup_expired()
        now = time.monotonic()
        with self._lock:
            workspace = self._workspaces.get(key)
            if workspace is None:
                if len(self._workspaces) >= self.max_workspaces:
                    raise WorkspaceLimitError(
                        "Temporary workspace capacity is full. Try again later."
                    )
                workspace = Workspace(key=key, created_at=now, last_used_at=now)
                self._workspaces[key] = workspace
            else:
                workspace.last_used_at = now
                self._workspaces.move_to_end(key)
            return workspace

    def get(self, key: str) -> Workspace | None:
        if not self.validate_key(key):
            return None
        self.cleanup_expired()
        with self._lock:
            workspace = self._workspaces.get(key)
            if workspace is not None:
                workspace.last_used_at = time.monotonic()
                self._workspaces.move_to_end(key)
            return workspace

    def close(self, key: str) -> bool:
        if not self.validate_key(key):
            return False
        with self._lock:
            return self._workspaces.pop(key, None) is not None

    def put(
        self,
        workspace: Workspace,
        collection: str,
        key: str | int,
        value: Any,
        size_bytes: int | None = None,
    ) -> None:
        if collection not in workspace.data:
            raise ValueError("Invalid temporary workspace collection.")

        item_key = str(key)
        if size_bytes is None:
            size_bytes = len(json.dumps(value, ensure_ascii=True, default=str).encode("utf-8"))
        if size_bytes < 0:
            raise ValueError("Workspace item size cannot be negative.")

        marker = (collection, item_key)
        with self._lock:
            existing_size = workspace.item_sizes.get(marker, 0)
            workspace_size = sum(workspace.item_sizes.values()) - existing_size
            total_size = sum(
                sum(item.item_sizes.values())
                for item in self._workspaces.values()
            )
            if workspace_size + size_bytes > self.max_workspace_bytes:
                raise WorkspaceLimitError(
                    "This temporary workspace has reached its memory limit."
                )
            if total_size - existing_size + size_bytes > self.max_total_bytes:
                raise WorkspaceLimitError(
                    "Temporary processing capacity is full. Try again later."
                )

            workspace.data[collection][item_key] = value
            workspace.data[collection].move_to_end(item_key)
            workspace.item_sizes[marker] = size_bytes

    def remove(self, workspace: Workspace, collection: str, key: str | int) -> None:
        marker = (collection, str(key))
        with self._lock:
            workspace.data[collection].pop(str(key), None)
            workspace.item_sizes.pop(marker, None)


workspace_store = WorkspaceStore()
